// Augmentation A/B harness (PLAN.md D7).
//
// 给定一个检测器（模型路径 + 输入尺寸）和一个 embedder，对 data/ 里每个身份的注册照片做：
//   1. 检测人脸，5-点相似变换对齐到 embedder 的输入尺寸（ArcFace 模板，默认 112×112）
//   2. 生成 12 个扭曲变体（±25° 旋转、0.85–1.15 缩放、微平移、亮度 ±40）
//   3. 用 embedder 提取每张变体的特征
//   4. 统计同身份内 cosine 均值 vs 跨身份 cosine 均值，margin = 内 - 跨
//
// 用 true cosine（a·b/(‖a‖‖b‖)），不依赖 CosSimilarity::similarity 的
// "stored 侧已 unit-norm" 假设。mt19937 seed 12345 保证可复现。
//
// embedder 也是参数，因为**换 embedder 时必须同时换喂法**：`NetPreprocess`
// 喂错不会报错，只会让 within 和 between 一起塌到 +0.9x（见 docs/models.md
// #swapping-the-embedder 那张 SFace 表）。所以这里把契约（逐通道 mean/std + 通道序）
// 整个开成 flag，而不是假设人人都用 ArcFace 约定。塌缩会在结尾显式警告。
//
// 用法:
//   augmentation_ab <det_model> <det_w> <det_h> [data_dir]
//                   [--embedder=<path>]
//                   [--embed-input=<WxH>]            默认 112x112（= 对齐窗口大小）
//                   [--embed-contract=<arcface|raw_pixels|zero_unit|imagenet>]
//                   [--embed-mean=r,g,b] [--embed-std=r,g,b]   0..255 像素域，模视图通道序
//                   [--embed-swaprb=0|1]
//
// 示例:
//   augmentation_ab models/yunet_120x160.onnx 160 120   # fused 检测器 + MobileFaceNet
//   augmentation_ab models/face_detection_yunet_2023mar.onnx 320 320  # per-level
//   augmentation_ab models/yunet_120x160.onnx 160 120 data/ \
//       --embedder=models/edgeface_xxs.onnx                     # 同一约定换模型
//   augmentation_ab models/yunet_120x160.onnx 160 120 data/ \
//       --embedder=models/sface.onnx --embed-contract=raw_pixels  # 换模型也换喂法
//   augmentation_ab models/yunet_120x160.onnx 160 120 data/ \
//       --embedder=models/mobilenetv2.onnx --embed-contract=imagenet  # torchvision 归一化
//
// 判据是**同一次运行里量出来的参考模型**（默认 models/mobilefacenet.onnx + arcface 契约，
// 同一身份集、同一次 warp 抽样），不是写死的常数：margin 的绝对值是语料相关的。
// 25 身份的本机语料上 MobileFaceNet 只有 margin +0.34，而 3 身份的旧语料上是 +0.874
// ——同一条“<0.30 就可疑”的线在前者会把真的人脸模型（edgeface_xs，0.293）误判。
// 换语料时看比值，不看绝对值：--reference=none 可以关掉参考跑。

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "core/engine.hpp"
#include "core/face_def.hpp"

// .cpp 里用 using-directive（头文件里绝不）：内核在 `facer::`，见 RFPLAN §6.1。
using namespace facer;

namespace fs = std::filesystem;

namespace {

// 每次 run_ab 都重新播种（见下的 rng.seed）：配对 A/B 的前提是两跑看到**同一次**抽样。
// 它以前只在程序启动时播一次，同进程里的第二跑就沿着上一次的序列继续抽 ——
// 同一个模型同一个语料会得到两个不同的 margin（实测 0.340668 vs 0.346036）。
constexpr unsigned WARP_SEED = 12345;
std::mt19937 rng(WARP_SEED);

double true_cosine(const cv::Mat& a, const cv::Mat& b) {
    double na = cv::norm(a), nb = cv::norm(b);
    if (na < 1e-9 || nb < 1e-9) return 0.0;
    return a.dot(b) / (na * nb);
}

// 给对齐后的 112×112 人脸图生成一组 warp 变体（含原图）。
std::vector<cv::Mat> warp_variants(const cv::Mat& aligned, int n = 12) {
    std::vector<cv::Mat> out;
    out.push_back(aligned.clone());  // 索引 0：原图

    const int h = aligned.rows, w = aligned.cols;
    const cv::Point2f center(w * 0.5f, h * 0.5f);

    for (int i = 0; i < n; ++i) {
        // 旋转 ±25°，缩放 0.85–1.15，平移 ±8 px，亮度 ±40
        double angle = (rng() % 5000) / 10000.0 * 50.0 - 25.0;
        double scale = 0.85 + (rng() % 3000) / 10000.0 * 0.30;
        float tx = (rng() % 1700) / 10000.0 * 16.0f - 8.0f;
        float ty = (rng() % 1700) / 10000.0 * 16.0f - 8.0f;
        double brightness = (rng() % 8001) / 10000.0 * 80.0 - 40.0;

        cv::Mat M = cv::getRotationMatrix2D(center, angle, scale);
        M.at<double>(0, 2) += tx;
        M.at<double>(1, 2) += ty;

        cv::Mat warped;
        cv::warpAffine(aligned, warped, M, {w, h}, cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

        if (std::abs(brightness) > 0.5) {
            warped.convertTo(warped, -1, 1.0, brightness);
        }
        out.push_back(std::move(warped));
    }
    return out;
}

// 给定检测器配置，对 data_dir 下每个身份注册，返回 {within_mean, between_mean, margin}。
struct ABResult {
    double within_mean = 0.0;
    double between_mean = 0.0;
    double margin = 0.0;
    int n_within = 0, n_between = 0;
    int dim = 0;      // 特征维数：不是 128/512 就说明这模型不是人脸 embedder
    int n_feat = 0;   // 成功提取的变体数（=0 时上面三个数全是 0，别当结论）
};

// 提前退出时用的空结果（调用方会把它当成“未测成”而不是 0 分）。
ABResult r_empty() { return ABResult{}; }

// verbose=false 用于参考模型那一跑：每人一行的进度输出只要一次。
ABResult run_ab(const std::string& det_model, int det_w, int det_h,
                const std::string& data_dir, const std::string& emb_model,
                cv::Size emb_size, const NetPreprocess& pre, bool verbose = true) {
    rng.seed(WARP_SEED);   // 配对比较的前提：被测试跑与参考跑的 warp 抽样逐字相同
    DNNConfig cfg = DNNConfig::cpu();
    Detector detector(det_model, {det_w, det_h}, 0.6f, 0.3f, 750, cfg);
    // 预处理是构造参数（与生产路径同一个理由）：变体特征与对齐窗口必须同源。
    FeatureExtractor extractor(emb_model, emb_size, cfg, pre);

    // 每人：所有变体的特征向量
    std::vector<std::vector<cv::Mat>> per_person_feats;
    std::vector<std::string> person_names;
    int total_feats = 0;
    int dim_observed = 0;

    for (const auto& entry : fs::directory_iterator(data_dir)) {
        if (!entry.is_directory()) continue;
        const std::string person = entry.path().filename().string();
        std::vector<cv::Mat> person_feats;

        for (const auto& photo : fs::directory_iterator(entry.path())) {
            if (!photo.is_regular_file()) continue;
            cv::Mat img = cv::imread(photo.path().string(), cv::IMREAD_COLOR);
            if (img.empty()) continue;

            std::vector<Face> dets = detector.detect(img);
            if (dets.empty()) continue;

            // 取第一张检测到的人脸对齐（对齐窗口 = embedder 输入尺寸，
            // 与 extract_face_feature(s) 的约定一致：那里是 extractor.inputSize()）
            cv::Mat aligned = align_detection(img, dets[0], {det_w, det_h}, emb_size,
                                              cv::BORDER_CONSTANT);
            if (aligned.empty()) continue;

            auto variants = warp_variants(aligned, 12);
            for (const auto& v : variants) {
                cv::Mat feat;
                try {
                    feat = extractor.extract(v);
                } catch (const cv::Exception& e) {
                    // 输入尺寸与图不符时 OpenCV 会抛：在这里直接停下比继续统计出
                    // 一堆 0 有用（embedder 的 input_shape 必须与图一致或用 --embed-input）
                    std::fprintf(stderr, "extract failed: %s\n", e.what());
                    return r_empty();
                }
                if (feat.empty()) continue;
                if (dim_observed == 0) dim_observed = (int)feat.total();
                person_feats.push_back(std::move(feat));
            }
        }

        total_feats += (int)person_feats.size();
        if (!person_feats.empty()) {
            per_person_feats.push_back(std::move(person_feats));
            person_names.push_back(person);
            if (verbose)
                std::printf("  %s: %d variant embeddings\n", person.c_str(),
                            (int)per_person_feats.back().size());
        }
    }

    // 同身份内两两 cosine
    double within_sum = 0.0;
    int within_n = 0;
    for (const auto& feats : per_person_feats) {
        for (size_t i = 0; i < feats.size(); ++i) {
            for (size_t j = i + 1; j < feats.size(); ++j) {
                within_sum += true_cosine(feats[i], feats[j]);
                ++within_n;
            }
        }
    }

    // 跨身份两两 cosine
    double between_sum = 0.0;
    int between_n = 0;
    for (size_t i = 0; i < per_person_feats.size(); ++i) {
        for (size_t j = i + 1; j < per_person_feats.size(); ++j) {
            for (const auto& a : per_person_feats[i]) {
                for (const auto& b : per_person_feats[j]) {
                    between_sum += true_cosine(a, b);
                    ++between_n;
                }
            }
        }
    }

    ABResult r;
    r.dim = dim_observed;
    r.n_feat = total_feats;
    r.within_mean = within_n ? within_sum / within_n : 0.0;
    r.between_mean = between_n ? between_sum / between_n : 0.0;
    r.margin = r.within_mean - r.between_mean;
    r.n_within = within_n;
    r.n_between = between_n;
    return r;
}

}  // namespace

int main(int argc, char* argv[]) {
    // 位置参数不变（<det_model> <det_w> <det_h> [data_dir]），新增的都是 --flag，
    // 这样旧的调用形式一字不改仍然成立。
    auto usage = [argv] {
        std::fprintf(stderr,
                     "Usage: %s <det_model> <det_w> <det_h> [data_dir]\n"
                     "         [--embedder=<path>] [--embed-input=<WxH>]\n"
                     "         [--embed-contract=<arcface|raw_pixels|zero_unit|imagenet>]\n"
                     "         [--embed-mean=r,g,b] [--embed-std=r,g,b]  "
                     "(0..255 像素域，按模型看到的通道序)\n"
                     "         [--embed-swaprb=0|1]\n"
                     "         [--reference=<path|none>]  同语料参考模型，默认 "
                     "models/mobilefacenet.onnx（112x112, arcface 契约）\n"
                     "  flag 按出现顺序生效，后面的覆盖前面的。\n"
                     "  Example: %s models/yunet_120x160.onnx 160 120\n"
                     "           %s models/yunet_120x160.onnx 160 120 data/ "
                     "--embedder=models/edgeface_xxs.onnx\n"
                     "           %s models/yunet_120x160.onnx 160 120 data/ "
                     "--embedder=models/mobilenetv2.onnx --embed-contract=imagenet\n",
                     argv[0], argv[0], argv[0], argv[0]);
    };

    std::vector<std::string> pos;
    std::string emb_model = "models/mobilefacenet.onnx";
    std::string ref_model = "models/mobilefacenet.onnx";   // 同语料参考；none = 关掉
    cv::Size emb_size{112, 112};
    NetPreprocess pre = NetPreprocess::arcface();

    auto take_flag = [argv](int i, const char* name, std::string& out) {
        std::string p = std::string(name) + "=";
        std::string a = argv[i];
        if (a.rfind(p, 0) != 0) return false;
        out = a.substr(p.size());
        return true;
    };

    // 逗号分隔的三元组（按模型看到的通道序，0..255 像素域）—— 与 model card 逐字对应。
    auto take_triple = [argv](int i, const char* name, double out[3]) {
        const std::string p = std::string(name) + "=";
        const std::string a = argv[i];
        if (a.rfind(p, 0) != 0) return false;
        return std::sscanf(a.c_str() + p.size(), "%lf,%lf,%lf", &out[0], &out[1], &out[2]) == 3;
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i], v;
        if (a == "-h" || a == "--help") { usage(); return 1; }
        if (take_flag(i, "--embedder", v)) {
            emb_model = v;
        } else if (take_flag(i, "--embed-input", v)) {
            int w = 0, h = 0;
            if (std::sscanf(v.c_str(), "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) {
                std::fprintf(stderr, "bad --embed-input: %s (期望 WxH，如 112x112)\n", v.c_str());
                return 2;
            }
            emb_size = {w, h};
        } else if (take_flag(i, "--embed-contract", v)) {
            if (v == "arcface")          pre = NetPreprocess::arcface();
            else if (v == "raw_pixels")  pre = NetPreprocess::raw_pixels();
            else if (v == "zero_unit")   pre = NetPreprocess::zero_unit();
            else if (v == "imagenet")    pre = NetPreprocess::imagenet();
            else {
                std::fprintf(stderr, "bad --embed-contract: %s "
                                     "(期望 arcface|raw_pixels|zero_unit|imagenet)\n", v.c_str());
                return 2;
            }
        } else if (take_triple(i, "--embed-mean", pre.mean)) {
            // 已经写进 pre.mean 了
        } else if (take_flag(i, "--embed-std", v)) {
            double s[3];
            if (std::sscanf(v.c_str(), "%lf,%lf,%lf", &s[0], &s[1], &s[2]) != 3) {
                std::fprintf(stderr, "bad --embed-std: %s (期望 r,g,b，如 58.395,57.12,57.375)\n",
                             v.c_str());
                return 2;
            }
            for (int c = 0; c < 3; ++c) pre.inv_std[c] = 1.0 / s[c];
        } else if (take_flag(i, "--embed-range", v)) {
            // 旧旋钮不静默接受：契约现在是逐通道的。(p*(hi-lo)+255*lo)/255 这条旧式子
            // 换到 mean/std 坐标：mean = -255*lo/(hi-lo)，std = 255/(hi-lo)。
            float lo = 0, hi = 0;
            if (std::sscanf(v.c_str(), "%f:%f", &lo, &hi) == 2 && hi > lo) {
                const double std_old = 255.0 / (hi - lo);
                const double mean_old = -255.0 * lo / (hi - lo);
                std::fprintf(stderr,
                             "--embed-range 没了（契约现在是逐通道的）。%g:%g 等价于\n"
                             "  --embed-mean=%.9g,%.9g,%.9g --embed-std=%.9g,%.9g,%.9g\n",
                             (double)lo, (double)hi, mean_old, mean_old, mean_old,
                             std_old, std_old, std_old);
            } else {
                std::fprintf(stderr, "--embed-range 没了（契约现在是逐通道的）："
                                     "用 --embed-contract / --embed-mean / --embed-std\n");
            }
            return 2;
        } else if (take_flag(i, "--embed-swaprb", v)) {
            pre.swap_rb = (v == "1" || v == "true");
        } else if (take_flag(i, "--reference", v)) {
            ref_model = v;
        } else if (a.rfind("--", 0) == 0) {
            std::fprintf(stderr, "unknown flag: %s\n", a.c_str());
            usage();
            return 2;
        } else {
            pos.push_back(a);
        }
    }

    if (pos.size() < 3) { usage(); return 1; }
    if (!pre.valid()) {
        std::fprintf(stderr, "embed-std 必须非零且有限（got inv_std=%g %g %g）\n",
                     pre.inv_std[0], pre.inv_std[1], pre.inv_std[2]);
        return 2;
    }

    const std::string& det_model = pos[0];
    const int det_w = std::atoi(pos[1].c_str());
    const int det_h = std::atoi(pos[2].c_str());
    const std::string data_dir = (pos.size() > 3) ? pos[3] : std::string("data/");

    std::printf("=== Augmentation A/B ===\n");
    std::printf("Detector: %s (%dx%d)\n", det_model.c_str(), det_w, det_h);
    std::printf("Data dir: %s\n", data_dir.c_str());
    std::printf("Embedder: %s (%dx%d), contract: mean=%g,%g,%g std=%g,%g,%g swap_rb=%d\n",
                emb_model.c_str(), emb_size.width, emb_size.height,
                pre.mean[0], pre.mean[1], pre.mean[2],
                (pre.inv_std[0] ? 1.0 / pre.inv_std[0] : 0.0),
                (pre.inv_std[1] ? 1.0 / pre.inv_std[1] : 0.0),
                (pre.inv_std[2] ? 1.0 / pre.inv_std[2] : 0.0),
                pre.swap_rb ? 1 : 0);
    std::printf("Warp seed: %u, 12 warps + original per identity\n\n", WARP_SEED);

    // 模型路径写错时 OpenCV 在构造 FeatureExtractor 时抛：harness 也要给一句能读的错，
    // 而不是 terminate called（参考模型同理）。
    ABResult r;
    try {
        r = run_ab(det_model, det_w, det_h, data_dir, emb_model, emb_size, pre);
    } catch (const cv::Exception& e) {
        std::fprintf(stderr, "embedder 加载失败（%s）：%s\n", emb_model.c_str(), e.what());
        return 3;
    }

    // 参考模型：同一 data_dir、同一 warp 种子，只有 embedder 与喂法换成仓库默认。
    // 它就是这条语料上“已知能用的分数”，判据跟它比，不跟 AGENTS 里的历史数字比。
    const bool ref_is_same =
        (ref_model == emb_model) && (emb_size == cv::Size(112, 112)) &&
        pre.mean[0] == 127.5 && pre.mean[1] == 127.5 && pre.mean[2] == 127.5 &&
        pre.inv_std[0] == 1.0 / 127.5 && pre.inv_std[1] == 1.0 / 127.5 &&
        pre.inv_std[2] == 1.0 / 127.5 && pre.swap_rb;
    ABResult ref = r_empty();
    if (!ref_model.empty() && ref_model != "none" && !ref_is_same) {
        std::printf("\n--- reference run: %s (112x112, arcface 契约) ---\n", ref_model.c_str());
        try {
            ref = run_ab(det_model, det_w, det_h, data_dir, ref_model, cv::Size(112, 112),
                         NetPreprocess::arcface(), /*verbose=*/false);
        } catch (const cv::Exception& e) {
            std::fprintf(stderr, "reference 加载失败（%s）：%s —— 比值不可用，只好看绝对值本身。\n",
                         ref_model.c_str(), e.what());
        }
    }

    std::printf("\n=== Result ===\n");
    std::printf("feature dim                 : %d\n", r.dim);
    std::printf("variant embeddings          : %d\n", r.n_feat);
    std::printf("within-identity mean cosine : %+.6f (%d pairs)\n", r.within_mean,
                r.n_within);
    std::printf("between-identity mean cosine: %+.6f (%d pairs)\n", r.between_mean,
                r.n_between);
    std::printf("margin                      : %+.6f\n", r.margin);

    // 嗂错的输入约定不会报错，只会把两个均值一起推高（SFace 表：[0,255] 下
    // 跳人 0.010、其它约定 0.78–0.91）。不提醒就会有人拿 within≈0.99 当“效果好”。
    if (r.n_feat == 0) {
        std::printf("\nWARNING: 没提到任何特征 —— 上面的数字不是结果。\n");
    } else if (r.within_mean > 0.98 && r.between_mean > 0.90) {
        std::printf("\nWARNING: within 与 between 同时接近 1 —— 典型“输入约定喂错”的形状。\n"
                    "         查 docs/models.md#swapping-the-embedder，换 --embed-contract / "
                    "--embed-mean / --embed-std / --embed-swaprb 重跑。\n");
    } else if (ref.n_feat > 0 && ref.margin > 0.02) {
        const double ratio = r.margin / ref.margin;
        if (ratio < 0.50)
            std::printf("\nNOTE: margin 只有同语料参考模型的 %.2f 倍 —— 要么不是人脸识别模型，"
                        "要么预处理不对。\n", ratio);
        else if (ratio < 0.95)
            std::printf("\nNOTE: margin 是参考模型的 %.2f 倍（比参考差，但不是“没认出来”的形状）。\n",
                        ratio);
    } else if (ref_model == "none" && r.margin < 0.30) {
        // 没有参考可比时才退回绝对线，并说明它不是判据。
        std::printf("\nNOTE: margin <0.30 —— 但没有参考模型可比（--reference=none），"
                    "这条绝对线是语料相关的，别当判据。\n");
    }

    if (ref.n_feat > 0) {
        std::printf("\nreference (同语料、同 warp 抽样): within %+.6f, between %+.6f, margin %+.6f\n",
                    ref.within_mean, ref.between_mean, ref.margin);
        std::printf("model / reference margin 比值 : %.3f  (%s vs %s)\n",
                    ref.margin ? r.margin / ref.margin : 0.0, emb_model.c_str(),
                    ref_model.c_str());
    } else if (!ref_is_same && !ref_model.empty() && ref_model != "none") {
        std::printf("\nreference 没跑出特征（%s：加载失败，或这份语料里检不到脸）—— "
                    "比值不可用，只好看绝对值本身。\n", ref_model.c_str());
    }
    std::printf("跨语比的绝对数字没有意义：身份集变了，warp 抽样也跟着变。\n");

    return 0;
}
