// =============================================================================
// tests/preprocess.cpp — 钉死网络输入契约（NetPreprocess）
//
// 为什么单独有这个测试：mean/std/通道序是**模型契约**，它错的方式不是崩溃、不是报错、
// 不是 NaN，而是“所有分数变差、自匹配仍然 1.0000”（docs/models.md 有实测表）。
// 这类东西不能靠 review 和记忆，尤其当它已经变成旋钮 —— 所以断言它。
//
// 两半：
//   1) blob 层的纯数值，**不加载模型**（CI 不下载权重，见 .github/workflows/ci.yml）：
//      默认契约必须与改造前那条式子逐位相同（穷举 u8 的 256 个取值），
//      其它约定必须等于它们声称的那个仿射。
//   2) 特征层（有权重才跑，没权重就跳过并打印原因）：错的约定不会让自匹配掉下来。
// =============================================================================
#include "core/engine.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

static int g_failures = 0;

static void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

// 改造**之前** face_blob 里那条式子，原样重写在这里（blobFromImages + (x-0.5)/0.5）。
// 故意写第二份：它代表“已发布的那些分数是在什么预处理下算出来的”，是这份测试的锚点。
// 1xCxHxW -> Cx(H*W)：blobFromImages 的输出是连续的，reshape 不拷贝。
static cv::Mat flatten(const cv::Mat& blob) {
    return blob.reshape(1, blob.size[1]);
}

static cv::Mat legacy_blob(const std::vector<cv::Mat>& imgs, const cv::Size& size) {
    cv::Mat blob = cv::dnn::blobFromImages(imgs, 1.0 / 255.0, size, cv::Scalar(),
                                           /*swapRB=*/true);
    blob = (blob - 0.5) / 0.5;
    return blob;
}

// 把一张 u8 图按“原始 float”搬进 blob：这是非默认契约那条路的起点（scale 1.0）。
static cv::Mat raw_blob(const std::vector<cv::Mat>& imgs, const cv::Size& size, bool swap_rb) {
    return cv::dnn::blobFromImages(imgs, 1.0, size, cv::Scalar(), swap_rb);
}

using facer::NetPreprocess;

// 逐通道 mean/std（std 用除法写在这里 —— 测试要独立于实现里的“乘 1/std”），
// 通道序 = 模型看到的序。
static NetPreprocess triple(const double mean[3], const double stdv[3], bool swap_rb) {
    NetPreprocess p;
    for (int c = 0; c < 3; ++c) {
        p.mean[c] = mean[c];
        p.inv_std[c] = 1.0 / stdv[c];
    }
    p.swap_rb = swap_rb;
    return p;
}

int main() {
    using namespace facer;

    // --- blob 层：一张 256x1 的图，每个列都是一种 u8 取值组合 ---------------------
    // 通道各不相同，所以 swapRB 错了会被看见；256 列穷举 u8，不靠抽样。
    cv::Mat probe(1, 256, CV_8UC3);
    for (int p = 0; p < 256; ++p) {
        probe.at<cv::Vec3b>(0, p) = cv::Vec3b(
            static_cast<uchar>(p),                      // B
            static_cast<uchar>((p * 7) & 0xFF),         // G
            static_cast<uchar>((p * 13) & 0xFF));       // R
    }
    const cv::Size shape(256, 1);   // 与 probe 同尺寸：blobFromImages 不做重采样，逐元素可比

    // 元素顺序：blob 是 1xCxHxW（连续），展平成 Cx(H*W) 才能按 (通道, 列) 取。
    auto at = [](const cv::Mat& b, int c, int x) {
        return flatten(b).at<float>(c, x);
    };

    // (1) 默认契约逐位不变。这是“README / docs 里已发布的分数仍然成立”的断言形式。
    cv::Mat legacy = legacy_blob({probe}, shape);
    cv::Mat current = face_blob({probe}, shape, NetPreprocess{});
    bool bit_equal = legacy.dims == current.dims && legacy.size == current.size &&
                     std::memcmp(current.data, legacy.data,
                                 legacy.total() * legacy.elemSize()) == 0;
    check(bit_equal, "default contract reproduces the pre-refactor (p/255 - 0.5)/0.5 bit for bit");
    check(NetPreprocess{}.is_arcface() && NetPreprocess::same(NetPreprocess{}, NetPreprocess::arcface()),
          "the default value IS NetPreprocess::arcface() (no two defaults drifting apart)");

    // (2) 通道序契约：swap_rb=1 时 blob 的通道 0 是 R。
    bool channel_order = true;
    for (int p = 0; p < 256; ++p) {
        const cv::Vec3b px = probe.at<cv::Vec3b>(0, p);
        const double expect_r = (px[2] / 255.0 - 0.5) / 0.5;   // 通道 0 = R
        if (std::fabs(at(current, 0, p) - expect_r) > 1e-6) channel_order = false;
    }
    check(channel_order, "channel 0 of the blob is R (swap_rb=1 default)");

    // swap_rb=0 必须把通道换回 BGR（不是“没生效”，是“真的换了”）。
    NetPreprocess bgr_contract = NetPreprocess::arcface();
    bgr_contract.swap_rb = false;
    cv::Mat bgr = face_blob({probe}, shape, bgr_contract);
    bool swapped = true;
    for (int p = 0; p < 256; ++p) {
        const cv::Vec3b px = probe.at<cv::Vec3b>(0, p);
        const double expect_b = (px[0] / 255.0 - 0.5) / 0.5;   // 通道 0 = B
        if (std::fabs(at(bgr, 0, p) - expect_b) > 1e-6) swapped = false;
    }
    check(swapped, "swap_rb=0 feeds OpenCV's BGR order through");

    // (3) **逐通道**是这次的全部意义：三个不同的 std 必须给出三条不同的斜率。
    //     单标量 scalefactor（blobFromImage 的老签名）表达不了这个，所以它是可回归的
    //     新能力，不是“写法换了”。
    const double pm[3] = {123.675, 116.28, 103.53};      // ImageNet，RGB 序（= torchvision x255）
    const double ps[3] = {58.395, 57.12, 57.375};
    cv::Mat per_channel = face_blob({probe}, shape, triple(pm, ps, true));
    double worst_per_channel = 0.0;
    for (int c = 0; c < 3; ++c) {
        for (int p = 0; p < 256; ++p) {
            const cv::Vec3b px = probe.at<cv::Vec3b>(0, p);
            const double got_px = (c == 0) ? px[2] : (c == 1 ? px[1] : px[0]);   // R,G,B
            const double want = (got_px - pm[c]) / ps[c];
            worst_per_channel = std::max(worst_per_channel, std::fabs(at(per_channel, c, p) - want));
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "per-channel mean/std == torchvision Normalize(x255) (max error %.3g)",
                  worst_per_channel);
    check(worst_per_channel < 2e-5, buf);
    bool stds_differ = std::fabs(1.0 / ps[0] - 1.0 / ps[2]) > 1e-4;   // R 与 B 的 std 差 2%
    check(stds_differ, "the ImageNet triple really has three different stds");

    // (4) NetPreprocess::imagenet() 就是上面那份三元组 —— 文档表里的数与代码常量同源。
    cv::Mat via_preset = face_blob({probe}, shape, NetPreprocess::imagenet());
    check(std::memcmp(via_preset.data, per_channel.data,
                      via_preset.total() * via_preset.elemSize()) == 0,
          "NetPreprocess::imagenet() is that verbatim triple, not a paraphrase of it");

    // (5) 文档里给的其它约定，必须等于它们声称的仿射。
    const double m1275[3] = {127.5, 127.5, 127.5}, s128[3] = {128.0, 128.0, 128.0};
    struct Want { const char* name; NetPreprocess pre; double (*fn)(int); };
    const Want wants[] = {
        // opencv_zoo SFace：归一化在图里，所以要原始 0..255 像素
        {"raw pixels (SFace 2021dec: mean 0, std 1)", NetPreprocess::raw_pixels(),
         [](int p) { return static_cast<double>(p); }},
        // 它 model card 里的 1/255 喂法（实测是错的那一种，留作反例）
        {"[0,1] (the documented-but-wrong SFace feeding)", NetPreprocess::zero_unit(),
         [](int p) { return p / 255.0; }},
        // (p-127.5)/128 风格：端点不是 1.0，是 0.99609375
        {"(p-127.5)/128", triple(m1275, s128, true),
         [](int p) { return (p - 127.5) / 128.0; }},
    };
    for (const Want& w : wants) {
        cv::Mat blob = face_blob({probe}, shape, w.pre);
        double worst = 0.0;
        for (int p = 0; p < 256; ++p) {
            const cv::Vec3b px = probe.at<cv::Vec3b>(0, p);
            worst = std::max(worst, std::fabs(at(blob, 0, p) - w.fn(px[2])));
        }
        char b[128];
        std::snprintf(b, sizeof(b), "%s (max error %.3g)", w.name, worst);
        check(worst < 1e-4, b);
    }

    // (6) 契约与通道序是独立的两件事：同一组数字、按模型看到的序写，换成 swap_rb=0 时必须
    //     把三元组反过来，结果才与 RGB 那条一样。这条断言就是“抄 card 零算术”那条规则本身。
    const double rgb_m[3] = {10.0, 20.0, 30.0}, rgb_s[3] = {1.0, 2.0, 4.0};
    const double bgr_m[3] = {30.0, 20.0, 10.0}, bgr_s[3] = {4.0, 2.0, 1.0};
    cv::Mat a = face_blob({probe}, shape, triple(rgb_m, rgb_s, true));
    cv::Mat b2 = face_blob({probe}, shape, triple(bgr_m, bgr_s, false));
    // a 的 blob 通道序是 R,G,B（已 swap）；b2 的是 B,G,R（没 swap）。所以“模型看到的第 c
    // 个通道”在 a 里是 c、在 b2 里是 2-c：两边逐位相等才是“同一份契约”。
    bool model_view_equal = true, physically_equal = true;
    for (int c = 0; c < 3; ++c) {
        for (int p = 0; p < 256; ++p) {
            if (at(a, c, p) != at(b2, 2 - c, p)) model_view_equal = false;
            if (at(a, c, p) != at(b2, c, p)) physically_equal = false;
        }
    }
    check(model_view_equal,
          "mean/std are written in the MODEL's channel order (swap_rb=0 => reverse the triple)");
    check(!physically_equal, "swap_rb really moves the pixels (it is not just a label)");

    // (7) identity() = 检测器今天的做法：blob 一个位都不动。
    cv::Mat det_blob = raw_blob({probe}, shape, false);
    cv::Mat untouched = det_blob.clone();
    apply_preprocess(det_blob, NetPreprocess::identity());
    check(std::memcmp(det_blob.data, untouched.data, det_blob.total() * det_blob.elemSize()) == 0,
          "NetPreprocess::identity() leaves the blob bit-identical (the detector fast path)");
    cv::Mat raw_affine = raw_blob({probe}, shape, true);
    cv::Mat raw_copy = raw_affine.clone();
    apply_preprocess(raw_affine, NetPreprocess::raw_pixels());
    check(std::memcmp(raw_affine.data, raw_copy.data, raw_affine.total() * raw_affine.elemSize()) == 0,
          "raw_pixels() (mean 0, std 1) really means 'feed the pixels'");

    // (8) 退化契约必须被上层拦住（validate_config），blob 层这里只记录它“不崩”。
    //     std=inf（inv_std=0）会让整段 blob 变成常数：网络输出与输入无关，
    //     正是“不报错、全错”那一类。
    NetPreprocess collapsed = NetPreprocess::arcface();
    for (int c = 0; c < 3; ++c) collapsed.inv_std[c] = 0.0;
    cv::Mat flat = raw_blob({probe}, shape, true);
    apply_preprocess(flat, collapsed);
    bool constant = true;
    for (int c = 0; c < 3; ++c) {
        const float v = at(flat, c, 0);
        for (int p = 1; p < 256; ++p) {
            if (at(flat, c, p) != v) constant = false;
        }
    }
    check(constant, "inv_std=0 collapses the blob to a constant (why validate_config rejects it)");
    check(!collapsed.valid() && NetPreprocess::arcface().valid(),
          "NetPreprocess::valid() rejects it (validate_config's std>0 rule lives here)");

    // --- 特征层：需要权重，CI 里没有就跳过（跳过≠通过，所以打印得很明确） ---------
    const char* model = "models/mobilefacenet.onnx";
    cv::Mat img = cv::imread("data/alice/meir.jpg");
    FeatureExtractor* ex = nullptr;
    if (!img.empty()) {
        try {
            ex = new FeatureExtractor(model, cv::Size(112, 112), DNNConfig::cpu());
        } catch (const cv::Exception&) {
            ex = nullptr;
        }
    }
    if (!ex || img.empty()) {
        std::printf("  [SKIP] feature-layer half: no weights / no data/ (CI runs this way)\n");
    } else {
        Detector det("models/yunet_120x160.onnx", cv::Size(160, 120));
        cv::Size disp = cv::Size(160, 120) * 6;
        cv::Mat canvas = letterbox(img, disp);
        std::vector<Face> dets = det.detect(canvas);
        check(!dets.empty(), "detect one face for the feature-layer half");
        if (!dets.empty()) {
            cv::Mat crop = align_detection(canvas, dets[0], disp);
            check(!crop.empty(), "align the crop");

            auto feature_with = [&](const NetPreprocess& pre) {
                FeatureExtractor e(model, cv::Size(112, 112), DNNConfig::cpu(), pre);
                return e.extract(crop);
            };
            auto cos = [](const cv::Mat& a, const cv::Mat& b) {
                return a.dot(b) / (cv::norm(a) * cv::norm(b));
            };
            cv::Mat ok = feature_with(NetPreprocess::arcface());
            cv::Mat wrong = feature_with(NetPreprocess::zero_unit());
            const double d = cos(ok, wrong);

            // 错的契约“看起来完全正常”——这正是这个契约危险的地方：同样的维度、同样
            // 有限的量级、自匹配照样是 1.0000。注意 extract() 返回的是网络的原始输出，
            // **不做** L2 归一化（归一化发生在 feature_fusion，见 AGENTS.md 的特征空间契约），
            // 所以这里断言的是“像正常特征”，不是“单位长度”。
            bool plausible = wrong.cols == ok.cols && wrong.total() == ok.total() &&
                             cv::checkRange(wrong, false) && cv::norm(wrong) > 1.0 &&
                             cv::norm(wrong) < 100.0;
            check(plausible, "a wrong contract still yields a plausible-looking feature vector");
            check(std::fabs(cos(wrong, wrong) - 1.0) < 1e-6,
                  "self-match is still 1.0000 under the wrong contract (no self-test catches it)");
            check(d < 0.999,
                  "a wrong contract really does move the feature (so the knobs are load-bearing)");
            char b[128];
            std::snprintf(b, sizeof(b),
                          "cos(correct arcface, wrong [0,1]) = %+.6f  <- self-match stays 1.0",
                          d);
            std::printf("       %s\n", b);
        }
        delete ex;
    }

    if (g_failures) {
        std::printf("preprocess: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("preprocess: all checks passed\n");
    return 0;
}
