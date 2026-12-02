// =============================================================================
// tests/preprocess.cpp — 钉死 embedder 的输入预处理契约
//
// 为什么单独有这个测试：归一化区间 / RGB-BGR 是**模型契约**，它错的方式不是崩溃、不是
// 报错、不是 NaN，而是“所有分数变差、自匹配仍然 1.0000”（docs/models.md 有实测表）。
// 这类东西不能靠 review 和记忆，尤其当它已经变成旋钮 —— 所以断言它。
//
// 两半：
//   1) blob 层的纯数值，**不加载模型**（CI 不下载权重，见 .github/workflows/ci.yml）：
//      默认值必须与改造前那条式子逐位相同（穷举 u8 的 256 个取值），
//      其它约定必须等于它们声称的那个仿射。
//   2) 特征层（有权重才跑，没权重就跳过并打印原因）：错的区间不会让自匹配掉下来。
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

    // (1) 默认值逐位不变。这是“README / docs 里已发布的分数仍然成立”的断言形式。
    cv::Mat legacy = legacy_blob({probe}, shape);
    cv::Mat current = face_blob({probe}, shape, EmbedderPreprocess{});
    bool bit_equal = legacy.dims == current.dims && legacy.size == current.size &&
                     std::memcmp(current.data, legacy.data,
                                 legacy.total() * legacy.elemSize()) == 0;
    check(bit_equal, "default knobs reproduce the pre-refactor (p/255 - 0.5)/0.5 bit for bit");

    // 元素顺序：blob 是 1xCxHxW（连续），展平成 Cx(H*W) 才能按 (通道, 列) 取。
    auto at = [](const cv::Mat& b, int c, int x) {
        return flatten(b).at<float>(c, x);
    };
    bool channel_order = true;
    for (int p = 0; p < 256; ++p) {
        const cv::Vec3b px = probe.at<cv::Vec3b>(0, p);
        const double expect_r = (px[2] / 255.0 - 0.5) / 0.5;   // 通道 0 = R
        if (std::fabs(at(current, 0, p) - expect_r) > 1e-6) channel_order = false;
    }
    check(channel_order, "channel 0 of the blob is R (swap_rb=1 default)");

    // swap_rb=0 必须把通道换回 BGR（不是“没生效”，是“真的换了”）。
    cv::Mat bgr = face_blob({probe}, shape, EmbedderPreprocess{-1.0f, 1.0f, false});
    bool swapped = true;
    for (int p = 0; p < 256; ++p) {
        const cv::Vec3b px = probe.at<cv::Vec3b>(0, p);
        const double expect_b = (px[0] / 255.0 - 0.5) / 0.5;   // 通道 0 = B
        if (std::fabs(at(bgr, 0, p) - expect_b) > 1e-6) swapped = false;
    }
    check(swapped, "swap_rb=0 feeds OpenCV's BGR order through");

    // (2) 两个文档里给的替代约定，必须等于它们声称的仿射。
    struct Want { const char* name; EmbedderPreprocess pre; double (*fn)(int); };
    const Want wants[] = {
        // opencv_zoo SFace：归一化在图里，所以要原始 0..255 像素
        {"[0,255] == raw pixels (SFace 2021dec)", {0.0f, 255.0f, true},
         [](int p) { return static_cast<double>(p); }},
        // (p-127.5)/128 风格：区间端点不是 255，是 0.99609375
        {"[-0.99609375,0.99609375] == (p-127.5)/128", {-0.99609375f, 0.99609375f, true},
         [](int p) { return (p - 127.5) / 128.0; }},
    };
    for (const Want& w : wants) {
        cv::Mat blob = face_blob({probe}, shape, w.pre);
        double worst = 0.0;
        for (int p = 0; p < 256; ++p) {
            const cv::Vec3b px = probe.at<cv::Vec3b>(0, p);
            worst = std::max(worst, std::fabs(at(blob, 0, p) - w.fn(px[2])));
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%s (max error %.3g)", w.name, worst);
        check(worst < 1e-4, buf);
    }

    // (3) 区间退化必须被上层拦住（validate_config），blob 层这里只记录它“不崩”。
    //     相等端点会让整个 blob 变成常数：网络输出与输入无关，正是“不报错、全错”那一类。
    cv::Mat flat = face_blob({probe}, shape, EmbedderPreprocess{0.0f, 0.0f, true});
    bool constant = true;
    for (int c = 0; c < 3; ++c) {
        const float v = at(flat, c, 0);
        for (int p = 1; p < 256; ++p) {
            if (at(flat, c, p) != v) constant = false;
        }
    }
    check(constant, "lo==hi collapses the blob to a constant (why validate_config rejects it)");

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

            auto feature_with = [&](const EmbedderPreprocess& pre) {
                FeatureExtractor e(model, cv::Size(112, 112), DNNConfig::cpu(), pre);
                return e.extract(crop);
            };
            auto cos = [](const cv::Mat& a, const cv::Mat& b) {
                return a.dot(b) / (cv::norm(a) * cv::norm(b));
            };
            cv::Mat ok = feature_with(EmbedderPreprocess{});
            cv::Mat wrong = feature_with(EmbedderPreprocess{0.0f, 1.0f, true});
            const double d = cos(ok, wrong);

            // 错的区间“看起来完全正常”——这正是这个契约危险的地方：同样的维度、同样
            // 有限的量级、自匹配照样是 1.0000。注意 extract() 返回的是网络的原始输出，
            // **不做** L2 归一化（归一化发生在 feature_fusion，见 AGENTS.md 的特征空间契约），
            // 所以这里断言的是“像正常特征”，不是“单位长度”。
            bool plausible = wrong.cols == ok.cols && wrong.total() == ok.total() &&
                             cv::checkRange(wrong, false) && cv::norm(wrong) > 1.0 &&
                             cv::norm(wrong) < 100.0;
            check(plausible, "a wrong range still yields a plausible-looking feature vector");
            check(std::fabs(cos(wrong, wrong) - 1.0) < 1e-6,
                  "self-match is still 1.0000 under the wrong convention (no self-test catches it)");
            check(d < 0.999,
                  "a wrong range really does move the feature (so the knob is load-bearing)");
            char buf[128];
            std::snprintf(buf, sizeof(buf),
                          "cos(correct [-1,1], wrong [0,1]) = %+.6f  <- self-match stays 1.0",
                          d);
            std::printf("       %s\n", buf);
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
