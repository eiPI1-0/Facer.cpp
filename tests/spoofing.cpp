// =============================================================================
// tests/spoofing.cpp — 钉死 spoofing 的纯函数部分（PLAN.md §14）
//
// 为什么单独有这个测试：活体判定的错法不是崩溃，是"裁剪窗口偏了几像素"和"缓存
// 替走开的骗子留着 real"——两者产出的判定都**看上去完全正常**。所以这里钉四件
// 不需要权重的事：
//   1) 裁剪几何（spoof_crop_window，与上游 onnx_inference.py 的 _crop_face 同算法：
//      中心外扩、clip 到图内、不 pad）；
//   2) 分数 -> 判定的门槛语义（liveness_pass，含 0.0 边界 = argmax==Real）；
//   3) 按轨迹的判定缓存（LivenessCache：实测帧覆盖**包括假判定**，外推帧沿用，
//      超 max_lost 作废）；
//   4) 线协议（identify_to_json：有判定必带 liveness，没判定必缺席——不是 0）。
// 有权重的部分（模型在真人脸上给高分）是手跑的校准，不进 ctest（CI 不下载权重）。
// =============================================================================
#include "core/spoof.hpp"

#include "app/api.hpp"

#include <cmath>
#include <cstdio>
#include <string>

static int g_failures = 0;

static void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

static facer::BndBox_xyxy box(float x1, float y1, float x2, float y2) {
    facer::BndBox_xyxy b;
    b.top_left = {x1, y1};
    b.bottom_right = {x2, y2};
    return b;
}

int main() {
    std::printf("spoofing:\n");

    // --- 1) 裁剪几何 ---------------------------------------------------------
    {
        // 中心框：窗口 = 框外扩 scale 倍、居中、包含框。
        cv::Rect w = facer::spoof_crop_window(box(100, 100, 150, 150), 2.7, 640, 480);
        check(w.width > 0 && w.height > 0, "a centered box yields a window");
        check(w.x <= 100 && w.y <= 100 && w.x + w.width - 1 >= 150 &&
                  w.y + w.height - 1 >= 150,
              "the window covers the whole box");
        const double cx = w.x + (w.width - 1) / 2.0;
        const double cy = w.y + (w.height - 1) / 2.0;
        check(std::fabs(cx - 125.0) <= 1.0 && std::fabs(cy - 125.0) <= 1.0,
              "the window is centered on the box");
        check(std::fabs(w.width - 135.0) <= 2.0 && std::fabs(w.height - 135.0) <= 2.0,
              "the window is scale x the box (50 * 2.7 = 135)");

        // 贴右边缘：窗口 clip 到图内（不 pad、不越界）。
        cv::Rect e = facer::spoof_crop_window(box(380, 100, 399, 150), 2.7, 400, 480);
        check(e.x >= 0 && e.y >= 0 && e.x + e.width - 1 <= 399 && e.y + e.height - 1 <= 479,
              "an edge box clips the window inside the frame");

        // 框比图还大：scale 被"框放得进图"收紧，窗口不越界。
        cv::Rect big = facer::spoof_crop_window(box(0, 0, 399, 479), 2.7, 400, 480);
        check(big.x == 0 && big.y == 0 && big.width == 400 && big.height == 480,
              "an over-large box yields exactly the frame");

        // 退化框 / 非法 scale / NaN：空 Rect，classify 据此给 ran=false。
        check(facer::spoof_crop_window(box(100, 100, 100, 150), 2.7, 640, 480).width == 0,
              "a zero-width box yields an empty Rect");
        check(facer::spoof_crop_window(box(100, 100, 150, 150), 0.0, 640, 480).width == 0,
              "scale 0 yields an empty Rect");
        check(facer::spoof_crop_window(box(NAN, 100, 150, 150), 2.7, 640, 480).width == 0,
              "a NaN box yields an empty Rect");
    }

    // --- 2) 分数 -> 判定 -----------------------------------------------------
    {
        check(facer::liveness_pass(0.0f, 0.0f),
              "score == thresh passes (0.0 default = argmax==Real)");
        check(!facer::liveness_pass(-0.0001f, 0.0f), "just below thresh fails");
        check(facer::liveness_pass(0.5f, 0.5f), "equality passes on any thresh");
        check(!facer::liveness_pass(0.4999f, 0.5f), "just below a positive thresh fails");
    }

    // --- 3) 判定缓存 ---------------------------------------------------------
    {
        facer::LivenessCache c;
        check(c.empty(), "starts empty");
        float s = 0.0f;
        bool live = false;
        c.put(7, 0.9f, true, 1);
        check(c.get(7, 1, 5, s, live) && live && s == 0.9f,
              "a measured frame stores the verdict");
        c.put(7, -0.3f, false, 2);
        check(c.get(7, 2, 5, s, live) && !live && s == -0.3f,
              "a fake verdict OVERWRITES the old real one");
        check(c.get(7, 4, 5, s, live) && !live && s == -0.3f,
              "an extrapolated frame reuses the last measured verdict");
        c.expire(10, 5);
        check(c.empty(), "expire drops verdicts older than max_lost");
        check(!c.get(7, 10, 5, s, live), "an expired verdict is not served");
    }

    // --- 4) 线协议 -----------------------------------------------------------
    {
        facer::IdentifyResult r;
        r.source = "test";
        r.image_w = 640;
        r.image_h = 480;
        r.det_w = 160;
        r.det_h = 120;
        r.gallery_size = 1;
        facer::FaceResult f;
        f.index = 0;
        f.bbox = {1, 2, 3, 4};
        f.det_score = 0.9f;
        f.aligned = true;
        r.faces.push_back(f);
        const facer::IdentifyOptions opt;

        std::string j = facer::identify_to_json(r, opt);
        check(j.find("\"liveness\"") == std::string::npos,
              "no verdict -> the field is absent (not a fabricated 0)");

        r.faces[0].liveness = facer::LivenessVerdict{0.42f, true};
        j = facer::identify_to_json(r, opt);
        check(j.find("\"liveness\":{\"score\":0.4200,\"live\":true}") != std::string::npos,
              "a verdict is serialized as {score, live}");

        r.faces[0].liveness = facer::LivenessVerdict{-0.31f, false};
        j = facer::identify_to_json(r, opt);
        check(j.find("\"liveness\":{\"score\":-0.3100,\"live\":false}") != std::string::npos,
              "a negative score survives serialization");
    }

    if (g_failures) {
        std::printf("spoofing: %d assertion(s) failed\n", g_failures);
        return 1;
    }
    std::printf("spoofing: all passed\n");
    return 0;
}