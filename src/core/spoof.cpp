#include "core/spoof.hpp"

#include <cmath>

#include "opencv2/dnn.hpp"

namespace facer {

cv::Rect spoof_crop_window(const BndBox_xyxy& box, double scale, int img_w, int img_h) {
    const double bw = static_cast<double>(box.bottom_right.x - box.top_left.x);
    const double bh = static_cast<double>(box.bottom_right.y - box.top_left.y);
    if (!(bw > 0.0) || !(bh > 0.0) || !std::isfinite(bw) || !std::isfinite(bh) ||
        !std::isfinite(scale) || scale <= 0.0 || img_w <= 0 || img_h <= 0) {
        return cv::Rect();  // 空 Rect：classify 据此给 ran=false
    }
    // 与上游 onnx_inference.py::_crop_face 逐像素同算法：外扩系数再被
    // "框放得进图" 收紧一次（min 的第三项是 spoof.scale，前两项是贴边收缩），
    // 窗口贴边时 clip 到 [0, src-1]，**不 pad**。
    const double s = std::min(std::min((img_h - 1) / bh, (img_w - 1) / bw), scale);
    const double new_w = bw * s;
    const double new_h = bh * s;
    const double cx = box.top_left.x + bw / 2.0;
    const double cy = box.top_left.y + bh / 2.0;
    const int x1 = std::max(0, static_cast<int>(cx - new_w / 2.0));
    const int y1 = std::max(0, static_cast<int>(cy - new_h / 2.0));
    const int x2 = std::min(img_w - 1, static_cast<int>(cx + new_w / 2.0));
    const int y2 = std::min(img_h - 1, static_cast<int>(cy + new_h / 2.0));
    return cv::Rect(x1, y1, x2 - x1 + 1, y2 - y1 + 1);
}

SpoofDetector::SpoofDetector(const std::string& model_path, double scale,
                             const NetPreprocess& preprocess)
    : scale_(scale), preprocess_(preprocess) {
    model = cv::dnn::readNetFromONNX(model_path);
    // 空模型不抛：classify 对它给 {0, false}，调用方让 liveness 字段缺席
    // （和 check_model_files 在 app 层的"缺文件硬停"是两道闸，不是一道）。
}

SpoofVerdict SpoofDetector::classify(const cv::Mat& img, const BndBox_xyxy& box) const {
    if (model.empty()) return SpoofVerdict{};
    cv::Rect win = spoof_crop_window(box, scale_, img.cols, img.rows);
    if (win.area() <= 0) return SpoofVerdict{};

    // 裸 BGR 0..255 就是 MiniFASNet 的输入契约（上游直接 astype(float32) 进模型），
    // 即 identity()；非 identity 时走与 Detector::detect 同一条 apply_preprocess，
    // 两个网络的输入契约不可能说两套话。blobFromImage 的 dsize 兼做 resize
    // （裁剪窗口非方时会有轻微拉伸 —— 与上游 cv2.resize 到方输入的行为一致）。
    cv::Mat blob = cv::dnn::blobFromImage(img(win), 1.0, input_size_, cv::Scalar(),
                                          preprocess_.swap_rb);
    if (!preprocess_.is_identity()) {
        apply_preprocess(blob, preprocess_);
    }
    model.setInput(blob);
    std::vector<cv::Mat> outs;
    model.forward(outs);
    if (outs.empty() || outs[0].total() != 3) {
        CV_Error(cv::Error::StsBadArg,
                 "MiniFASNet expects 3 logits (class 1 = Real), got " +
                 std::to_string(outs.empty() ? 0 : static_cast<int>(outs[0].total())));
    }
    const float* l = outs[0].ptr<float>();
    // softmax 三支（减最大值防溢出）；score = p_real - max(p_fake)，见 SpoofVerdict。
    const float m = std::max({l[0], l[1], l[2]});
    const float e0 = std::exp(l[0] - m), e1 = std::exp(l[1] - m), e2 = std::exp(l[2] - m);
    const float sum = e0 + e1 + e2;
    const float p_real = e1 / sum;
    const float p_fake = std::max(e0, e2) / sum;
    return SpoofVerdict{p_real - p_fake, true};
}

}  // namespace facer