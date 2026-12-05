#include "core/utils.hpp"
#include <cmath>

// 整个内核在一个命名空间里：`facer::` 以上是库的边界，
// 也是 `api` 往上早就在用的那个名字（见 RFPLAN §6.1）。
namespace facer {

void nms(std::vector<Face>& dets,
         const float thresh) {
    std::sort(dets.begin(), dets.end(), [](const Face& a, const Face& b) { return a.score > b.score; });

    std::vector<Face> kept;
    kept.reserve(dets.size());
    std::vector<bool> suppressed(dets.size(), false);

    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        kept.push_back(dets[i]);

        const float area_i = dets[i].bbox.area();
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (suppressed[j]) {
                continue;
            }

            float ix1 = std::max(dets[i].bbox.top_left.x, dets[j].bbox.top_left.x);
            float iy1 = std::max(dets[i].bbox.top_left.y, dets[j].bbox.top_left.y);
            float ix2 = std::min(dets[i].bbox.bottom_right.x, dets[j].bbox.bottom_right.x);
            float iy2 = std::min(dets[i].bbox.bottom_right.y, dets[j].bbox.bottom_right.y);

            float iw = ix2 - ix1 + 1;
            float ih = iy2 - iy1 + 1;
            if (iw <= 0 || ih <= 0) {
                continue;
            }
            float inter = iw * ih;

            const float area_j = dets[j].bbox.area();
            float iou = inter / (area_i + area_j - inter);
            if (iou > thresh) {
                suppressed[j] = true;
            }
        }
    }

    dets = std::move(kept);
}

void draw(cv::Mat& img,
          const std::vector<Face>& faces,
	  const int rfactor,
          const std::vector<char>* measured,
          const std::vector<std::string>* text,
          const std::vector<char>* liveness) {

    const int thickness = 2;
    const cv::Scalar bbox_color = {  0, 255,   0};   // 有检测支撑
    const cv::Scalar pred_color = {  0, 165, 255};   // 纯预测（外推）
    const cv::Scalar text_color = {255, 255, 255};
    const std::vector<cv::Scalar> landmarks_color = {
        {255,   0,   0}, // left eye
        {  0,   0, 255}, // right eye
        {  0, 255, 255}, // mouth left
        {255, 255,   0}, // nose
        {  0, 255,   0}  // mouth right
    };

    auto point2f2point = [](cv::Point2f p, int rfactor = 1, bool shift = false) {
        return shift ? cv::Point(int(p.x*rfactor), int(p.y*rfactor)+12) : cv::Point(int(p.x*rfactor), int(p.y*rfactor));
    };
    for (auto i = 0; i < faces.size(); ++i) {
        const bool predicted = measured && i < measured->size() && !(*measured)[i];
        const bool spoofed = liveness && i < liveness->size() && (*liveness)[i] == 2;
        // draw bbox
        cv::rectangle(img,
                      point2f2point(faces[i].bbox.top_left, rfactor),
                      point2f2point(faces[i].bbox.bottom_right, rfactor),
                      spoofed ? cv::Scalar(0, 0, 255) : (predicted ? pred_color : bbox_color),
                      spoofed ? thickness : (predicted ? thickness - 1 : thickness));
        // 框角那一行字：调用方给了 text 就用给的，没给就打检测置信度（旧行为）。
        // "这行字是什么意思"故意不在 core 里决定 —— 它不认识身份分数，只负责按 rfactor
        // 把检测坐标映射上屏（见 utils.hpp 的说明）。
        std::string label;
        if (text && i < text->size()) {
            label = (*text)[i];
        } else {
            label = std::to_string(faces[i].score);
            if (label.size() > 6) {
                label.erase(6);
            }
        }
        if (!label.empty()) {
            cv::Point org = point2f2point(faces[i].bbox.top_left, rfactor, true);
            // 贴在右边缘上的脸：长标签会被画布裁掉后半截 —— 不报错，只是看不见。
            // 超界就整行左移贴右边（框本身不动，只有文字挪），永远画不满也不画到框外去。
            int base = 0;
            const int tw = cv::getTextSize(label, cv::FONT_HERSHEY_DUPLEX, 0.5, 1, &base).width;
            if (org.x + tw > img.cols) org.x = std::max(0, img.cols - tw);
            cv::putText(img,
                        label,
                        org,
                        cv::FONT_HERSHEY_DUPLEX,
                        0.5, // Font scale
                        text_color);
        }
        // draw landmarks
        const int radius = 2;
        cv::circle(img, point2f2point(faces[i].landmarks.left_eye, rfactor),    radius, landmarks_color[0], thickness);
        cv::circle(img, point2f2point(faces[i].landmarks.right_eye, rfactor),   radius, landmarks_color[1], thickness);
        cv::circle(img, point2f2point(faces[i].landmarks.mouth_left, rfactor),  radius, landmarks_color[2], thickness);
        cv::circle(img, point2f2point(faces[i].landmarks.nose_tip, rfactor),    radius, landmarks_color[3], thickness);
        cv::circle(img, point2f2point(faces[i].landmarks.mouth_right, rfactor), radius, landmarks_color[4], thickness);
    }
}

cv::Mat letterbox(const cv::Mat& img, const cv::Size& size, const cv::Scalar& border) {
    if (img.empty() || size.width <= 0 || size.height <= 0) {
        return cv::Mat();
    }

    const double scale = std::min(static_cast<double>(size.width) / img.cols,
                                  static_cast<double>(size.height) / img.rows);
    const int w = std::max(1, static_cast<int>(std::lround(img.cols * scale)));
    const int h = std::max(1, static_cast<int>(std::lround(img.rows * scale)));

    cv::Mat scaled;
    // 缩小用 INTER_AREA（普通线性缩小会混叠，小人脸首当其冲），放大用 INTER_LINEAR
    cv::resize(img, scaled, cv::Size(w, h), 0.0, 0.0,
               scale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);

    const int left = (size.width - w) / 2;
    const int top = (size.height - h) / 2;
    cv::Mat out;
    cv::copyMakeBorder(scaled, out, top, size.height - h - top,
                       left, size.width - w - left,
                       cv::BORDER_CONSTANT, border);
    return out;
}

}  // namespace facer

