#ifndef UTILS_HPP
#define UTILS_HPP

#include <string>
#include <vector>
#include <algorithm>
#include "core/face_def.hpp"
#include "opencv2/opencv.hpp"

// 整个内核在一个命名空间里：`facer::` 以上是库的边界，
// 也是 `api` 往上早就在用的那个名字（见 RFPLAN §6.1）。
namespace facer {

void nms(std::vector<Face>& dets,
         const float thresh = 0.3);

// 保持长宽比缩放到 size 内并居中补边（默认黑边）。输出尺寸恒等于 size，
// 所以 draw()/putText() 用 rfactor 映射检测坐标（160x120 空间）依然成立：
// 补边后的图正好是 input_shape * rfactor。返回新 Mat，不与输入共享数据。
cv::Mat letterbox(const cv::Mat& img, const cv::Size& size,
                  const cv::Scalar& border = cv::Scalar(0, 0, 0));
// measured 可选，按 faces 顺序标记该框本帧是否有检测支撑（0 = 纯预测/外推）。
// 预测框用另一种颜色、更细的线画：一眼能分清哪些是检测出来的、哪些是补出来的。
//
// text 可选，按 faces 顺序给出框上那一行字；null = 打 faces[i].score（检测置信度，
// 旧行为）。文字内容故意交给调用方：core 不认识"身份分数"这个概念，它只负责把检测
// 坐标按 rfactor 映射上屏。传 text 还能把"名字 + 分数"合成一行（比两次 putText 便宜）。
//
// liveness 可选，按 faces 顺序：0 = 无判定（颜色跟 measured 走，旧行为），
// 2 = 判为 spoof -> 红框。外推帧沿用缓存判定时也传 2（框色跟实测判定走，
// 不新增视觉语言）。core 仍然不认识"活体"这个概念 —— 它只多一种框色。
void draw(cv::Mat& img,
          const std::vector<Face>& faces,
	  const int rfactor = 5,
          const std::vector<char>* measured = nullptr,
          const std::vector<std::string>* text = nullptr,
          const std::vector<char>* liveness = nullptr);


}  // namespace facer

#endif
