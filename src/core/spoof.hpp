#ifndef FACER_SPOOF_HPP
#define FACER_SPOOF_HPP

#include <map>
#include <string>

#include "core/face_def.hpp"
#include "core/net_preprocess.hpp"

#include "opencv2/opencv.hpp"

namespace facer {

// ---------------------------------------------------------------------------
// 活体检测（PAD，presentation attack detection）。设计见 PLAN.md §14。
// 与识别正交的一根轴：识别回答"是谁"，这里回答"是不是真人"。每张脸各一次
// 独立前向，谁也不吞并谁。模型是 MiniFASNet V2（单帧、1.7 MB、80x80 固定输入、
// 输出 1x3 logits：softmax 后 class 1 = Real，0/2 是两种假脸）。
// ---------------------------------------------------------------------------

// 一次判定。score 是**有符号**的：softmax 三类概率里 p_real - max(p_fake)。
// 它对 p_real 单调，score >= 0 恰好等价于 argmax == Real —— 默认阈值 0.0 就复刻
// 上游行为（uniface / onnx_inference.py 的 is_real = argmax==1），之后校准再挪。
// 对外只有这一个数、一个阈值：没有 uniface 那个"confidence 是预测类的概率、
// 不是 P(real)"的语义陷阱，也没有哨兵值（真分数可以为负）。
// ran=false 当模型没加载或裁剪几何退化 —— 调用方（demo/线协议）此时让字段缺席，
// 而不是编一个 0 出来。
struct SpoofVerdict {
    float score = 0.0f;
    bool ran = false;
};

// 分数 -> 判定的**唯一**一处（demo 与线协议共用，两个外壳不可能对 spoof.thresh
// 的含义各说一套）：score >= thresh 算真人。0.0 是默认门槛，恰好等价于 argmax==Real。
inline bool liveness_pass(float score, float thresh) { return score >= thresh; }

// 按轨迹 id 的判定缓存（demo 的 FrameOut 路径用它，tests/spoofing.cpp 钉语义）。
// 与身份标签缓存同构：实测帧 put **覆盖**（包括假判定——"走开的骗子"不能留着
// real），外推帧 get 沿用上一次实测判定，超过 max_lost 帧作废。
class LivenessCache {
public:
    struct Entry {
        float score = 0.0f;
        bool live = false;
        long frame_no = 0;
    };

    void put(int track_id, float score, bool live, long frame_no) {
        map_[track_id] = Entry{score, live, frame_no};
    }
    // 没判定（或判定已过 max_lost 帧）返回 false；外推帧靠它沿用上次实测判定。
    bool get(int track_id, long frame_no, long max_lost, float& score, bool& live) const {
        auto it = map_.find(track_id);
        if (it == map_.end() || frame_no - it->second.frame_no > max_lost) return false;
        score = it->second.score;
        live = it->second.live;
        return true;
    }
    void expire(long frame_no, long max_lost) {
        for (auto it = map_.begin(); it != map_.end();) {
            if (frame_no - it->second.frame_no > max_lost) it = map_.erase(it);
            else ++it;
        }
    }
    bool empty() const { return map_.empty(); }

private:
    std::map<int, Entry> map_;
};

// 裁剪几何，纯函数（不需要权重，tests/spoofing.cpp 钉它）：
// 窗口 = bbox 中心外扩 scale 倍、**clip 到图内**（贴边时窗口收缩，不 pad）——
// 和上游 onnx_inference.py 的 _crop_face 逐像素同算法。只用框，不用关键点：
// 关键点质量差不影响活体判定，几何也不依赖解码正确。
// 非法框（w/h <= 0 或非有限）返回空 Rect，classify 据此给 ran=false。
cv::Rect spoof_crop_window(const BndBox_xyxy& box, double scale, int img_w, int img_h);

// MiniFASNet 活体检测器。与 Detector/FeatureExtractor 同形：可变状态只是 mutable 的
// cv::dnn::Net（setInput/forward 需要每线程独占一份，所以它跟着 pipeline 走，
// 不跨线程共享）。输入契约走 NetPreprocess —— MiniFASNet 吃的是裸 BGR 0..255，
// 即 identity()；契约是构造参数而不是 setter（同一理由见 FeatureExtractor：
// 构造后再设会有一个"一半模型一半契约"的窗口期）。
//
// input_size 默认 80x80：模型图**固定**这个尺寸（实测 81x81 被 Gemm 的 K 维拒绝，
// K_a=2048 vs K_b=512 —— 非动态图），OpenCV 的 Net 没有公开的"查输入形状"API，
// 所以它是模型契约、写死在默认参数里，**不是 knob**（少一个能配错的地方）。
// scale 是 V2 的裁剪系数 2.7；换 V1SE 变体要 4.0，validate_config 里成对校验。
class SpoofDetector {
public:
    SpoofDetector(const std::string& model_path, double scale = 2.7,
                  const NetPreprocess& preprocess = NetPreprocess::identity());

    // box 与 img 同坐标系（调用方负责把 detector 空间的框映射回图像尺度，
    // 同 align_detection 的做法；hand-transform 的框见 AGENTS.md 的坑）。
    // 模型没加载 / 框退化 → {0, false}。forward 的异常不吞（调用方和
    // Detector/FeatureExtractor 一样在 shell 层接）。
    SpoofVerdict classify(const cv::Mat& img, const BndBox_xyxy& box) const;

    cv::Size inputSize() const { return input_size_; }
    bool loaded() const { return !model.empty(); }

private:
    mutable cv::dnn::Net model;  // mutable：setInput/forward 在逻辑上不改"模型"
    cv::Size input_size_ = cv::Size(80, 80);  // {width, height}，见类注释
    double scale_;
    NetPreprocess preprocess_;  // 不变量：构造时定好，此后不可变
};

}  // namespace facer

#endif  // FACER_SPOOF_HPP