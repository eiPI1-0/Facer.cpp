#ifndef FACERECOGNITION_ENGINE_HPP
#define FACERECOGNITION_ENGINE_HPP

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/detector_head.hpp"
#include "core/face_def.hpp"
#include "core/net_preprocess.hpp"
#include "core/utils.hpp"

#include "opencv2/opencv.hpp"

// 整个内核在一个命名空间里：`facer::` 以上是库的边界，
// 也是 `api` 往上早就在用的那个名字（见 RFPLAN §6.1）。
namespace facer {

// ---------------------------------------------------------------------------
// 库层推理内核（engine）。无 GUI、无 config.hpp 依赖、无跨请求可变状态。
// 不同线程/进程应各自持有一份 Detector + FeatureExtractor 实例。
// ---------------------------------------------------------------------------

// DNN 推理后端配置，统一管理 Detector / FeatureExtractor 的硬件加速选项。
struct DNNConfig {
    cv::dnn::Backend backend = cv::dnn::DNN_BACKEND_OPENCV;
    cv::dnn::Target target = cv::dnn::DNN_TARGET_CPU;

    static DNNConfig cpu() { return {cv::dnn::DNN_BACKEND_OPENCV, cv::dnn::DNN_TARGET_CPU}; }
    static DNNConfig cuda() { return {cv::dnn::DNN_BACKEND_CUDA, cv::dnn::DNN_TARGET_CUDA}; }
    // OpenVINO 的默认 target 是 CPU（见 api.cpp 词表里的注释：5.1.0 的头文件列 CPU/OPENCL/
    // OPENCL_FP16，4.13 的同一行再加 MYRIAD/HDDL/NPU）。设备差异放在 token 里，不在这个预设里。
    static DNNConfig openvino() { return {cv::dnn::DNN_BACKEND_INFERENCE_ENGINE, cv::dnn::DNN_TARGET_CPU}; }
    // 同一 backend 的 Intel NPU（OpenVINO 2024+ 插件）。DNN_TARGET_NPU 自 OpenCV 4.6 起就存在，
    // 所以 CI 的发行版 4.x 也能编译；能不能用由 getAvailableTargets 在启动时回答。
    static DNNConfig npu() { return {cv::dnn::DNN_BACKEND_INFERENCE_ENGINE, cv::dnn::DNN_TARGET_NPU}; }
    // OpenCL 不是独立 backend：它是 OPENCV backend 的一个 target，走 OpenCV 自己的 OpenCL 实现
    //（4.x 经典引擎里每个 layer 的 OCL 变体）。CUDA 的 fp16 target（CUDA_FP16）存在但本仓库不
    // 暴露：本机无 CUDA 可测。要加就是 api.cpp 里一行词表 + tests/backend_tokens.cpp 里一条断言。
    static DNNConfig opencl() { return {cv::dnn::DNN_BACKEND_OPENCV, cv::dnn::DNN_TARGET_OPENCL}; }
    static DNNConfig opencl_fp16() { return {cv::dnn::DNN_BACKEND_OPENCV, cv::dnn::DNN_TARGET_OPENCL_FP16}; }
    // 反过来，VKCOM 是独立 backend，只认 VULKAN 这一个 target。
    // 这些都是**构建期**能力：getAvailableTargets(VKCOM) 在没带 --with-vulkan 的 OpenCV 上是空的，
    // 所以能不能用由 api.cpp 的 dnn_config_from_name() 在启动时查，而不是在这里假设。
    static DNNConfig vulkan() { return {cv::dnn::DNN_BACKEND_VKCOM, cv::dnn::DNN_TARGET_VULKAN}; }
};

// 人脸检测器。detect() 按值返回结果，不维护跨调用的可变缓存，
// 因而同一实例的连续调用在逻辑上是无状态的（OpenCV Net 内部的临时
// 状态通过 mutable 隔离，供单线程/单实例独占使用）。
class Detector {
public:
    // output_names: 融合头三个输出张量的名字（本仓库的 YuNet 导出是 loc/conf/iou），
    // 只对融合头生效。按层拆开的头（cls_{s}/obj_{s}/bbox_{s}/kps_{s}）由模型自己的层名
    // 推断并自动解码，不需要也不能用这三个名字描述。两种头都认不出来时构造即抛异常。
    // preprocess 默认 identity()，与改造前硬编码的 blobFromImage(img, 1.0, size, Scalar())
    // 逐位等价（不换通道、不动像素），所以今天没人传它也不改变任何分数。它存在的理由：
    // 输入契约是**一个类型**，不是一个网络一套写法 —— 哪天出现需要 mean/std 的检测器
    // 导出，这里是三行，而不是又一次“embedder 有旋钮、detector 没旋钮”。
    // 没实测需求就不加 detector.mean_* 旋钮：类型先把路铺好，旋钮等模型真的需要时再加。
    Detector(const std::string& model_path, cv::Size input_shape,
             float conf_thresh = 0.6f, float nms_thresh = 0.3f, int keep_top_k = 750,
             const DNNConfig& config = DNNConfig::cpu(),
             std::vector<cv::String> output_names = {"loc", "conf", "iou"},
             const NetPreprocess& preprocess = NetPreprocess::identity());

    // 检测：返回检测框（含 5 点关键点、置分），坐标系相对于 input_shape（默认 160x120）。
    // 按值返回，不暴露内部引用，多个调用方各自持有结果。
    std::vector<Face> detect(const cv::Mat& img) const;

    cv::Size shape() const { return input_shape; }

private:
    mutable cv::dnn::Net model;          // mutable：setInput/forward 在逻辑上不改“模型”
    cv::Size input_shape;
    float conf_thresh, nms_thresh;
    int keep_top_k;
    std::unique_ptr<DetectorHead> head;  // 解码方案，构造时从模型的输出层名推断
    NetPreprocess preprocess_;           // identity() = 今天的做法，见构造参数上的注释
};

// 把一张（或多张）对齐好的人脸图变成网络输入 blob：4 维 [N,3,H,W]，按 NetPreprocess 契约映射。
// 拆出来是为了可测：它不需要模型权重，`tests/preprocess.cpp` 用它把约定钉死
// —— 包括“默认契约逐位等于改造前那条 (p/255-0.5)/0.5 的老式子”，因为 README 里
// 所有已发布的分数都建立在那条式子上。
cv::Mat face_blob(const std::vector<cv::Mat>& imgs, const cv::Size& input_shape,
                  const NetPreprocess& pre);

// 嵌入特征提取器。112x112 对齐人脸 -> 512-d（或模型定义的 dim）向量。
class FeatureExtractor {
public:
    // preprocess 是构造参数而**不是** setter：注册（建 gallery）就发生在别的类里，
    // 任何“构造后再设”的写法都有一个窗口期，一旦在窗口期里注册，gallery 与查询
    // 就用了两份不同的预处理 —— 特征不可比、分数看起来正常、全错。
    // （align_border 有同样的风险，它仍是 setter，因为它在对齐阶段而非网络输入阶段；
    //  但凡是影响特征的旋钮，改变后都必须让 gallery 索引失效，见 gallery.cpp 的 source_stamp。）
    FeatureExtractor(const std::string& model_path, cv::Size input_shape,
                     const DNNConfig& config = DNNConfig::cpu(),
                     const NetPreprocess& preprocess = NetPreprocess::arcface());

    // 提取单张对齐人脸的特征（不修改输入图）。
    cv::Mat extract(const cv::Mat& img) const;
    // 批量提取：一次 forward 处理多张对齐后的人脸（均应为 input_shape 尺寸）。
    std::vector<cv::Mat> extract_batch(const std::vector<cv::Mat>& imgs) const;

    void set_batch_mode(bool enabled) { batch_mode_ = enabled; }
    bool batch_mode() const { return batch_mode_; }
    cv::Size inputSize() const { return input_shape; }
    const NetPreprocess& preprocess() const { return preprocess_; }

    // 贴边人脸对齐时的边界填充（cv::BORDER_CONSTANT | _REFLECT | _REPLICATE）。
    void set_align_border(int border_mode) { align_border_ = border_mode; }
    int align_border() const { return align_border_; }

private:
    mutable cv::dnn::Net model;
    cv::Size input_shape;
    bool batch_mode_ = false;
    int align_border_ = cv::BORDER_CONSTANT;
    NetPreprocess preprocess_;   // 不变量：构造时定好，此后不可变
};

// 相似度度量。CosSimilarity::similarity 假设 stored（库侧）特征已 unit-norm，
// 返回值是 ‖ref‖·cos(query, ref)，并非 [0,1] 归一化 cosine；两端必须一起改。
class Similarity {
public:
    virtual double similarity(const cv::Mat& feature, const cv::Mat& ref_feature) = 0;
    virtual bool feature_fusion(std::vector<cv::Mat>& features, cv::Mat& feature) = 0;
    virtual ~Similarity() = default;
};

class NormSimilarity : public Similarity {
public:
    double similarity(const cv::Mat& feature, const cv::Mat& ref_feature) override;
    bool feature_fusion(std::vector<cv::Mat>& features, cv::Mat& feature) override;
};

class CosSimilarity : public Similarity {
public:
    double similarity(const cv::Mat& feature, const cv::Mat& ref_feature) override;
    bool feature_fusion(std::vector<cv::Mat>& features, cv::Mat& feature) override;
};

// ---------------------------------------------------------------------------
// 纯函数：对齐 + 提取。不修改传入的图像。
// ---------------------------------------------------------------------------

// 用 5 点相似变换（旋转+均匀缩放+平移）把 face_roi 对齐到 output_size（默认 112x112）。
// lm 中的关键点为 face_roi 内坐标。几何退化时返回空 Mat。
cv::Mat align_face(const cv::Mat& face_roi,
                   const Landmarks_5& lm,
                   const cv::Size& output_size = cv::Size(112, 112));

// 根据原图 + 检测框，对齐单人脸到固定尺寸，不提取特征。
// det 的 bbox/landmarks 坐标系与 detection_shape 一致（默认 160x120），
// 内部自动映射到原图坐标系后再做裁剪与对齐。
// border_mode：贴边人脸时窗口超出图像边界的填充方式（默认 BORDER_CONSTANT，黑边）。
cv::Mat align_detection(const cv::Mat& img, const Face& det,
                        const cv::Size& detection_shape,
                        const cv::Size& output_size = cv::Size(112, 112),
                        int border_mode = cv::BORDER_CONSTANT);

// 根据原图 + 检测框，提取单人脸对齐后的特征。对齐尺寸取自 extractor.inputSize()。
cv::Mat extract_face_feature(const cv::Mat& img, const Face& det,
                             FeatureExtractor& extractor,
                             const cv::Size& detection_shape);

// 对齐并提取全部人脸特征。features[i] 与 dets[i] 一一对应，
// 对齐失败的人脸对应空 Mat。
std::vector<cv::Mat> extract_face_features(const cv::Mat& img,
                                           const std::vector<Face>& dets,
                                           FeatureExtractor& extractor,
                                           const cv::Size& detection_shape);

// 检测 + 逐人脸对齐 + 特征提取。内部 clone 输入图，不修改调用方传入的 img。
// 与主程序的 letterbox 预处理保持一致，注册/推理尺度才可比。
bool features_from_img(const cv::Mat& img, Detector& detector,
                       FeatureExtractor& extractor, std::vector<cv::Mat>& features,
                       const cv::Size& display_shape, int rfactor);

std::vector<std::string> list_person_dirs(const std::string& path);


}  // namespace facer

#endif // FACERECOGNITION_ENGINE_HPP
