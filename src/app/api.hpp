#ifndef FACERECOGNITION_API_HPP
#define FACERECOGNITION_API_HPP

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <cstdint>

#include "app/config.hpp"
#include "core/engine.hpp"
#include "core/spoof.hpp"
#include "app/gallery.hpp"

namespace facer {

// 单次识别请求的可调项。全部是请求级参数：改阈值不需要重启进程。
struct IdentifyOptions {
    int top_k = 5;
    float min_score = 0.0f;          // 0 = 只用 recognize.thresh 决定 matched
    bool include_landmarks = false;
    bool include_crops = false;      // 112x112 对齐图，PNG base64
    bool include_embedding = false;  // 512 维 float 数组
    // 请求级检测输入（0 = 用配置里的默认值）。量化到几档以减少 PriorBox 重建。
    int detector_w = 0;
    int detector_h = 0;
};

struct FaceMatch {
    std::string person_id;
    float score = 0.f;
};

// 一张人脸的识别结果。坐标一律是**原图像素**（已从 detector 空间逆映射回来）。
// 一次活体判定（PLAN.md §14）：score 是 core 的有符号分数
// p_real - max(p_fake)，live 是它对 spoof.thresh 的判定。服务端**不压身份**：
// 线上同时携带“是谁”和“是不是真人”两个事实，压不压是客户端的决定。
struct LivenessVerdict {
    float score = 0.f;
    bool live = false;
};

struct FaceResult {
    int index = 0;
    std::array<float, 4> bbox{};           // x, y, w, h
    float det_score = 0.f;
    std::optional<Landmarks_5> landmarks;  // 原图像素坐标
    std::optional<FaceMatch> matched;      // nullopt = 低于阈值（未知）
    std::vector<FaceMatch> top_k;
    std::string crop_png_b64;
    std::vector<float> embedding;
    bool aligned = false;                  // 对齐成功（否则特征为空，无法匹配）
    // nullopt = spoof 模型没加载（字段在线上缺席），不是 0 —— 别编一个分数出来。
    std::optional<LivenessVerdict> liveness;
};

struct IdentifyResult {
    std::string source;          // 图片来源（路径/URL/调用方标识）
    int image_w = 0, image_h = 0;
    int det_w = 0, det_h = 0;
    double ms_decode = 0, ms_detect = 0, ms_embed = 0;
    size_t gallery_size = 0;
    std::string detector_model, embedder_model;
    std::vector<FaceResult> faces;
};

// cfg 的预处理旋钮 -> 引擎的 NetPreprocess。这是配置坐标（mean / std，model card 的写法）
// 到引擎坐标（mean / inv_std，热路径一次乘法）的**唯一**转换点：写两处就有两套含义，
// 而它们之间的差异正是“看起来一样、特征不可比”那一类。
//
// 放在这里而不是 config.hpp：那个头被所有 TU include，而 NetPreprocess 需要 opencv.hpp
// （core/engine.hpp）。让它只被真正提特征的调用方拉进来。
NetPreprocess embedder_preprocess(const PipelineConfig& cfg);

// ---------------------------------------------------------------------------
// dnn.backend：一个 token -> 引擎坐标（Backend/Target 一对）。
//
// 这张词表与这个转换点是**唯一**的：knobs() 的注释、validate_config 的枚举检查、demo 的位置
// 参数、以及每个建 Net 的地方都读它。以前它们分三处（config.cpp 的 if 链、api.cpp 的三元、
// demo.cpp 的三元），所以“加一个后端”要改三遍且没有人能保证三遍一致。
//
// 能不能用是**构建期**事实，不是猜测：cv::dnn::getAvailableTargets(backend) 里没有 target 就
// 是不行，在启动时上报（Vulkan 未编译、CUDA/OpenVINO 插件缺失都在这里被拦下）。这不是可选的
// 严谨：实测 OpenCV 5.1 对一个缺失的 backend 只打一行 CV_LOG_WARNING 然后继续在 CPU 上跑，
// 不抛异常——也就是说“设了没生效”本来就无声，必须由我们发出声。
const std::vector<std::string>& dnn_backend_names();
// "cpu, cuda, openvino, opencl, opencl_fp16, vulkan" —— 错误消息与 --dump-config 的注释都用它，
// 所以加一个后端不会在文案里漏掉自己。
std::string dnn_backend_name_list();
// 同上，但只列这个构建**真能用**的那几个：拒绝消息里那句"换一个"用它而不是全表，
// 否则会把刚被拒的那两个再推荐一遍（真的错过）。
std::string dnn_supported_name_list();
bool dnn_backend_known(const std::string& name);
bool dnn_backend_supported(const std::string& name);

// 抛的是 cv::Exception（StsBadArg = token 不认识；StsNotImplemented = 本构建没有它，消息里带
// getAvailableTargets 的真实内容与重建 OpenCV 需要什么）。选它不是随手：identify 把 pipeline
// 建立失败报成 stdout 上的 JSON + 退出码 3，serve/mcp/demo 报成 "Fatal:" + 退出码 -1，
// 三处 catch 的都是 cv::Exception。用 std::exception 就等于要求 7 个外壳各自加一个 catch，
// 漏掉一个的现场是 terminate()/SIGABRT —— 实测过。
DNNConfig dnn_config_from_name(const std::string& name);

// 非 CPU 的 target 会被引擎真的采纳吗？OpenCV 5 的图引擎目前把 backend/target 全忽略
// （`setPreferableBackend` / `setPreferableTarget: Targets are not supported by the new graph
// engine for now`）。实测 5.1.0（依次 CPU / OPENCL / OPENCL_FP16 / VKCOM+VULKAN）：特征
// **逐位相同**（cos = 1.0000000，同一个框、同一个 conf），代价在噪声里：默认线程下检测
// 0.75 / 0.75 / 0.74 / 0.76 ms、提特征 6.07 / 6.02 / 5.94 / 5.99 ms（2026-12-03 重编 OpenCV
// 后重测）。同一 OpenCV 重编会让毫秒数动几个百分点，逐位相同不动 —— 那条余数就是"这个 target
// 到底用没用"的判据。即 5.x 上这些 token 是**诚实的空操作**；只有 4.x 的经典引擎会把它们用在
// GPU 上（5.1 的 libopencv_dnn 里没有 VKCOM 的 layer 代码，4.13 里有 `Layer::initVkCom`）。
// 5.x 引擎一旦支持 target，这个函数改成真有探测（同一结论的数字与重测配方在
// docs/interfaces.md 的 demo 一节，改的时候三处一起改）。
bool dnn_target_honoured();

// 应用级流水线：detector + extractor + gallery。
//
// **一个实例只能被一个线程使用**：cv::dnn::Net 的 setInput/forward 不是线程安全的，
// 检测与提特征都写 net 的内部状态。并发靠"每线程一个 Pipeline"，
// 见 server.cpp 的 PipelinePool。
class Pipeline {
public:
    explicit Pipeline(const PipelineConfig& cfg);

    // 识别一张已解码的图。返回的 bbox/landmarks 在原图像素坐标系。
    //
    // 请求级检测输入（opt.detector_w/h）只改变**送进检测器的像素数**，不改变
    // letterbox 画布：画布始终是 cfg.display_shape()。这条边界很关键 —— 对齐裁剪取自
    // 画布，所以 gallery 与任何请求的对齐来源分辨率一致，换检测尺寸不会造成特征域偏移；
    // 而检测器从同一张更大的画布上重采样，等于用更多像素换召回（远景/合照）。
    // 传 0 表示用配置默认值。不同尺寸的 Detector 按需创建并缓存（见 detectors_）。
    //
    // 非 const：会为新的检测尺寸惰性建 Detector。一个实例仍只允许单线程使用。
    IdentifyResult identify(const cv::Mat& img, const IdentifyOptions& opt,
                            const std::string& source = std::string());

    // 单张图的对齐人脸特征（用于 /v1/embed）。失败返回空 Mat。
    cv::Mat embed_image(const cv::Mat& img, int face_index);

    size_t gallery_size() const { return gallery_.size(); }
    const PipelineConfig& config() const { return cfg_; }
    const Gallery& gallery() const { return gallery_; }

    // 活体检测器（spoof.enabled=0 时 nullopt）。demo 的按轨迹判定缓存用它；
    // 线协议的 face.liveness 在 identify() 里已经填好，不走这里。
    const SpoofDetector* spoof() const { return spoof_.get(); }

    // 单人匹配（demo 的按轨迹缓存标签用）。threshold 之下返回 false，但 score/name
    // 仍写最高分那位 —— 调用方要能解释"最像谁，但不够像"。
    bool best_match(const cv::Mat& feature, float threshold, float& score,
                    std::string& name) const {
        return gallery_.best_match(feature, threshold, score, name);
    }

    // 缓存键的一部分：模型 + gallery 内容摘要。换模型/重注册后旧缓存必须失效。
    std::string fingerprint() const;

private:
    // 按检测尺寸取（必要时创建）Detector。超过 kMaxDetectorBuckets 个尺寸时淘汰最久未用的。
    Detector& detector_for(cv::Size det_shape);

    static constexpr size_t kMaxDetectorBuckets = 8;

    PipelineConfig cfg_;
    cv::Size det_shape_;          // 配置里的默认检测尺寸
    cv::Size display_shape_;      // letterbox 画布（固定，与请求无关）
    int border_mode_ = cv::BORDER_CONSTANT;
    std::unique_ptr<FeatureExtractor> extractor_;
    std::unique_ptr<SpoofDetector> spoof_;  // nullopt 当 spoof.enabled=0
    Gallery gallery_;
    std::vector<cv::String> output_names_;
    DNNConfig dnn_config_;

    struct DetectorEntry {
        std::unique_ptr<Detector> detector;
        uint64_t last_used = 0;
    };
    std::map<std::pair<int, int>, DetectorEntry> detectors_;
    uint64_t clock_ = 0;
};

// ---------------------------------------------------------------------------
// 启动自检：阈值 + 库规模（见 Gallery::self_estimate）
// ---------------------------------------------------------------------------

// 把"当前阈值在当前库规模下意味着什么"算成一个数，几个外壳共用同一条判定与同一
// 句话（两份描述一定有一份会过时）。背景：knob 注释曾写 "cross-identity near 0"——
// 在 610 人库里 probe 对单张注册照的均值确实是 0.0051，但对 609 个对手取最大值后均值
// 变成 0.3125。1:1 与 1:N 不是同一个分布，所以那句话用在 identify 上是错的。
struct ThresholdCheck {
    Gallery::SelfEstimate est;
    float threshold = 0.0f;
    bool too_permissive = false;   // far_1n >= recognize.self_far_warn
    bool estimable = false;        // 库里至少两人，否则没有"不同人配对"
    // 这个库能证的**最小** 1:N 误接受率（把一个配对算进去时的值）。far_1n 低于它
    // 就只是"没观察到"，不是"已证明"。
    double far_1n_resolution = 0.0;
    // far_1n 是不是一个**测量值**：库里观察到过至少一个 >= 阈值的跨人配对才算。
    // above == 0 时 far_1n == 0 不代表"安全"，只代表 pairs 个配对里没观察到，能证的
    // 下限是 far_1n_resolution。打印方必须能把这两种 0 分开——0.000000 会被读成
    // "已证明安全"，那和把 0.2 当真是同一个错误，只是方向相反。
    bool certifiable = false;
    std::string human;             // 一行话（banner / stderr）
    std::string fields;            // log.event 的 fields（对象成员列表）
};

ThresholdCheck check_recognize_threshold(const Gallery& gallery, const PipelineConfig& cfg);

// "阈值 + 库规模"这组字段的唯一一种编码：/readyz、serve 的 startup 审计行、mcp 的
// startup 审计行共用它（三处手写列表的结局一定是其中一处过时，而 /readyz 是唯一
// 能在事后回答"当时那个库上这个阈值意味着什么"的地方）。
// far_1n 不可证时打 **null**，并附上分辨率与原始计数（above/pairs），让消费者自己
// 算上界；thresh_key 让 /readyz 的嵌套块与审计行的顶层键各自自然。
std::string recognize_audit_fields(const ThresholdCheck& c, const char* thresh_key = "recognize_thresh");

// ---------------------------------------------------------------------------
// JSON 序列化（stdout / HTTP 响应共用一份，避免两个外壳输出不一致）
// ---------------------------------------------------------------------------

// 完整的识别结果对象。status_ok=false 时输出 {"status":"error","error":...}。
std::string identify_to_json(const IdentifyResult& result, const IdentifyOptions& opt);
std::string error_to_json(const std::string& message, const std::string& code = "error");

// GET /v1/people 的响应（不含 embedding / 照片）。
std::string people_to_json(const Pipeline& pipeline);

// 请求级检测尺寸的合法性：必须能被 8 整除、在 [32,1024] 内。
// 两种检测头（融合头 strides 8/16/32/64、逐层头 input/stride）都要求这个；
// 越界或不合法的尺寸会让 PriorBox 的先验网格与模型对不上，那是一个 500 而不是用户错误。
bool valid_detector_size(int w, int h, std::string* err = nullptr);

// 通用小工具（CLI 与 HTTP 都要用）
std::string json_escape(const std::string& s);
std::string format_float(double v, int precision = 4);

}  // namespace facer

#endif  // FACERECOGNITION_API_HPP