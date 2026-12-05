#include "app/api.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>


#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app/evaluation.hpp"   // one_n_far_from_pair_rate：阈值自检的算术在这里，只写一次

namespace facer {

namespace {

// 与 utils::letterbox 完全一致的缩放/补边参数，用于把检测坐标
// 从 detector 空间逆映射回原图像素坐标。
struct LetterboxMeta {
    double scale = 1.0;
    int pad_left = 0;
    int pad_top = 0;
    int canvas_w = 0;
    int canvas_h = 0;
};

LetterboxMeta letterbox_meta(const cv::Mat& img, const cv::Size& canvas) {
    LetterboxMeta m;
    m.canvas_w = canvas.width;
    m.canvas_h = canvas.height;
    if (img.empty() || canvas.width <= 0 || canvas.height <= 0) {
        return m;
    }
    m.scale = std::min(static_cast<double>(canvas.width) / img.cols,
                       static_cast<double>(canvas.height) / img.rows);
    const int new_w = std::max(1, static_cast<int>(std::lround(img.cols * m.scale)));
    const int new_h = std::max(1, static_cast<int>(std::lround(img.rows * m.scale)));
    m.pad_left = (canvas.width - new_w) / 2;
    m.pad_top = (canvas.height - new_h) / 2;
    return m;
}

// detector 空间 -> 画布空间 -> 原图像素
cv::Point2f det_to_original(const cv::Point2f& p_det, const LetterboxMeta& meta,
                            const cv::Size& det_shape) {
    const double x_canvas = p_det.x * (static_cast<double>(meta.canvas_w) / det_shape.width);
    const double y_canvas = p_det.y * (static_cast<double>(meta.canvas_h) / det_shape.height);
    const double x_orig = (x_canvas - meta.pad_left) / meta.scale;
    const double y_orig = (y_canvas - meta.pad_top) / meta.scale;
    return cv::Point2f(static_cast<float>(x_orig), static_cast<float>(y_orig));
}

Landmarks_5 landmarks_to_original(const Landmarks_5& lm, const LetterboxMeta& meta,
                                  const cv::Size& det_shape) {
    Landmarks_5 out;
    out.right_eye   = det_to_original(lm.right_eye, meta, det_shape);
    out.left_eye    = det_to_original(lm.left_eye, meta, det_shape);
    out.mouth_left  = det_to_original(lm.mouth_left, meta, det_shape);
    out.nose_tip    = det_to_original(lm.nose_tip, meta, det_shape);
    out.mouth_right = det_to_original(lm.mouth_right, meta, det_shape);
    return out;
}

std::string base64_encode(const std::vector<uchar>& buf) {
    static const char* table =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64;
    b64.reserve(buf.size() * 4 / 3 + 4);
    size_t k = 0;
    for (; k + 2 < buf.size(); k += 3) {
        b64 += table[(buf[k] >> 2) & 0x3F];
        b64 += table[((buf[k] << 4) | (buf[k + 1] >> 4)) & 0x3F];
        b64 += table[((buf[k + 1] << 2) | (buf[k + 2] >> 6)) & 0x3F];
        b64 += table[buf[k + 2] & 0x3F];
    }
    const size_t rem = buf.size() - k;
    if (rem == 1) {
        b64 += table[(buf[k] >> 2) & 0x3F];
        b64 += table[(buf[k] << 4) & 0x3F];
        b64 += "==";
    } else if (rem == 2) {
        b64 += table[(buf[k] >> 2) & 0x3F];
        b64 += table[((buf[k] << 4) | (buf[k + 1] >> 4)) & 0x3F];
        b64 += table[(buf[k + 1] << 2) & 0x3F];
        b64 += "=";
    }
    return b64;
}

}  // namespace

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

NetPreprocess embedder_preprocess(const PipelineConfig& cfg) {
    NetPreprocess pre;
    // 通道序：mean_*/std_* 按**模型看到的**序写（默认 swap_rb=1 即 RGB），所以 [0] 总是
    // 模型的第一个输入通道。std 必须 > 0（validate_config 拦在前），所以这里不防除零。
    pre.mean[0]    = cfg.embedder_mean_r;
    pre.mean[1]    = cfg.embedder_mean_g;
    pre.mean[2]    = cfg.embedder_mean_b;
    pre.inv_std[0] = 1.0 / static_cast<double>(cfg.embedder_std_r);
    pre.inv_std[1] = 1.0 / static_cast<double>(cfg.embedder_std_g);
    pre.inv_std[2] = 1.0 / static_cast<double>(cfg.embedder_std_b);
    pre.swap_rb    = cfg.embedder_swap_rb != 0;
    return pre;
}

// ---------------------------------------------------------------------------
// dnn.backend：唯一词表 + 唯一转换点（api.hpp 里有完整理由）。
// ---------------------------------------------------------------------------
namespace {

struct BackendToken {
    const char* name;
    cv::dnn::Backend backend;
    cv::dnn::Target target;
    // 这个 token 在构建期需要什么。写进错误消息，因为“这个 OpenCV 没有它”和“名字拼错”是
    // 两件完全不同的事，用户要做的事也不同（重编 OpenCV vs 改一个字母）。
    const char* needs;
};

const BackendToken kBackendTokens[] = {
    {"cpu",         cv::dnn::DNN_BACKEND_OPENCV,           cv::dnn::DNN_TARGET_CPU,         nullptr},
    {"cuda",        cv::dnn::DNN_BACKEND_CUDA,             cv::dnn::DNN_TARGET_CUDA,        "an OpenCV built with CUDA support (-DWITH_CUDA=ON)"},
    // OpenVINO 的默认 target 是 CPU：5.1.0 头文件里那一行写 "supported targets: CPU, OPENCL,
    // OPENCL_FP16"，4.13 的同一行再加上 MYRIAD / HDDL / NPU。所以一个名叫 openvino 的 token 去问
    // MYRIAD（NCS2 那根 USB 棒，OpenVINO 2023 起已放弃）是永远用不上的形状：没插棒就报错，插了棒
    // 也不是多数人要的东西。设备各给一个 token，backend 共用。
    {"openvino",    cv::dnn::DNN_BACKEND_INFERENCE_ENGINE, cv::dnn::DNN_TARGET_CPU,         "an OpenCV built with OpenVINO support (-DWITH_OPENVINO=ON)"},
    // 同一 backend 的 NPU target（OpenVINO 2024+ 的 Intel NPU 插件）：与 openvino 只差设备，
    // 所以在词表里是一行，而不是一个新概念。
    {"npu",         cv::dnn::DNN_BACKEND_INFERENCE_ENGINE, cv::dnn::DNN_TARGET_NPU,         "an OpenCV built with OpenVINO support (-DWITH_OPENVINO=ON) plus an NPU device and its plugin (OpenVINO 2024+)"},
    // OpenCL 不是独立 backend，是 OPENCV backend 的一个 target：走 OpenCV 自己的 OpenCL 实现
    // （4.x 经典引擎里每个 layer 的 OCL 变体）。
    {"opencl",      cv::dnn::DNN_BACKEND_OPENCV,           cv::dnn::DNN_TARGET_OPENCL,      "OpenCV 4.x (its classic engine); OpenCV 5's graph engine ignores targets"},
    {"opencl_fp16", cv::dnn::DNN_BACKEND_OPENCV,           cv::dnn::DNN_TARGET_OPENCL_FP16, "OpenCV 4.x with an fp16-capable OpenCL device; OpenCV 5's graph engine ignores targets"},
    // VKCOM 反过来是独立 backend，只认 VULKAN 一个 target。
    {"vulkan",      cv::dnn::DNN_BACKEND_VKCOM,            cv::dnn::DNN_TARGET_VULKAN,      "an OpenCV built with Vulkan support (-DWITH_VULKAN=ON)"},
};

const BackendToken* find_backend_token(const std::string& name) {
    for (const auto& token : kBackendTokens) {
        if (name == token.name) return &token;
    }
    return nullptr;
}

std::string backend_token_list() {
    std::string out;
    for (const auto& token : kBackendTokens) {
        if (!out.empty()) out += ", ";
        out += token.name;
    }
    return out;
}

const char* target_name(cv::dnn::Target t) {
    switch (t) {
        case cv::dnn::DNN_TARGET_CPU:         return "CPU";
        case cv::dnn::DNN_TARGET_OPENCL:      return "OPENCL";
        case cv::dnn::DNN_TARGET_OPENCL_FP16: return "OPENCL_FP16";
        case cv::dnn::DNN_TARGET_MYRIAD:      return "MYRIAD";
        case cv::dnn::DNN_TARGET_VULKAN:      return "VULKAN";
        case cv::dnn::DNN_TARGET_FPGA:        return "FPGA";
        case cv::dnn::DNN_TARGET_CUDA:        return "CUDA";
        case cv::dnn::DNN_TARGET_CUDA_FP16:   return "CUDA_FP16";
        case cv::dnn::DNN_TARGET_HDDL:        return "HDDL";
        case cv::dnn::DNN_TARGET_NPU:         return "NPU";
        default:                              return "(unknown)";
    }
}

// 这个构建对某个 backend 真实提供的 target 列表（人类可读）。
std::string available_targets(cv::dnn::Backend backend) {
    std::string out;
    try {
        for (auto t : cv::dnn::getAvailableTargets(backend)) {
            if (!out.empty()) out += ", ";
            out += target_name(t);
        }
    } catch (const cv::Exception&) {
        return "";   // backend 不在这个构建里：getAvailableTargets 直接抛
    }
    return out;
}

}  // namespace

const std::vector<std::string>& dnn_backend_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const auto& token : kBackendTokens) v.emplace_back(token.name);
        return v;
    }();
    return names;
}

std::string dnn_backend_name_list() { return backend_token_list(); }

bool dnn_backend_known(const std::string& name) {
    return find_backend_token(name) != nullptr;
}

bool dnn_backend_supported(const std::string& name) {
    const BackendToken* token = find_backend_token(name);
    if (!token) return false;
    try {
        const auto targets = cv::dnn::getAvailableTargets(token->backend);
        return std::find(targets.begin(), targets.end(), token->target) != targets.end();
    } catch (const cv::Exception&) {
        return false;
    }
}

// 只列这个构建**真能用**的 token。拒绝消息里那句"换一个"必须只推荐能用的：把刚被拒的那两个
// 再列一遍是自相矛盾，而直接拄全表就是这种自相矛盾的产生方式。
std::string dnn_supported_name_list() {
    std::string out;
    for (const auto& token : kBackendTokens) {
        if (!dnn_backend_supported(token.name)) continue;
        if (!out.empty()) out += ", ";
        out += token.name;
    }
    // (OPENCV, CPU) 不会缺席；真缺席时也说一个不空的话，而不是推荐一个空列表。
    return out.empty() ? std::string("cpu") : out;
}

bool dnn_target_honoured() {
    // 实测结论，不是猜测：OpenCV 5.1.0 的图引擎在 setPreferableBackend/Target 上只打一行
    // CV_LOG_WARNING（"Back-ends/Targets are not supported by the new graph engine for now"），
    // 然后完全在 CPU 上跑。这个构建上 OPENCL / OPENCL_FP16 的特征与 CPU 的余弦 = 1.0000000，
    // 每脸代价与 CPU 同一个数（数字与重测配方在 docs/interfaces.md 的 demo 一节）。
    // 所以 5.x 上这些 token 是**诚实的空操作**，只有 4.x 的经典引擎会把它们用在 GPU 上。
    // 另一条别照抄记忆的理由：5.1.0 的 Target 枚举里没有 OPENCL_BASE，
    // getAvailableTargets(OPENCV) 的真实回答是 [ CPU, OPENCL, OPENCL_FP16 ] —— 问库，别背表。
    return CV_VERSION_MAJOR < 5;
}

DNNConfig dnn_config_from_name(const std::string& name) {
    const BackendToken* token = find_backend_token(name);
    if (!token) {
        CV_Error(cv::Error::StsBadArg, "dnn.backend: '" + name + "' must be one of " + backend_token_list());
    }
    if (!dnn_backend_supported(name)) {
        const std::string offered = available_targets(token->backend);
        // cv::Exception 而不是 std::runtime_error：每一个外壳（identify 的 JSON 错误、serve/mcp 与
        // demo 的 "Fatal:"）都已经 catch 它，所以"这个后端这个构建没有"和其它建 Net 失败走同一条
        // 出口。换成 std::exception 就等于让 7 个外壳各自决定要不要接，而漏掉一个的现场是 SIGABRT。
        CV_Error(cv::Error::StsNotImplemented,
            "dnn.backend=" + name + " needs " + token->needs + ", but this OpenCV " CV_VERSION +
            " does not provide that target (it offers " +
            (offered.empty() ? std::string("no target at all for that backend") : "[ " + offered + " ]") +
            "). Nothing is silently downgraded to CPU: rebuild OpenCV with that support, or pick " +
            dnn_supported_name_list());
    }
    // “你问的东西这个引擎不会用”= 不是（OPENCV backend，CPU target）这个组合。注意不能只看 target：
    // openvino 现在映射到 (INFERENCE_ENGINE, CPU)，target 就是 CPU，可 backend 仍旧会被 5.x 的
    // 图引擎忽略 —— 只看 target 会在最典型的那条路径上闭嘴。
    if ((token->backend != cv::dnn::DNN_BACKEND_OPENCV || token->target != cv::dnn::DNN_TARGET_CPU) &&
        !dnn_target_honoured()) {
        // 一次、一个地方、所有外壳（demo/serve/mcp/identify）都得到同一句话。
        static std::once_flag announced;
        std::call_once(announced, [&] {
            std::cerr << "warning: dnn.backend=" << name << " is available in this OpenCV " CV_VERSION
                      << ", but its graph engine ignores backends and targets (\"Targets are not supported "
                         "by the new graph engine for now\"); measured on this build: bit-identical "
                         "features and identical latency vs CPU. Running on CPU; use an OpenCV 4.x build "
                         "for the classic engine that actually uses this target." << std::endl;
        });
    }
    return DNNConfig{token->backend, token->target};
}

Pipeline::Pipeline(const PipelineConfig& cfg) : cfg_(cfg) {
    dnn_config_ = dnn_config_from_name(cfg.backend);

    det_shape_ = cfg.detector_input();
    display_shape_ = cfg.display_shape();
    output_names_ = {cfg.out_loc, cfg.out_conf, cfg.out_iou};

    // 默认尺寸的检测器先建好：gallery 构建要用它，第一个请求也不必等。
    Detector& default_detector = detector_for(det_shape_);

    // 预处理走**构造参数**，不是“构造后 set”：下面几行就是注册的入口，任何“设之前”
    // 的窗口期都会让 gallery 与查询用上两份不同的预处理，而分数看起来完全正常。
    extractor_ = std::make_unique<FeatureExtractor>(cfg.embedder_model, cfg.embedder_input(),
                                                    dnn_config_, embedder_preprocess(cfg));
    if (cfg.batch_mode != 0) {
        extractor_->set_batch_mode(cfg.batch_mode > 0);
    }

    // align.border 必须在本行之前设好：注册就发生在 Gallery::load_or_build 里，
    // 注册与推理用了不同的填充，gallery 与查询特征就不可比（本项目的硬约束）。
    if (cfg.align_border == "reflect") border_mode_ = cv::BORDER_REFLECT;
    else if (cfg.align_border == "replicate") border_mode_ = cv::BORDER_REPLICATE;
    else border_mode_ = cv::BORDER_CONSTANT;
    extractor_->set_align_border(border_mode_);

    // 活体检测器（PLAN.md §14）。契约（MiniFASNet 吃裸 BGR 0..255 = identity()）
    // 是构造参数；不进 Gallery::source_stamp —— 换活体模型不该重建 gallery.idx。
    if (cfg.spoof_enabled) {
        spoof_ = std::make_unique<SpoofDetector>(cfg.spoof_model, cfg.spoof_scale);
    }

    // 注册永远按配置的默认检测尺寸走（画布固定），否则换请求尺寸就会重算 gallery。
    // 有索引就只读索引（不解码照片），源文件/模型变了才重建。
    std::string gallery_err;
    gallery_ = Gallery::load_or_build(cfg, default_detector, *extractor_, display_shape_,
                                      cfg.rfactor, nullptr, &gallery_err);
    if (!gallery_err.empty()) {
        std::cerr << "gallery: " << gallery_err << std::endl;
    }
}

Detector& Pipeline::detector_for(cv::Size det_shape) {
    const std::pair<int, int> key{det_shape.width, det_shape.height};
    auto it = detectors_.find(key);
    if (it != detectors_.end()) {
        it->second.last_used = ++clock_;
        return *it->second.detector;
    }
    // 有界：尺寸来自请求，不设上限就是一条无界内存增长路径。淘汰最久未用的那个。
    if (detectors_.size() >= kMaxDetectorBuckets) {
        auto oldest = detectors_.begin();
        for (auto cur = detectors_.begin(); cur != detectors_.end(); ++cur) {
            if (cur->second.last_used < oldest->second.last_used) oldest = cur;
        }
        detectors_.erase(oldest);
    }
    std::vector<cv::String> names = output_names_;
    DetectorEntry entry;
    entry.detector = std::make_unique<Detector>(
        cfg_.detector_model, det_shape, cfg_.conf_thresh, cfg_.nms_thresh,
        cfg_.keep_top_k, dnn_config_, std::move(names));
    entry.last_used = ++clock_;
    auto [pos, ok] = detectors_.emplace(key, std::move(entry));
    (void)ok;
    return *pos->second.detector;
}

std::string Pipeline::fingerprint() const {
    // gallery 的内容摘要已经涵盖"模型 + 每张注册照片的大小/mtime + 照片列表"，
    // 再拼上画布尺寸（换画布等于换预处理，特征也会变）。
    std::ostringstream os;
    os << gallery_.fingerprint() << '|' << display_shape_.width << 'x'
       << display_shape_.height << '|' << gallery_.size();
    return os.str();
}

IdentifyResult Pipeline::identify(const cv::Mat& img, const IdentifyOptions& opt,
                                  const std::string& source) {
    IdentifyResult out;
    out.source = source;
    out.gallery_size = gallery_.size();
    out.detector_model = cfg_.detector_model;
    out.embedder_model = cfg_.embedder_model;
    if (img.empty()) {
        return out;
    }
    out.image_w = img.cols;
    out.image_h = img.rows;

    // 请求级检测尺寸：只换送进检测器的像素数。画布（display_shape_）保持配置值，
    // 因此对齐裁剪的来源分辨率与 gallery 一致 —— 换检测尺寸不会把特征推到另一个域。
    cv::Size det_shape = det_shape_;
    if (opt.detector_w > 0 && opt.detector_h > 0) {
        det_shape = cv::Size(opt.detector_w, opt.detector_h);
    }
    out.det_w = det_shape.width;
    out.det_h = det_shape.height;

    cv::Mat work = letterbox(img, display_shape_);
    const LetterboxMeta meta = letterbox_meta(img, display_shape_);

    const auto t0 = cv::getTickCount();
    std::vector<Face> dets = detector_for(det_shape).detect(work);
    const auto t1 = cv::getTickCount();
    std::vector<cv::Mat> features = extract_face_features(work, dets, *extractor_, det_shape);
    const auto t2 = cv::getTickCount();

    const double freq = cv::getTickFrequency();
    out.ms_detect = static_cast<double>(t1 - t0) / freq * 1000.0;
    out.ms_embed = static_cast<double>(t2 - t1) / freq * 1000.0;

    out.faces.reserve(dets.size());
    for (size_t i = 0; i < dets.size(); ++i) {
        const Face& f = dets[i];
        const cv::Mat& feat = (i < features.size()) ? features[i] : cv::Mat();

        FaceResult fr;
        fr.index = static_cast<int>(i);
        const cv::Point2f tl = det_to_original(f.bbox.top_left, meta, det_shape);
        const cv::Point2f br = det_to_original(f.bbox.bottom_right, meta, det_shape);
        fr.bbox = {tl.x, tl.y, br.x - tl.x, br.y - tl.y};
        fr.det_score = f.score;
        fr.aligned = !feat.empty();

        if (opt.include_landmarks) {
            fr.landmarks = landmarks_to_original(f.landmarks, meta, det_shape);
        }

        if (!feat.empty()) {
            float sim = -1.f;
            std::string name;
            if (gallery_.best_match(feat, cfg_.recogn_thresh, sim, name) &&
                sim >= opt.min_score) {
                fr.matched = FaceMatch{name, sim};
            }
            for (const auto& [idx, score] : gallery_.rank(feat, opt.top_k)) {
                if (score < opt.min_score) continue;
                fr.top_k.push_back(FaceMatch{gallery_.entries()[idx].person_id, score});
            }
        }

        if (opt.include_crops && !feat.empty()) {
            cv::Mat aligned = align_detection(work, f, det_shape, extractor_->inputSize(),
                                              border_mode_);
            if (!aligned.empty()) {
                std::vector<uchar> buf;
                if (cv::imencode(".png", aligned, buf)) {
                    fr.crop_png_b64 = base64_encode(buf);
                }
            }
        }

        if (opt.include_embedding && !feat.empty()) {
            const int dims = static_cast<int>(feat.total());
            fr.embedding.resize(dims);
            const float* ptr = feat.ptr<float>();
            std::copy(ptr, ptr + dims, fr.embedding.begin());
        }

        // 活体判定：每张检出的脸都跑（与 matched 无关）。框从检测空间映到画布
        // 坐标（work 始终是 display_shape_，同 draw() 的 rfactor 映射）；只对
        // 检出的脸跑——线协议没有外推帧，不存在轨迹缓存的问题（那是 demo 的事）。
        if (spoof_) {
            const float sx = static_cast<float>(work.cols) / det_shape.width;
            const float sy = static_cast<float>(work.rows) / det_shape.height;
            BndBox_xyxy box;
            box.top_left = {f.bbox.top_left.x * sx, f.bbox.top_left.y * sy};
            box.bottom_right = {f.bbox.bottom_right.x * sx, f.bbox.bottom_right.y * sy};
            SpoofVerdict v = spoof_->classify(work, box);
            if (v.ran) {
                fr.liveness = LivenessVerdict{v.score, liveness_pass(v.score, cfg_.spoof_thresh)};
            }
        }

        out.faces.push_back(std::move(fr));
    }
    out.ms_decode = 0.0;   // 解码发生在调用方（imread/imdecode），由外壳层填
    return out;
}

cv::Mat Pipeline::embed_image(const cv::Mat& img, int face_index) {
    if (img.empty()) {
        return {};
    }
    cv::Mat work = letterbox(img, display_shape_);
    std::vector<Face> dets = detector_for(det_shape_).detect(work);
    if (face_index < 0 || face_index >= static_cast<int>(dets.size())) {
        return {};
    }
    return extract_face_feature(work, dets[face_index], *extractor_, det_shape_);
}

ThresholdCheck check_recognize_threshold(const Gallery& gallery, const PipelineConfig& cfg) {
    ThresholdCheck c;
    c.threshold = cfg.recogn_thresh;
    c.est = gallery.self_estimate(static_cast<double>(cfg.recogn_thresh));
    c.estimable = c.est.gallery >= 2 && c.est.pairs > 0;
    c.certifiable = c.estimable && c.est.above > 0;
    if (c.est.pairs)
        // 与 est.far_1n 用同一个 n（=库大小），两个数才能直接比。
        c.far_1n_resolution = one_n_far_from_pair_rate(1.0 / static_cast<double>(c.est.pairs),
                                                       c.est.gallery);

    char buf[700];
    std::snprintf(buf, sizeof buf,
                  "\"thresh\":%.4f,\"gallery\":%zu,\"sampled\":%zu,\"pairs\":%zu,"
                  "\"above\":%zu,\"pair_rate\":%.3e,\"far_1n\":%.3e,"
                  "\"far_1n_resolution\":%.3e,\"estimable\":%s",
                  c.threshold, c.est.gallery, c.est.sampled, c.est.pairs, c.est.above,
                  c.est.pair_rate, c.est.far_1n, c.far_1n_resolution,
                  c.estimable ? "true" : "false");
    c.fields = buf;

    if (!c.estimable) {
        c.human = "threshold check: fewer than 2 enrolled people, so the 1:N "
                  "false-accept rate cannot be estimated yet";
        return c;
    }
    c.too_permissive = c.est.far_1n >= static_cast<double>(cfg.self_far_warn);
    if (c.too_permissive) {
        std::snprintf(buf, sizeof buf,
                      "recognize.thresh=%.2f against a %zu-person gallery admits "
                      "strangers: an unenrolled face is matched to somebody with "
                      "probability %.1f%% (per-pair rate %.3e over %zu gallery "
                      "cross-matches; a gallery-side estimate is good to the order of "
                      "magnitude, not the third digit - on LFW it ran 11 points high vs "
                      "held-out probes). Raise recognize.thresh, or calibrate on your "
                      "own population with './facer evaluate <dataset>'.",
                      c.threshold, c.est.gallery, 100.0 * c.est.far_1n,
                      c.est.pair_rate, c.est.pairs);
    } else if (c.est.above == 0) {
        // "一个都没超"不是"零"：库内配对只有 pairs 个，能证的尾概率下限是
        // 1/pairs。不报这个下限，0.00 会被读成"已证明安全"——那和把 0.2 当真
        // 是同一个错，只是方向相反。
        const double floor_far = c.far_1n_resolution;
        std::snprintf(buf, sizeof buf,
                      "recognize.thresh=%.2f against a %zu-person gallery: no cross-person "
                      "pair among %zu exceeded it, so the expected false-accept rate is "
                      "below %.1e (this gallery's one-pair resolution). Enroll more people, "
                      "or run './facer evaluate <dataset>' for a tighter number.",
                      c.threshold, c.est.gallery, c.est.pairs, floor_far);
    } else {
        std::snprintf(buf, sizeof buf,
                      "recognize.thresh=%.2f against a %zu-person gallery: an "
                      "unenrolled face is matched to somebody with probability %.2e "
                      "(per-pair rate %.3e over %zu gallery cross-matches; order of "
                      "magnitude, not the third digit).",
                      c.threshold, c.est.gallery, c.est.far_1n, c.est.pair_rate, c.est.pairs);
    }
    c.human = buf;
    return c;
}

std::string recognize_audit_fields(const ThresholdCheck& c, const char* thresh_key) {
    std::ostringstream os;
    os << "\"" << thresh_key << "\":" << format_float(c.threshold, 4)
       << ",\"gallery_persons\":" << c.est.gallery
       // 不可证就不是 0。null + 分辨率 + 原始计数，读的人才能自己算上界；一个光溜的
       // 0.000000 只能诱出一种误读（库里只有 2 人时尤其常见）。
       << ",\"far_1n_estimate\":"
       << (c.certifiable ? format_float(c.est.far_1n, 6) : std::string("null"))
       << ",\"far_1n_resolution\":"
       << (c.estimable ? format_float(c.far_1n_resolution, 6) : std::string("null"))
       << ",\"far_1n_above\":" << c.est.above << ",\"far_1n_pairs\":" << c.est.pairs
       << ",\"far_1n_certifiable\":" << (c.certifiable ? "true" : "false");
    return os.str();
}

// ---------------------------------------------------------------------------
// JSON 序列化
// ---------------------------------------------------------------------------

bool valid_detector_size(int w, int h, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (w <= 0 && h <= 0) return true;   // 未指定 = 用配置默认值
    if (w < 32 || h < 32 || w > 1024 || h > 1024) {
        return fail("detector_input must be within [32,1024], got " +
                    std::to_string(w) + "x" + std::to_string(h));
    }
    if (w % 8 != 0 || h % 8 != 0) {
        return fail("detector_input must be divisible by 8, got " +
                    std::to_string(w) + "x" + std::to_string(h));
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string format_float(double v, int precision) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(precision) << v;
    return os.str();
}

std::string error_to_json(const std::string& message, const std::string& code) {
    return "{\"status\":\"error\",\"error\":{\"code\":\"" + json_escape(code) +
           "\",\"message\":\"" + json_escape(message) + "\"}}";
}

std::string identify_to_json(const IdentifyResult& r, const IdentifyOptions& opt) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);

    os << "{";
    os << "\"status\":\"ok\",";
    os << "\"source\":\"" << json_escape(r.source) << "\",";
    os << "\"image_size\":[" << r.image_w << "," << r.image_h << "],";
    os << "\"detector_input\":[" << r.det_w << "," << r.det_h << "],";
    os << "\"timing_ms\":{";
    os << "\"detect\":" << format_float(r.ms_detect) << ",";
    os << "\"embed\":" << format_float(r.ms_embed) << ",";
    os << "\"total\":" << format_float(r.ms_detect + r.ms_embed);
    os << "},";
    os << "\"model\":{";
    os << "\"detector_model\":\"" << json_escape(r.detector_model) << "\",";
    os << "\"embedder_model\":\"" << json_escape(r.embedder_model) << "\",";
    os << "\"gallery_size\":" << r.gallery_size;
    os << "},";

    os << "\"faces\":[";
    for (size_t i = 0; i < r.faces.size(); ++i) {
        if (i) os << ",";
        const FaceResult& f = r.faces[i];
        os << "{";
        os << "\"index\":" << f.index << ",";
        os << "\"bbox\":[" << format_float(f.bbox[0]) << "," << format_float(f.bbox[1])
           << "," << format_float(f.bbox[2]) << "," << format_float(f.bbox[3]) << "],";
        os << "\"det_score\":" << format_float(f.det_score) << ",";
        os << "\"aligned\":" << (f.aligned ? "true" : "false") << ",";
        // liveness 只在 spoof 模型加载时出现（nullopt = 字段缺席，不是 0）。
        if (f.liveness) {
            os << "\"liveness\":{\"score\":" << format_float(f.liveness->score)
               << ",\"live\":" << (f.liveness->live ? "true" : "false") << "},";
        }

        if (f.landmarks) {
            const Landmarks_5& lm = *f.landmarks;
            auto pt = [](const cv::Point2f& p) {
                return "[" + format_float(p.x) + "," + format_float(p.y) + "]";
            };
            os << "\"landmarks\":{";
            os << "\"right_eye\":" << pt(lm.right_eye) << ",";
            os << "\"left_eye\":" << pt(lm.left_eye) << ",";
            os << "\"mouth_left\":" << pt(lm.mouth_left) << ",";
            os << "\"nose_tip\":" << pt(lm.nose_tip) << ",";
            os << "\"mouth_right\":" << pt(lm.mouth_right);
            os << "},";
        }

        os << "\"matched\":";
        if (f.matched) {
            os << "{\"person_id\":\"" << json_escape(f.matched->person_id) << "\","
               << "\"score\":" << format_float(f.matched->score) << "}";
        } else {
            os << "null";
        }
        os << ",";

        os << "\"top_k\":[";
        for (size_t k = 0; k < f.top_k.size(); ++k) {
            if (k) os << ",";
            os << "{\"person_id\":\"" << json_escape(f.top_k[k].person_id) << "\","
               << "\"score\":" << format_float(f.top_k[k].score) << "}";
        }
        os << "]";

        if (opt.include_crops && !f.crop_png_b64.empty()) {
            os << ",\"crop_png_b64\":\"" << f.crop_png_b64 << "\"";
        }
        if (opt.include_embedding && !f.embedding.empty()) {
            os << ",\"embedding\":[";
            for (size_t d = 0; d < f.embedding.size(); ++d) {
                if (d) os << ",";
                os << format_float(f.embedding[d], 6);
            }
            os << "]";
        }
        os << "}";
    }
    os << "]}";
    return os.str();
}

std::string people_to_json(const Pipeline& pipeline) {
    // 只暴露标识与来源信息，**永不**返回 embedding 或照片字节。
    std::ostringstream os;
    os << "{\"status\":\"ok\",\"items\":[";
    const auto& entries = pipeline.gallery().entries();
    bool first = true;
    for (const auto& e : entries) {
        if (!first) os << ",";
        first = false;
        os << "{\"person_id\":\"" << json_escape(e.person_id) << "\",\"n_photos\":"
           << e.n_photos << "}";
    }
    os << "],\"count\":" << entries.size() << ",\"fingerprint\":\""
       << json_escape(pipeline.gallery().fingerprint()) << "\"}";
    return os.str();
}

}  // namespace facer