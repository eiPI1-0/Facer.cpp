#include "cli/cli.hpp"
#include "cli/demo.hpp"

#include "app/api.hpp"
#include "app/config.hpp"
#include "app/gallery.hpp"
#include "core/engine.hpp"
#include "core/face_tracker.hpp"
#include "core/spoof.hpp"
#include "core/utils.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <charconv>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// .cpp 里用 using-directive（头文件里绝不）：内核在 `facer::`，见 RFPLAN §6.1。
using namespace facer;

using namespace cv;

namespace {

// 跨帧的识别状态。标签挂在**轨迹 ID** 上而不是框上：框每帧都在动、还可能被外推，
// ID 才是"同一个人"的载体。
// 一次"真证据"的结果。分数挂在同一条记录上，于是它的生命周期与标签完全一致：
// 外推帧沿用上一次实测的分数，而那条轨迹本来就已经画成橙色细线（draw 的约定），
// 不需要再为"这个分数是几帧前的"新增状态或新增视觉语言。
struct Label {
    std::string name;       // 空 = 这次不提像（空名也是真证据：人脸走开了名字必须跟着走）
    float score = -1.0f;    // 库里最像那个人的 cosine —— **没到阈值时也照样有值**
    bool has_score = false; // 只有"空库 / 对齐失败"才是 false。-1.0 不当哨兵用：真实 cosine
                            // 本来就能是负的（跨人实测 -0.05 量级）
    long frame_no = 0;
};

struct Recognizer {
    std::map<int, Label> label_of;      // 轨迹 ID -> 最近一次真证据
    // 活体判定缓存（core/spoof.hpp 的 LivenessCache，语义在那里钉：实测帧覆盖
    // 包括假判定，外推帧沿用，超 max_lost 作废）。
    LivenessCache spoof_of;
    std::vector<cv::Mat> features;      // 复用，省掉每帧重新分配
};

struct FrameOut {
    std::vector<Face> faces;             // 与 tracks 等长（含纯预测轨迹），画框用
    std::vector<char> measured;          // 1 = 本帧有检测支撑，0 = 外推（draw 会画成细线/另色）
    std::vector<std::string> names;      // 与 faces 等长；空 = 认不出。怎么显示由调用方定，
                                         // 这里不写死 "Unknown"（万一有人建了 data/Unknown/）
    std::vector<float> scores;           // 仅当 has_score 有意义
    std::vector<char> has_score;
    std::vector<char> liveness;          // 与 faces 等长：0 = 无判定，1 = live，2 = spoof
                                         // （draw 据此画红框）；spoof 关着时全 0
    std::vector<float> liveness_scores;  // 与 faces 等长；仅当 liveness != 0 有意义
};

// 识别策略：只有"本帧有检测支撑"的轨迹才去对齐+提特征；纯预测的沿用缓存里上一次
// 的真证据（超过 max_lost 帧就作废）。
//
// 为什么不拿外推的几何去识别：预测的关键点 = 上一帧实测值 + 速度×帧数，它喂进嵌入
// 模型会产出一个"看起来完全正常"的垃圾特征 —— 没有任何异常信号，表现就是幽灵框上
// 冒出随机名字。顺带省下预测帧每脸 4.47 ms。
// 反过来，"这次不像任何人"也是真证据：必须把旧标签清掉（写空名），否则人脸走开了
// 名字还赖在框上。
FrameOut recognize_frame(Recognizer& rec,
                         const std::vector<TrackView>& tracks,
                         long frame_no,
                         int max_lost,
                         const facer::Gallery& gallery,
                         float recogn_thresh,
                         const cv::Mat& im,
                         FeatureExtractor& extractor,
                         const cv::Size& det_shape,
                         const SpoofDetector* spoof,
                         float spoof_thresh) {
    FrameOut out;
    out.faces.reserve(tracks.size());
    out.measured.reserve(tracks.size());
    out.names.reserve(tracks.size());
    out.liveness.reserve(tracks.size());
    out.liveness_scores.reserve(tracks.size());

    std::vector<Face> to_embed;              // 只含有检测支撑的轨迹
    std::vector<size_t> embed_of;            // to_embed[k] -> tracks 下标
    for (const auto& t : tracks) {
        out.faces.push_back(t.face);
        out.measured.push_back(t.measured ? 1 : 0);
        if (t.measured) {
            to_embed.push_back(t.face);
            embed_of.push_back(size_t(&t - tracks.data()));
        }
    }

    // features[k] 与 to_embed[k] 一一对应；对齐失败的人脸对应空 Mat
    rec.features = extract_face_features(im, to_embed, extractor, det_shape);
    // 空库时 best_match 给不出任何数（rank 为空），那种情况明确标成"没有分数"，
    // 不让 -1.0 这个初始化值冒充一个 cosine。
    const bool can_score = gallery.size() > 0;
    for (size_t k = 0; k < embed_of.size(); ++k) {
        Label lab;
        lab.frame_no = frame_no;
        if (!rec.features[k].empty()) {
            float sim = -1.0f;
            std::string hit;
            // 走的是与 identify / serve / verify **同一个** best_match：画面上那个数字必须
            // 就是做决定用的那个数字，不能是第二套算法（第二套迟早对不上）。
            if (gallery.best_match(rec.features[k], recogn_thresh, sim, hit)) {
                lab.name = hit;
            }
            lab.score = sim;
            lab.has_score = can_score;
        }
        rec.label_of[tracks[embed_of[k]].id] = lab;
    }

    for (auto it = rec.label_of.begin(); it != rec.label_of.end();) {
        if (frame_no - it->second.frame_no > max_lost) {
            it = rec.label_of.erase(it);
        } else {
            ++it;
        }
    }

    // 活体判定（PLAN.md §14）：只对 measured 的脸跑 —— 预测框是 v·age 平移，
    // 脸一动裁剪就偏，而偏的裁剪产出的判定看上去完全正常（和幽灵框上的垃圾
    // 特征同一个病）。框从检测空间映到画布坐标（同 draw() 的 rfactor 映射）。
    // 判定按轨迹 id 缓存：实测帧覆盖（**包括假判定**），外推帧沿用。
    if (spoof) {
        const double sx = static_cast<double>(im.cols) / det_shape.width;
        const double sy = static_cast<double>(im.rows) / det_shape.height;
        for (const auto& t : tracks) {
            if (!t.measured) continue;
            BndBox_xyxy box;
            box.top_left = {t.face.bbox.top_left.x * sx, t.face.bbox.top_left.y * sy};
            box.bottom_right = {t.face.bbox.bottom_right.x * sx,
                                t.face.bbox.bottom_right.y * sy};
            SpoofVerdict v = spoof->classify(im, box);
            if (v.ran) {
                rec.spoof_of.put(t.id, v.score, liveness_pass(v.score, spoof_thresh), frame_no);
            }
        }
    }
    rec.spoof_of.expire(frame_no, max_lost);

    for (const auto& t : tracks) {
        const auto it = rec.label_of.find(t.id);
        if (it == rec.label_of.end()) {
            out.names.emplace_back();
            out.scores.push_back(-1.0f);
            out.has_score.push_back(0);
        } else {
            out.names.push_back(it->second.name);
            out.scores.push_back(it->second.score);
            out.has_score.push_back(it->second.has_score ? 1 : 0);
        }
        float ls = 0.0f;
        bool live = false;
        if (rec.spoof_of.get(t.id, frame_no, max_lost, ls, live)) {
            out.liveness.push_back(live ? 1 : 2);
            out.liveness_scores.push_back(ls);
        } else {
            out.liveness.push_back(0);
            out.liveness_scores.push_back(0.0f);
        }
    }
    return out;
}

// 建流水线 + 跑循环。异常（模型读盘失败、后端不可用）由 main 的 catch 统一兜住。
int run_pipeline(const PipelineConfig& cfg, const std::string& source) {
    // token -> 引擎配置：只有 api.cpp 那一张词表/一个转换点（以前这里另有一份三行三元，
    // 与 api.cpp 的那份必须手抄一致）。不可用的后端在这里抛错，消息里带这个构建真实提供了什么。
    const DNNConfig dnn_config = dnn_config_from_name(cfg.backend);
    const Size img_shape = cfg.detector_input();
    const Size display_shape = cfg.display_shape();
    const int rfactor = cfg.rfactor;

    Detector detector(cfg.detector_model, img_shape, cfg.conf_thresh, cfg.nms_thresh,
                      cfg.keep_top_k, dnn_config,
                      {cfg.out_loc, cfg.out_conf, cfg.out_iou});
    // 预处理走构造参数：它必须在下面建 Gallery 之前生效，而构造参数让“设晚了”
    // 这个错误在结构上不可能发生（注册就发生在 load_or_build 里）。
    FeatureExtractor extractor(cfg.embedder_model, cfg.embedder_input(), dnn_config,
                               facer::embedder_preprocess(cfg));
    if (cfg.batch_mode != 0) {
        extractor.set_batch_mode(cfg.batch_mode > 0);
    }

    // align.border -> OpenCV 边界填充类型。挂在 extractor 上（不是全局变量），并且
    // 必须在建 Gallery 之前设：注册就发生在 load_or_build 里，注册与推理
    // 用了不同的填充，gallery 与查询特征就不可比（同一预处理是硬约束）。
    int border_mode = cv::BORDER_CONSTANT;
    if (cfg.align_border == "reflect") border_mode = cv::BORDER_REFLECT;
    else if (cfg.align_border == "replicate") border_mode = cv::BORDER_REPLICATE;
    extractor.set_align_border(border_mode);

    bool gallery_rebuilt = false;
    std::string gallery_err;
    facer::Gallery gallery = facer::Gallery::load_or_build(
        cfg, detector, extractor, display_shape, rfactor, &gallery_rebuilt, &gallery_err);
    if (!gallery_err.empty()) std::cerr << "gallery: " << gallery_err << std::endl;
    std::cout << "Loaded " << gallery.size() << " person(s) from " << cfg.data_dir
              << (gallery_rebuilt ? " (rebuilt)" : " (index)") << std::endl;

    // 活体检测器（spoof.enabled，PLAN.md §14）。契约（MiniFASNet 吃裸 BGR 0..255
    // = identity()）是构造参数；不进 gallery 的任何缓存 —— 换活体模型不重建 gallery.idx。
    std::unique_ptr<SpoofDetector> spoof;
    if (cfg.spoof_enabled) {
        spoof = std::make_unique<SpoofDetector>(cfg.spoof_model, cfg.spoof_scale);
    }

    // 跟踪器默认值来自实测（本机 CPU，960x720，1 张人脸）：YuNet 检测 0.93 ms/帧，
    // MobileFaceNet 提特征 4.47 ms/脸 —— 提取才是瓶颈，跳过检测每帧只省 ~0.75 ms，
    // 却让框最大误差从 5.9px 涨到 18px，故默认每帧检测。关联与生命周期参数见 knob 注释。
    TrackerParams tparams;
    tparams.iou_threshold = cfg.tracker_iou;
    tparams.dist_ratio    = cfg.tracker_dist;
    tparams.detect_every  = cfg.detect_every;
    tparams.max_lost      = cfg.max_lost;
    tparams.min_hits      = cfg.min_hits;
    FaceTracker tracker(tparams);

    // 纯数字（不限一位）→ 摄像头索引；其它一律交给 VideoCapture，
    // 它接受图片、视频、URL、GStreamer 流水线等。注意单个数字 "0".."9" 若按
    // 设备名传给 VideoCapture 会被 FFMPEG 后端拒绝，所以数字必须走索引分支。
    int camera_index = -1;
    if (std::from_chars(source.data(), source.data() + source.size(), camera_index).ec ==
        std::errc()) {
        camera_index = std::stoi(source);
    }

    cv::VideoCapture cap;
    if (camera_index >= 0) {
        cap.open(camera_index);
    } else {
        cap.open(source);
    }
    if (!cap.isOpened()) {
        std::cerr << "Cannot open source: " << source << std::endl;
        return -1;
    }
    // 文件/图片源：读完就退出，但保留窗口到按键，否则结果一闪而过。
    const bool live_camera = camera_index >= 0;

    cv::Mat im;
    cv::TickMeter cvtm;
    Recognizer recognizer;
    long frame_no = 0;

    String title = "Facer.cpp@eipi10";

    while (true) {
        cap >> im;
        if (im.empty()) {
            break;
        }

        // 统一 letterbox 到 display_shape（保持长宽比 + 居中补黑边）：
        //  (1) draw()/putText() 按 rfactor 把 160x120 检测坐标映射到图像坐标，
        //      该假设要求图像恰好是 input_shape * rfactor —— 补边后正好满足，
        //      且补边是居中的，坐标无需额外偏移；
        //  (2) 注册照片走同样的预处理，两者尺度一致特征才可比；
        //  (3) 直接拉伸会把竖构图人脸横向拉扁，检测分数明显下降。
        im = letterbox(im, display_shape);

        cvtm.start();

        // 跟踪器决定本帧是否跑全图 DNN 检测；输出是带稳定 ID 的轨迹视图
        ++frame_no;
        const bool detect_now = tracker.needs_detection();
        tracker.update(detector.shape(),
                       detect_now ? detector.detect(im) : std::vector<Face>{});
        const std::vector<TrackView>& tracks = tracker.tracks();

        const FrameOut fr = recognize_frame(recognizer, tracker.tracks(), frame_no,
                                            tracker.params().max_lost, gallery,
                                            cfg.recogn_thresh,
                                            im, extractor, detector.shape(),
                                            spoof.get(), cfg.spoof_thresh);
        // 一个框一行字（旧版是两行：名字由这里打、置信度由 draw 打）。合并后比旧版还省：
        // 实测所有文字合计 0.05 ms/帧（8 脸），而提特征是 4.47 ms/脸 —— 差两个量级。
        // 认不出的脸打 "? <库里最像的分数>"：这一格以前只有 "Unknown"，而那个数恰好是解释
        // "为什么没匹配上"最有用的信息，且 best_match 在拒绝时也照填它，不要额外代价。
        const bool identity = cfg.display_label == "identity";
        std::vector<std::string> texts(fr.faces.size());
        for (size_t i = 0; i < fr.faces.size(); ++i) {
            // 判为 spoof 的脸：身份标签压掉（镜头前举着 alice 的照片不是 alice），
            // 框上写活体分数（有符号，负 = 越像假脸）；红框由 draw() 按 liveness 画。
            if (fr.liveness[i] == 2) {
                texts[i] = cv::format("spoof %.4f", fr.liveness_scores[i]);
                continue;
            }
            std::string text = fr.names[i].empty() ? std::string("?") : fr.names[i];
            if (identity) {
                if (fr.has_score[i]) text += cv::format(" %.4f", fr.scores[i]);
            } else {
                text += cv::format(" %.4f", fr.faces[i].score);
            }
            texts[i] = text;
        }

        cvtm.stop();

        std::string timeLabel = cv::format("Inference time: %.2f ms", cvtm.getTimeMilli());
        cv::putText(im, timeLabel, cv::Point(0, 25), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);

        // legend：身份分数是对**整个库取 max**，所以它与库大小有关、不是概率、不同库之间不可比
        // （同一个 0.20 阈值在 610 人库里 99.7% 误识）。判定线与库人数不写在画面上，这个数就
        // 会被当成概率读 —— 正是"分数看起来正常所以没事"那个故障形状的另一半。
        std::string legend = identity
            ? cv::format("box number = best match cosine, match if >= %.2f  |  gallery %d",
                         cfg.recogn_thresh, static_cast<int>(gallery.size()))
            : std::string("box number = YuNet detection confidence");
        if (spoof) {
            legend += cv::format("  |  red box = spoof (liveness < %.2f)", cfg.spoof_thresh);
        }
        cv::putText(im, legend, cv::Point(0, im.rows - 12), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(200, 200, 200), 1);

        draw(im, fr.faces, rfactor, &fr.measured, &texts, &fr.liveness);

        cvtm.reset();
        cv::imshow(title, im);
        const int key = cv::waitKey(live_camera ? 1 : 0);   // 文件源：停在最后一帧
        if ((key & 0xFF) == 27)
            break;
    }

    return 0;
}

}  // namespace

// 演示用实时循环（摄像头/图片/视频 + 窗口 + 画框）。保留原样，供 `facer demo`
// 与旧命令行形式 `./facer 0` 使用；生产路径是 identify/enroll/serve/mcp。
int run_demo(int argc, char *argv[])
{
    // 全部可调项的唯一来源是 PipelineConfig；key 名单见 config.cpp 的 knob 表。
    // 优先级：内置默认 < 配置文件 < 命令行。故命令行覆盖项先记下来，加载文件之后再应用。
    PipelineConfig cfg;
    std::string source;        // 摄像头索引，或图片/视频/URL 路径
    std::string config_path;
    // CLI 覆盖按出现顺序记录，全部在配置文件之后应用 => 优先级
    // 内置默认 < 配置文件 < 命令行（后出现的覆盖先出现的）。
    // backend/batch 这类便捷 token 也走同一条通道，不另设专用变量。
    std::vector<std::pair<std::string, std::string>> overrides;
    bool show_help = false;
    bool dump_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (dnn_backend_known(arg)) {
            overrides.emplace_back("dnn.backend", arg);
        } else if (arg == "batch") {
            overrides.emplace_back("dnn.batch_mode", "1");
        } else if (arg == "nobatch") {
            overrides.emplace_back("dnn.batch_mode", "-1");
        } else if (arg == "--set" || arg.rfind("--set=", 0) == 0) {
            std::string assignment = (arg == "--set") ? ((i + 1 < argc) ? argv[++i] : std::string())
                                                      : arg.substr(std::string("--set=").size());
            const size_t eq = assignment.find('=');
            if (eq == std::string::npos) {
                std::cerr << "--set expects key=value, got '" << assignment << "'" << std::endl;
                return -1;
            }
            overrides.emplace_back(assignment.substr(0, eq), assignment.substr(eq + 1));
        } else if (arg == "--config") {
            if (i + 1 >= argc) {
                std::cerr << "--config expects a path" << std::endl;
                return -1;
            }
            config_path = argv[++i];
        } else if (arg.rfind("--config=", 0) == 0) {
            config_path = arg.substr(std::string("--config=").size());
        } else if (arg == "--dump-config") {
            dump_only = true;
        } else if (arg == "-h" || arg == "--help") {
            show_help = true;
        } else if (arg.rfind("--", 0) == 0) {
            std::cerr << "Unknown option: " << arg << std::endl;
            print_usage(argv[0]);
            return -1;
        } else if (!source.empty()) {
            std::cerr << "More than one source: " << source << " and " << arg << std::endl;
            return -1;
        } else {
            source = arg;
        }
    }

    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    std::string cfg_err;
    std::vector<std::string> cfg_warnings;
    if (!config_path.empty() && !load_config(config_path, cfg, cfg_err, cfg_warnings)) {
        std::cerr << "Invalid config: " << cfg_err << std::endl;
        return -1;
    }
    for (const auto& override : overrides) {
        const Knob* knob = nullptr;
        std::vector<std::string> candidates;
        if (!find_knob(override.first, &knob, &candidates)) {
            std::cerr << "Unknown knob: " << override.first;
            if (!candidates.empty()) {
                std::cerr << "; did you mean";
                for (const auto& c : candidates) std::cerr << " " << c;
            } else {
                std::cerr << "; valid keys:";
                for (const auto& k : knobs()) std::cerr << " " << k.key;
            }
            std::cerr << std::endl;
            return -1;
        }
        if (!set_knob(*knob, override.second, cfg, cfg_err)) {
            std::cerr << "Invalid config: " << cfg_err << std::endl;
            return -1;
        }
    }

    // 所有输入都应用完，才解析资产路径：三条相对路径统一挂到 paths.root 上。
    // root 未指定时就是 cwd，所以只调阈值的配置文件不会挪动资产位置（那类意外比
    // "必须从 build/ 运行"更难查）。要锚定就在配置文件里显式写 `paths.root: .`。
    resolve_asset_paths(cfg, ".");

    if (!validate_config(cfg, cfg_err, cfg_warnings)) {
        std::cerr << "Invalid config: " << cfg_err << std::endl;
        return -1;
    }
    for (const auto& warning : cfg_warnings) {
        std::cerr << "config warning: " << warning << std::endl;
    }

    if (dump_only) {
        dump_config(std::cout, cfg);
        return 0;
    }
    if (source.empty()) {
        std::cerr << "No source given." << std::endl;
        print_usage(argv[0]);
        return -1;
    }

    // 模型文件在场且真是权重，才值得去建流水线：否则报错来自 OpenCV 的 importer，
    // 用户看不出是哪个 knob 指错了。
    std::string asset_err, asset_hint_text;
    if (!check_model_files(cfg, asset_err, &asset_hint_text)) {
        std::cerr << "Invalid config: " << asset_err << asset_hint_text << std::endl;
        return -1;
    }

    try {
        return run_pipeline(cfg, source);
    } catch (const cv::Exception& e) {
        // 模型文件缺失、或后端没编进这个 OpenCV（本机无 cuda / openvino / vulkan 插件）都会抛
        // cv::Exception。配置项让这些变成用户可犯的错，所以要报清原因而非 core dump。
        std::cerr << "Fatal: " << e.what() << std::endl;
        return -1;
    }
}
