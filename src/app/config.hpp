#ifndef CONFIG_HPP
#define CONFIG_HPP

#include <limits>
#include <ostream>
#include <string>
#include <variant>
#include <vector>

#include <opencv2/core.hpp>

// 配置也在 `facer::` 里：它是库里最后一个待在全局作用域的公开头。
// （层序不变：`app/config.hpp` 谁都能 include，方向仍是向下的。）
namespace facer {

// 流水线的全部可调项，main.cpp 的唯一来源。
// 库层（engine.hpp / gallery.hpp）绝不包含本头：把 app 层概念漏进库头 = 每次调参全量重编。
struct PipelineConfig {
    // 资产路径。三条相对路径都相对 asset_root 解析（见 resolve_asset_paths）；
    // asset_root 为空表示"未指定"，由调用方给默认值（无配置文件时就是 "."）。
    std::string asset_root;
    std::string detector_model = "./models/yunet_120x160.onnx";
    // 默认 embedder。edgeface_xs_gamma_06.onnx 是公开下载（yakhyo/edgeface-onnx，MIT；
    // EdgeFace, TBIOM 2024），scripts/get_models.sh 按 sha256 拉它。与 MobileFaceNet 同一
    // 输入契约（112x112、mean/std 127.5、swap_rb=1），所以换模型不需要动 embedder.mean_*/std_*。
    // 换默认值的理由不是"它分数更高"。测量上的事实（同一几何、OpenCV 5.1，见
    // docs/evaluation.md#comparing-embedders-matched-far-not-a-fixed-threshold）：发布语料（23 人、220 对）
    // 上它更好（AUC 0.9921 vs 0.9791，冒充对均值 0.0000 vs 0.0148）；在尾长 5 倍的 24 人语料
    // （1104 对）上两者打平（0.45 处 FAR 都是 0、FRR1:N 都是 0.1875，AUC 差 0.0006），但它的冒充
    // 分布明显更紧（均值 0.0058 vs 0.0192，最大对 0.3721 vs 0.4249）。真正的决定性理由是可得性：
    // 它是带许可的公开 release 资产，脚本能按 sha256 固定下来，MobileFaceNet 从来没确认可再分发。
    // 代价也要写在这：每脸耗时 3.10 → 5.94 ms（单独量 FeatureExtractor::extract，40 次中位）。
    std::string embedder_model = "./models/edgeface_xs_gamma_06.onnx";
    std::string data_dir       = "./data/";
    // 注册索引的落盘位置。空串 = 不持久化（每次启动重新注册）。
    // 之所以要它：注册要跑 detect+embed，每个 worker 各算一遍会拖慢启动；有了索引，
    // 所有 worker 读同一个文件，并把它作为结果缓存指纹的一部分。
    std::string gallery_index  = "./gallery.idx";
    // 进程内 bearer 鉴权（PLAN.md D3）：空 = 关闭，此时只允许绑 loopback。
    // 文件只存 sha256，磁盘上没有可用凭据；`./facer token --name x` 生成一行。
    std::string auth_tokens_file = "";
    // 结构化日志目的地：stderr（默认）| off | 文件路径。审计行与运行行共用它 ——
    // 同一份 JSON-lines 流按时间交错，排障不需要跨文件对时间戳。查询行不含 person_id。
    std::string log_sink = "stderr";
    // 运行日志级别：off|error|warn|info|debug。审计行不受它影响（安全记录不能被静音），
    // 唯一能关掉审计的是 log_sink: off —— 那是显式配置动作，不是调级别的手滑。
    std::string log_level = "warn";

    // 模型契约：改错不会崩，只会输出垃圾。只应在换模型文件时一同修改。
    int detector_input_w = 160, detector_input_h = 120;   // YuNet + PriorBox::decode 的先验框布局
    int embedder_input_w = 112, embedder_input_h = 112;   // ArcFace 对齐模板 = 两个已知 embedder 的输入

    // 嵌入模型的输入契约（与权重同等级别）：y[c] = (p[c] - mean_c) / std_c，p 是 0..255 的
    // 像素，mean/std 按**模型看到的通道序**写（默认 swap_rb=1，所以是 r,g,b；把 swap_rb 设成
    // 0 就要把三元组反过来写）。core 侧的类型是 NetPreprocess（存 1/std，热路径一次乘法），
    // 这里存 std 是因为 model card 就是那么写的 —— 抄 card 时零算术。
    //   insightface / ArcFace（默认）：mean 127.5 127.5 127.5，std 同值（= (p-127.5)/127.5）
    //   归一化烙在图里的导出（opencv_zoo SFace 2021dec）：mean 0，std 1（吃原始像素）
    //   torchvision 的 ImageNet 三元组：乘 255 后填（代码里有 NetPreprocess::imagenet()）
    // 错这条的症状是“谁都像同一个人”，而 self-match 仍然 1.0000（完全不可见），所以它必须是
    // 旋钮。validate_config 拦住“抄 torchvision 却忘乘 255”那一类（mean 在 0..1 且 std < 8）。
    // 表在 docs/models.md#swapping-the-embedder。
    float embedder_mean_r = 127.5f;
    float embedder_mean_g = 127.5f;
    float embedder_mean_b = 127.5f;
    float embedder_std_r  = 127.5f;
    float embedder_std_g  = 127.5f;
    float embedder_std_b  = 127.5f;
    int   embedder_swap_rb = 1;

    // 检测
    float conf_thresh = 0.6f;
    float nms_thresh  = 0.3f;
    int   keep_top_k  = 750;
    // 检测头三个输出张量的名字（本仓库的 YuNet 导出：loc / conf / iou）
    std::string out_loc = "loc", out_conf = "conf", out_iou = "iou";

    // 识别与显示
    //
    // 默认 0.45 是**量出来的**，不是选好的（./facer evaluate 在 LFW 上跑出的表，见
    // README "阈值"一节）。关键事实：identify 是对整个库取最大值，所以同一个阈值的
    // 误接受率随库增长：单对比 FAR@0.20 = 1.26%，而在 610 人库里 1:N 误接受率是
    // 99.7%，在 1680 人库里是 100%。0.45 是"FRR 开始陡峭上升之前能拿到的最大安全
    // 边际"：610 人库的 FAR_1N 从 0.997 降到 0.013，代价是 FRR_1N 从 1.7% 升到 2.6%。
    //
    // 换 embedder 时这个值要不要跟着换？配对过的（docs/evaluation.md 的对比块）：在同一份
    // 公有领域留出语料（24 人、1104 冒充对）上按**同一个实测 FAR1:1** 读两个模型的阈值，两者
    // 几乎重合（FAR1:1=5e-3 时 MobileFaceNet 0.3495 / EdgeFace 0.3530；1e-2 时 0.3085 / 0.3065，
    // 后者与两分布的 99 分位 0.3085 / 0.3062 对得上），而 0.45 对两者都在观测尾巴之外
    // （该语料最大冒充对 0.4249 / 0.3721），@0.45 的 FRR1:N 也相同（0.1875）。
    // 所以换 embedder 不换阈值。想调低它需要一条比这更长的尾巴：1104 个冒充对只能证到
    // 9e-4，而 0.45 当初是定在 LFW 的 1.9e-5 上（1:1），差三个数量级 —— 那要用 600+ 身份的
    // 数据集跑 `./facer evaluate --matched-far=...`，不要凭手感挪。
    float recogn_thresh = 0.45f;
    // 启动自检的告警线：库内自校对估出的 1:N 误接受率 >= 此值时 WARNING。
    // 它是报告阈值，不是安全阈值：决定的是什么时候开口，不是谁能进门
    // （那是 recogn_thresh 的事）；0 = 总是告警。
    float self_far_warn = 0.01f;
    int   rfactor       = 6;      // display_shape = detector_input * rfactor（派生，不可单独设）

    // 活体检测（spoofing / PAD，设计见 PLAN.md §14）。与识别正交的一根轴：识别回答
    // "是谁"，这里回答"是不是真人"，每张实测脸各一次独立前向（MiniFASNet V2，1.7 MB，
    // 单帧）。默认关：关着时一切行为逐字节不变，现有锚点不动。
    int   spoof_enabled = 0;       // 0=off, 1=on（bool 不进 knobs 的 variant，照 batch_mode 的先例）
    std::string spoof_model = "./models/MiniFASNetV2.onnx";
    // 有符号分数 p_real - max(p_fake) 的门槛（softmax 三类，class 1 = Real）：score >= thresh
    // 才算真人。0.0 恰好等价于 argmax==Real（上游行为）；校准值待重放实测后补（PLAN.md §14.6）。
    float spoof_thresh = 0.0f;
    // 裁剪外扩系数（bbox 中心外扩 scale 倍、clip 到图内）。V2 要 2.7，V1SE 变体要 4.0，
    // validate_config 按文件名成对校验。不是输入尺寸——那个是模型契约（80x80 固定，见 core/spoof.hpp）。
    float spoof_scale = 2.7f;

    // 跟踪（关联与生命周期，见 face_tracker.hpp 的设计说明）
    // 关联走两条门取分：框 IoU，或"中心位移 < dist_ratio×框平均尺寸"。
    // 只靠 IoU 会在贴边时把一个脸拆成多条并行轨迹：同一个脸的框几何会在"整脸框"和
    // "只剩可见部分的框"之间跳，实测相邻帧 IoU 只有 0.37，低于旧的 0.45 单一阈值
    // → 一个脸两条轨迹同时画（画面表现就是"突然冒出好几个框"）。
    float tracker_iou  = 0.30f;
    float tracker_dist = 0.60f;   // 距离门系数：0.6×框尺寸 ≈ 同目标一步的合理位移
    int   detect_every = 1;       // 实测：检测 0.93ms vs 提特征 4.47ms/脸，调大省不了多少
    int   max_lost     = 5;       // 旧默认 15：一次误检/一次拆分能挂 16 帧残影，太长
    int   min_hits     = 2;       // 命中 2 次检测才上屏：单帧误检从此不上屏也不被识别

    // 人脸贴边时，对齐用的 side×side 窗口会超出图像边界，超出的部分怎么填：
    // constant（黑边，默认）| reflect（镜像）| replicate（边缘复制）。
    // 实测（2 身份 × 13 增强图 × 4 条边 × 裁掉窗口 25/50/75% = 312 例，指标 = 与未裁剪
    // 参考特征的 cosine）：constant 0.507 / reflect 0.509 / replicate 0.489 —— replicate
    // 明显更差、reflect 在噪声范围内，所以默认保持旧的黑边行为。
    std::string align_border = "constant";
    // 试过"贴边人脸再做一次水平镜像的 TTA 取高分"：实测 312 例贴边裁剪里平均 cosine 只
    // +0.006、312 例只多救回 1 例，代价是每张受影响的脸多一次 forward。已删除，别按直觉
    // 加回来 —— 镜像不找回丢掉的像素，只把缺口挪到窗口另一侧（模型对镜像本就近乎不变，
    // self vs self-flip cosine 0.97/0.98）。贴边人脸的旋钮只有 align.border。

    // 框上那个数字打的是哪个分数：identity（默认，身份分数）| detector（检测置信度）。
    // 两个分数都是每帧已经算出来的：身份分数 = gallery.best_match 填的 sim（它在低于
    // 阈值时也照填最高的那个，所以"未匹配"也有数字可打），检测置信度 = Face::score。
    // 所以换到 identity 不多一次 forward：实测 8 脸时所有文字合计 0.05 ms，而提特征是
    // 4.47 ms/脸 —— 差两个量级。
    // 语义上的坑（进 docs、不靠代码洗）：身份分数是对**整个库取 max**，与库大小相关，
    // 不同库之间不可比（同一个阈值 0.20 在 610 人库里 99.7% 误识，0.45 才压到 1.3%）。
    // 所以画面上必须同时给出判定线（见 cli/demo.cpp 的 legend），而不是把分数洗得像概率。
    std::string display_label = "identity";

    // 后端
    std::string backend = "cpu";  // 词表见 api.cpp 的 BackendToken（七项，含 npu/opencl/vulkan）
    int batch_mode = 0;           // 0=按后端自动, 1=强制 batch, -1=强制逐张

    cv::Size detector_input() const { return cv::Size(detector_input_w, detector_input_h); }
    cv::Size embedder_input() const { return cv::Size(embedder_input_w, embedder_input_h); }
    cv::Size display_shape()  const { return detector_input() * rfactor; }
};

// 单一真源：每个可调项在这里描述一次（点分 key + 成员指针 + 取值区间）。
// 配置文件解析、--set 覆盖、--dump-config 全部由这张表生成，不许出现绕过表的分支。
// 成员指针类型必须取别名：`int PipelineConfig::*` 直接写在模板实参里 g++ 会报
// "two or more data types in declaration of 'type name'"。
using IntMember   = int PipelineConfig::*;
using FloatMember = float PipelineConfig::*;
using StrMember   = std::string PipelineConfig::*;

struct Knob {
    const char* key;
    std::variant<IntMember, FloatMember, StrMember> member;
    double lo = -std::numeric_limits<double>::infinity();   // string 类型忽略区间
    double hi =  std::numeric_limits<double>::infinity();
    const char* group = "";      // dump 时的分组标题
    const char* comment = "";    // dump 时写在条目上方的说明（生成的配置自解释）
    // 少数 string knob 用空串表达"关闭"（paths.gallery_index）。默认拒绝空值：
    // 空路径通常是打错，而不是意图。
    bool allow_empty = false;
};

const std::vector<Knob>& knobs();

// 按 key 查表；未找到返回 false，并在 candidates 里给出相近的合法 key（拼错时提示用）。
bool find_knob(const std::string& key, const Knob** knob, std::vector<std::string>* candidates = nullptr);

// 从字符串设值（--set 用），带类型与区间校验；失败时 err 带 key 名与实际值。
bool set_knob(const Knob& knob, const std::string& value, PipelineConfig& cfg, std::string& err);

// 读 flat 点分 key 的配置文件（cv::FileStorage，零新依赖）。未知 key -> 警告并给候选；
// 类型不符或越界 -> 硬失败，err 指名 key。文件不存在也失败（显式给的路径必须存在）。
bool load_config(const std::string& path, PipelineConfig& cfg,
                 std::string& err, std::vector<std::string>& warnings);

// 把三条相对资产路径挂到 asset_root 上（绝对路径原样保留）。在所有输入
// （默认值 / 配置文件 / --set）都应用完之后调用一次，避免"半解析"的歧义。
void resolve_asset_paths(PipelineConfig& cfg, const std::string& default_root);

// 区间校验 + 后端合法性 + 模型契约警告。返回 false 时 err 指名 key。
bool validate_config(const PipelineConfig& cfg, std::string& err, std::vector<std::string>& warnings);

// 模型文件能不能真被加载：不存在 / 0 字节 / 其实是个 Git LFS 指针。
// 与 validate_config 分开，因为 --dump-config 不需要模型在场；而这些检查只在真要跑
// 流水线时才该拦。报的错带 knob 名，用户才知道改哪一行。
// hint（可选）：权重找不到时，返回一段可直接粘贴的修复建议。
bool check_model_files(const PipelineConfig& cfg, std::string& err,
                     std::string* hint = nullptr);

// 把当前配置写成 flat 点分 key 的 YAML 风格文本（可读、可 grep、与 --set 同构）。
void dump_config(std::ostream& os, const PipelineConfig& cfg);


}  // namespace facer
#endif  // CONFIG_HPP
