#ifndef FACERECOGNITION_EVALUATION_HPP
#define FACERECOGNITION_EVALUATION_HPP

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// 阈值评测：把 recognize.thresh 从"一个看着合理的默认值"变成"量出来的数"。
//
// 这里只有**纯统计**：输入是已经算好的特征（unit-norm），输出是分数分布与阈值表。
// 没有模型、没有 IO、没有网络，所以能在 ctest 里用手造数据精确断言。数据集读取与
// 推理循环在 cli.cpp 的 evaluate 外壳里 —— 它必须走生产同款预处理（letterbox +
// 对齐 + 同一个模型），否则量出来的阈值不适用于线上。
//
// 为什么必须区分两种语义（这是本文件存在的核心理由）：
//   1:1 = /v1/compare：拿两张图的特征比一次。
//   1:N = /v1/identify：拿查询特征对**整个 gallery 取最大值**。
// 同一个阈值下 1:N 的误接受率远高于 1:1 —— 每个探针都要和 N 个人比一次，最大值
// 自然比单次更靠近噪声尾部。默认阈值当年是在 2 人 gallery 上定的，所以它的危险
// 不是"偏松"，而是**不会随 gallery 变大而自动收紧**。
// ---------------------------------------------------------------------------

namespace facer {

// 分数分布：[-1,1] 上的等宽直方图。一次评测会产出百万级分数对；排序要 O(n log n)
// 加 8 字节/对的内存，而直方图内存固定（4001 个计数器 = 32 KB），阈值分辨率
// 0.0005 —— 远细于模型本身的噪声，也细到能区分"0.42 与 0.45"这种真实差别。
class ScoreDist {
public:
    static constexpr int kBins = 4000;   // bin 宽 = 2/kBins = 0.0005

    void add(float score);

    size_t count() const { return n_; }
    double mean() const { return n_ ? static_cast<double>(sum_) / n_ : 0.0; }

    // P(score >= t)。按 bin **下边界**计入，所以对尾部概率是略微高估（保守方向：
    // 由它反推的阈值只会比真值更严，不会放行更多请求）。空分布返回 0。
    double tail(double t) const;

    // 最小 t 使 P(score >= t) <= q。q=0.001 就是"99.9% 分位数"。精度一个 bin。
    // 注意 q 小于分箱分辨率（1/count）时，返回的是**超过所有实测样本**的边界：
    // 它满足不等式，但那个 FAR 并未被测出。调用方必须用 tail(t)==0 识别这种情形
    // （报告里写成 unreachable），否则会把外推当成测量。空分布返回 +2。
    double quantile(double q) const;

    // AUC = P(本分布的一个样本 > other 的一个样本) + 0.5·P(相等)。
    //
    // 为什么要有它：换 embedder 时唯一不依赖阈值的比较就是这个数 —— 每个模型的分数
    // 尺度不同（实测：同一语料上"FAR1:1 刚好为 0 的阈值"从 0.136 到 0.346 都有），所以
    // 在固定阈值（例如线上那个 0.45）下比通过率，比的是"阈值有没有跟着换"，不是模型。
    // AUC 只问"随机一对真对 与 随机一个冒充对，谁更高"，尺度无关。
    //
    // 直接由两个直方图算：O(kBins)，不留每对分数（百万级对不必驻内存）。代价是分箱
    // 粒度 —— 同一 bin 内按 0.5 记（mid-rank 惯例），误差 <= 一个 bin 宽 = 0.0005，
    // 远小于模型自身噪声。this = 真对分布，other = 冒充分布。
    double auc(const ScoreDist& other) const;

private:
    static int bin_of(double x);
    std::vector<unsigned long long> h_;   // kBins+1 个（两端溢出各归一个 bin）
    size_t n_ = 0;
    long double sum_ = 0;
};

// 一个人的划分：gallery = 注册侧（融合成一条 gallery 记录的照片），
// probe = 留出侧（**从不**参与注册的照片）。特征已由调用方归一化。
struct EvalPerson {
    std::string name;
    std::vector<std::vector<float>> gallery;
    std::vector<std::vector<float>> probe;
};

// 等误率点（1:1 语义）。D(t) = FRR1:1(t) - FAR1:1(t)，取 0.0005 bin 网格上第一次变号，
// FAR 与 FRR 在**同一个** t* 上插值 —— 两 bin 四值平均等价于硬假定 w=0.5，陡尾巴上会把
// rate 拉到 2 倍高（合成尖峰对照：旧式 0.02889 vs 真值 0.01374）。
// 交叉判定必须用同一个 bin 自己的 D：跨身份重复照片会在一个分数上堆几千对，FAR 在一个 bin
// 内掉 0.02，相邻 bin 交叉相减的两个因子会同时翻回同号，交叉整个被吞掉（LFW 610 身份 run
// 上就是这样把 EER 报成默认的 0.0000/0.00000，读起来像零误率）。
// estimable=false 只表示"网格上没找到交叉"，报告必须明写，不能打印 0.0000。
struct EerPoint {
    double thresh = 0.0;
    double rate = 0.0;
    bool estimable = false;
};
EerPoint eer_11(const ScoreDist& genuine, const ScoreDist& impostor);

// 一行阈值扫描结果。
struct EvalRow {
    double thresh;
    double far_11;   // 1:1 误接受率：非同一人的对 >= t
    double frr_11;   // 1:1 误拒绝率：同一人的对 < t
    double far_1n;   // 1:N 误接受率：探针在**别人**里取到的最大值 >= t
    double frr_1n;   // 1:N 误拒绝率：正确身份没被返回（自己分数 < t，或自己不是第一名）
};

struct EvalReport {
    size_t persons = 0;
    size_t gallery_photos = 0;
    size_t probe_photos = 0;

    ScoreDist genuine11;    // 同一人的 (probe, gallery 照片) 对
    ScoreDist impostor11;   // 不同人的 (probe, gallery 照片) 对
    ScoreDist genuine1n;    // probe 与自己融合记录的分
    ScoreDist max1n;        // probe 在别人融合记录里的最大值

    // 每个探针的 (自己的分, 别人的最大值)：1:N 的 far/frr 必须按**联合**事件算，
    // 只看边际分布会把"自己分数够但别人更高"这种错当成正确。
    std::vector<std::pair<float, float>> one_n;

    double eer_thresh = 0.0;   // 等误率点（FAR == FRR），1:1 语义
    double eer_rate = 0.0;
    // 交叉点是否在 0.0005 的 bin 网格上真被找到。false 时上面两个数是"没测出来"，不是
    // "零误率"：报告必须明写（旧实现把 LFW 610 身份 run 的 EER 报成 0.0000/0.00000）。
    bool eer_estimable = false;
    // 交叉点是否真的在 0.0005 的 bin 网格上被找到。false 时上面两个数是"没测出来"，
    // 不是"零误率"：报告必须明说。旧实现在 LFW 610 身份 run 上把 edgeface_xs 的 EER
    // 报成 threshold=0.0000 at rate=0.00000，读起来像完美模型，而网格上 FAR/FRR 在
    // 0.20-0.25 之间明明交叉（FAR 0.028->0.008，FRR 0.019->0.022）。
    double auc11 = 0.0;        // genuine11 vs impostor11：尺度无关的模型比较

    std::vector<EvalRow> rows;

    // 一个"匹配 FAR 的工作点"：先按**冒充分布**定出达到 target_far 的阈值，再看真对在
    // 那个阈值上能过多少。这才是跨模型的比较口径 —— 两边花同一个误接受预算，比的是
    // 通过率；固定阈值下比的是阈值合不合那个模型的噪声尺度（换 embedder 不换阈值，
    // 结论会反：实测 edgeface_xs 在 t=0.45 上过 0.727，在它自己的 FAR=5e-3 点上过 0.955）。
    struct MatchedFarRow {
        double target_far;     // 要求的 1:1 误接受率
        double thresh;         // impostor11.quantile(target_far)；> 1 表示不可达
        double measured_far;   // 该阈值下实测 FAR1:1（分箱取整，只会更严不会更松）
        double pass_11;        // 1 - FRR1:1
        double pass_1n;        // 1 - FRR1:N，按**联合**事件算（与 rows 同一条规则）
        bool   reachable;      // 该 FAR 是否被样本量支持（false = 纯外推，不是测量）
    };
    // 阈值由冒充分布定、通过率由真对分布定，两者都来自本报告，不另开数据通路。
    std::vector<MatchedFarRow> matched_far(const std::vector<double>& target_fars) const;

    // 独立性模型下，1:N（gallery 规模 n）达到 target FAR 所需的阈值：
    //   FAR(n, t) = 1 - (1 - p(t))^n,  p(t) = 单对误接受率
    // 用于回答"我的库从 200 人涨到 20 万人时阈值该定多少"。实测 far_1n 会同时给出，
    // 两者对不上就说明存在独立性之外的因素（例如 LFW 里同名不同人/同一人不同名）。
    double thresh_for_far(double target_far, size_t gallery_n) const;

    // 报告默认扫描的匹配-FAR 目标：与"threshold for a target FAR"那一节同一组点（同一个
    // to_text 里两份表共用传入的目标），免得读的人对不上号。
    static constexpr double kMatchedFarTargets[4] = {1e-2, 1e-3, 1e-4, 1e-5};

    // 人读表格（含模型阈值建议列）。gallery_n 用于表头与 1:N 实测列的语义说明。
    std::string to_text(size_t gallery_n) const;
    // 同一张表，换一组 FAR 目标（`evaluate --matched-far=1e-2,5e-3,1e-3`）。跨模型配阈值必须
    // 在**同一个实测 p** 上比，而默认那组点在小语料上常常只有最高一档可测。
    std::string to_text(size_t gallery_n, const std::vector<double>& far_targets) const;
    // 机器读（运维拿去选点）。
    std::string to_csv(size_t gallery_n) const;
};

// 由**单对比**误接受率 p 推"n 次独立对比里至少一次误接受"的概率：1-(1-p)^n。
// 不是预测而是算术：单对误接受率 1.26% 时，向 610 人取最大值是 1-0.9874^609 = 99.7%。
//
// n 是**对比次数**，不是库大小 —— 这两个约定在不同调用点相差 1，必须各自明说（否则
// 注释里写 n、代码里传 n-1，就是这里以前的情形）：
//   - 未注册的脸进了 G 人的库：它对全部 G 条记录取最大值 -> n = G（启动自检的问题）；
//   - 已注册探针的 1:N（evaluate 的 far_1n 实测列）：自己那条不算对手 -> n = G-1。
double one_n_far_from_pair_rate(double pair_rate, size_t comparisons);

// 反向：要"n 次对比里至少一次误接受"的概率不超过 target，单对比尾概率必须 <= 此值。
// target=0 返回 -1：没有任何有限阈值能做到 FAR 精确为 0（那不是"阈值很大"，是无解）。
double pair_rate_for_one_n_far(double target_far, size_t comparisons);

// 主入口：特征 -> 报告。gallery 侧融合 = 均值再归一化（与 CosSimilarity::feature_fusion
// 同一条规则），点积即相似度 —— 与生产一致：identify 走 CosSimilarity（库侧已
// unit-norm），compare 走显式双归一化 cosine。
// 报告的默认扫描网格（0.05..0.95，步长 0.05）。它曾在两处各写一遍：这里用
// `t += 0.05`（累加会漂，末点 0.95000000000000004），CLI 用 `i * 0.05`（不漂）。改一边
// 另一边就静默漂移，报告与 CSV 成两套坐标 —— 所以只在这里定义，用乘法。
std::vector<double> sweep_thresholds();

// thresholds 为空时用内置扫描点（sweep_thresholds()）。
EvalReport evaluate_dataset(const std::vector<EvalPerson>& people,
                            const std::vector<double>& thresholds = {});

// ---------------------------------------------------------------------------
// LFW 官方 pair 协议（1:1）。为什么值得存在：本仓库其它评测都是"按身份自己留出照片"，
// 而论文里的 LFW 准确率用的是这个协议；没有它，README/docs 里的 LFW 数字永远是转引，
// 换 embedder 时也没有能与公开结果对照的口径。
// 报告自己会把它的边界写在数字旁边：pair 协议是 **1:1** 陈述，不能用来定 1:N 阈值
// （同一个 0.45 在 1:1 上看着"安全"，在 610 人库里能错接受几乎每个人）。
// ---------------------------------------------------------------------------

// 一对图片 + 标签。a/b 是相对数据集根的路径，如 "Aaron_Eckhart/Aaron_Eckhart_0001.jpg"。
struct PairSpec {
    bool same = false;
    std::string a;
    std::string b;
};

// 解析 pairs.txt。接受三种常见排版（一个函数，避免两个 shell 各写一份）：
//   NameA imgA imgB          同身份
//   NameA NameB imgA imgB    跨身份
//   0|1 imgA imgB            标签式（lfw-test.txt / lfw_test_pair.txt）
// 首行 "10 300"（两个纯数字）声明 fold 数与每 fold 每类对数。解析不了的行跳过并计数。
// 首行 "<folds> <pairs-per-identity-per-fold>"（如 "10 300"）。没有这样一行时返回 false，
// 调用方按"整份当一个 fold"处理，并把这件事说出来——静默按 1 折算会让 fold 均值/方差都不可比。
bool parse_lfw_pairs_header(const std::string& text, size_t& folds, size_t& per_fold_per_class);

std::vector<PairSpec> parse_lfw_pairs(const std::string& text, size_t* skipped = nullptr);

// pairs.txt 里 fold 是**顺序分块**的（每 fold 先同身份再跨身份，各 per_fold_per_class 对）。
// declared_folds==0 时整份当一个 fold。
std::vector<std::vector<PairSpec>> split_folds(const std::vector<PairSpec>& pairs,
                                               size_t declared_folds,
                                               size_t per_fold_per_class);

// 一对的**原始**特征（与 EvalPerson 同一风格：评测层不碰模型，也不假设调用方已经归一化
// —— 与 evaluate_dataset 一样的立场）。分数在层内算：两侧各 L2 归一化后取点积，即 cosine，
// 与 /v1/compare 的契约同一。空特征或维度不一致 = 这一对没有分数，计入 skipped_pairs。
struct ScoredPair {
    bool same = false;
    std::vector<float> a;
    std::vector<float> b;
};

struct PairFoldStats {
    ScoreDist genuine, impostor;
    EerPoint eer;
    double auc = 0.0;
    size_t genuine_n = 0, impostor_n = 0;
};

struct PairReport {
    std::vector<PairFoldStats> folds;
    PairFoldStats pooled;          // 全部 fold 合并：AUC/EER 在这里算（样本最多）
    size_t skipped_pairs = 0;      // 图片读不到 / 检不到脸 / 对齐失败
    std::vector<double> thresholds;

    size_t pair_count() const { return pooled.genuine_n + pooled.impostor_n; }
    // 跨 fold 的 mean ± std（论文口径）+ pooled 的 AUC/EER + 一条"这是 1:1"的提醒。
    std::string to_text() const;
};

PairReport evaluate_pairs(const std::vector<std::vector<ScoredPair>>& folds,
                          const std::vector<double>& thresholds = {});

}  // namespace facer

#endif  // FACERECOGNITION_EVALUATION_HPP
