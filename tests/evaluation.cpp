// 阈值评测（evaluation）的回归测试 —— 不需要模型，不需要数据。
//
// 为什么值得一个测试文件：这里锁的每一条都是"算错不会报错、只会给出一份看起来正常的
// 阈值表"的东西，而那份表会直接变成线上 recognize.thresh：
//   1. 1:N 的失败是**联合**事件：本人分数够但别人更高，也是"没返回正确身份"。只看
//      边际分布（本人 < t）会把这种失败算成正确。
//   2. gallery 侧的融合规则必须与 CosSimilarity::feature_fusion 一致（每张先归一化、
//      求和、再归一化）。写成"先求均值再归一化"数值等价，但写成"取第一张"就悄悄变了。
//   3. ScoreDist 的 NaN 必须丢弃：一个 NaN 进了阈值表，tail/quantile 全都不可信。
//   4. thresh_for_far 的独立性模型必须与它声称的公式一致（否则"库涨到 20 万人阈值定
//      多少"这一列是编的）。
//   5. one_n_far_from_pair_rate 是启动自检与报告共用的**唯一**算术。它的 n 是对比次数
//      不是库大小（G 还是 G-1 取决于问的是未注册还是已注册探针），算错只会让启动时
//      那句"这个阈值会错接受多少"偏乐观，不会报错。
//      测试里还钉住了它与 LFW 实测行的差距（模型 0.0114 vs 实测 0.0131）——独立性
//      是理想化，同一个注册记录会出现在多个冒充对里。不记这个差，下一个人就会把
//      模型值当成实测值去设阈值。
//   6. AUC 与匹配-FAR 工作点（换 embedder 的唯一正确口径）：它们算错不会报错，只会把
//      "哪个模型好"反过来。两个模型的"FAR=0 所需阈值"在同一语料上能从 0.136 到 0.346，
//      所以在固定阈值下比通过率比的是阈值、不是模型。平手给半分（mid-rank）也在这里钉住。
//   8. EER 扫描：尖峰 bin 会吞掉交叉（旧实现在 LFW 610 身份 run 上把 EER 报成
//      0.0000/0.00000，读起来像零误率），rate 也不能用两 bin 四值平均（偏 2 倍）。
//   7. 报告的 snprintf 缓冲区：128 字节时那条 measurement-resolution 说明被静默砍在半句上，
//      表头与它粘成一行。截断不报错，只会让报告读起来像是输出坏了。

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "app/api.hpp"
#include "app/evaluation.hpp"

// .cpp 里用 using-directive（头文件里绝不）：内核在 `facer::`，见 RFPLAN §6.1。
using namespace facer;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

bool near(double a, double b, double tol = 1e-4) { return std::fabs(a - b) <= tol; }

// 2 维单位向量：角度制。用它造出**已知余弦**的分数，断言就能精确到小数点后几位。
std::vector<float> dir(double deg) {
    const double r = deg * 3.14159265358979312 / 180.0;
    return {static_cast<float>(std::cos(r)), static_cast<float>(std::sin(r))};
}

void check_score_dist() {
    facer::ScoreDist d;
    check(d.count() == 0 && d.tail(0.0) == 0.0, "empty dist: tail()=0 (not a division by zero)");
    check(d.quantile(0.0) > 1.0, "empty dist: quantile()=+2 (unreachable threshold)");

    for (float v : {0.10f, 0.20f, 0.30f, 0.40f, 0.90f}) d.add(v);
    d.add(std::nanf(""));            // 必须被丢掉
    d.add(-3.0f);                    // 越界：clip 到最低 bin，不新增样本
    d.add(3.0f);                     // 越界：clip 到最高 bin
    check(d.count() == 7, "NaN dropped, out-of-range clamped (count stays 7)");

    // P(>= t)：t=0.30 含 0.30/0.40/0.90 + 越界上端 = 4/7
    check(near(d.tail(0.30), 4.0 / 7.0, 1e-9), "tail(0.30) counts the boundary bin (4/7)");
    check(near(d.tail(0.95), 1.0 / 7.0, 1e-9), "tail(0.95) = only the overflow bin (1/7)");
    // 上端溢出 bin 代表"分数 >= 1"：任何高于 1 的阈值仍然应该算上它，否则 tail 会在
    // t=1 处不连续（一个 1.0 分的对不应该因为阈值稍微提高就消失）。
    check(near(d.tail(1.5), 1.0 / 7.0, 1e-9), "scores >= 1 count for any threshold above 1");

    // 分位数单调
    const double q10 = d.quantile(0.10), q50 = d.quantile(0.50);
    check(q10 > q50, "quantile is monotone (q10 > q50)");
    check(near(d.tail(q50), 0.5, 0.001 + 1.0 / 7.0 * 0 + 1e-9) || d.tail(q50) <= 0.5,
          "tail(quantile(q)) <= q by construction");

    facer::ScoreDist big;
    for (int i = 0; i < 1000; ++i) big.add(static_cast<float>(i) / 1000.0f);   // 0 .. 0.999
    check(big.quantile(0.0) >= 0.999 && big.quantile(0.0) <= 1.0005,
          "quantile(0) sits just above the largest sample");

    facer::ScoreDist capped;
    capped.add(1.0f);   // 分数域上端本身有样本：FAR=0 在此不可达
    check(capped.quantile(0.0) > 1.0, "quantile(0) with a sample at the domain edge = unreachable");
}

// AUC 与匹配-FAR 工作点：换 embedder 时唯一不依赖阈值的比较。
// 钉住它们的原因：这两个数一旦算错不会报错，只会把"哪个模型好"的结论反过来；
// 而那个结论现在直接进 docs/models.md 与 embedder 选型。
void check_auc_and_matched_far() {
    // AUC 层：已知集合上的精确值（不是"看起来合理"）。
    facer::ScoreDist g_hi, i_lo;
    for (float v : {0.90f, 0.80f}) g_hi.add(v);
    for (float v : {0.10f, 0.20f}) i_lo.add(v);
    check(near(g_hi.auc(i_lo), 1.0), "AUC = 1 when the two distributions are separated");
    check(near(i_lo.auc(g_hi), 0.0), "AUC = 0 for the same pair read backwards");

    facer::ScoreDist t1, t2;
    t1.add(0.5f); t2.add(0.5f);
    check(near(t1.auc(t2), 0.5), "identical distributions -> AUC 0.5 (ties get half credit)");

    facer::ScoreDist g_mix, i_mix;
    g_mix.add(0.90f); g_mix.add(0.50f);
    i_mix.add(0.50f); i_mix.add(0.10f);
    // (0.9>0.5)+(0.9>0.1)+半(0.5=0.5)+(0.5>0.1) = 3.5 / 4
    check(near(g_mix.auc(i_mix), 0.875), "AUC = 3.5/4 with one tie and one loss");
    check(near(g_mix.auc(i_mix) + i_mix.auc(g_mix), 1.0), "AUC(a,b) + AUC(b,a) = 1 (mid-rank ties)");

    facer::ScoreDist empty;
    check(empty.auc(g_hi) == 0.0 && g_hi.auc(empty) == 0.0, "empty distribution -> AUC 0, no NaN");

    // 报告层：4 个人在 0/40/80/120°，探针偏移 +3°（所以真对都是 cos3=0.9986）。
    // impostor = 12 对，分三堆：3×cos37(0.7986)、3×cos43(0.7314)、2×cos77(0.2249)、
    // 2×cos83(0.1219)、1×cos117、1×cos123。拿它们能钉住三件事：
    //   - 阈值取的是**达到该 FAR 的最宽松**那个（平台下边缘），不是堆的中心；
    //   - 分数并列让细的 FAR 目标不可测：最大那堆是 3 个并列，"12 对里恰好 1 对"根本
    //     不存在（要么 3 对要么 0 对）—— 那不是样本不够，是并列；
    //   - FAR=0 永远不可测。
    std::vector<facer::EvalPerson> ps;
    for (int k = 0; k < 4; ++k) {
        facer::EvalPerson p;
        p.name = "p" + std::to_string(k);
        p.gallery = {dir(40.0 * k)};
        p.probe = {dir(40.0 * k + 3.0)};
        ps.push_back(p);
    }
    const auto rep = facer::evaluate_dataset(ps);
    check(near(rep.auc11, 1.0), "report AUC = 1 when every genuine pair beats every impostor");
    check(rep.impostor11.count() == 12 && rep.genuine11.count() == 4,
          "pair counts for the matched-FAR fixture (12 impostor / 4 genuine)");

    const auto rows = rep.matched_far({0.5, 0.25, 1.0 / 12.0, 0.0});
    check(rows.size() == 4, "matched_far returns one row per target");
    // 0.5 在 (cos43, cos37] 上是个平台（那 6 对），quantile 给平台下边缘 0.2250：
    // 同一 FAR 预算下通过率最高的点，而不是堆中心。
    check(rows[0].reachable && near(rows[0].measured_far, 0.5) && near(rows[0].thresh, 0.2250, 0.0006),
          "FAR1:1=0.5 -> the most permissive threshold meeting it (just above cos77), measured FAR exact");
    check(rep.impostor11.tail(rows[0].thresh - 0.0006) > 0.5,
          "one bin lower and that FAR is already exceeded (the threshold really is the edge)");
    check(near(rows[0].pass_11, 1.0) && near(rows[0].pass_1n, 1.0),
          "pass rates are read at that threshold, not at the model default");
    check(rows[1].reachable && near(rows[1].measured_far, 0.25) && near(rows[1].thresh, 0.7315, 0.0006),
          "FAR1:1=0.25 -> just above cos43, leaving exactly the 3 cos37 pairs");
    check(!rows[2].reachable && !rows[3].reachable,
          "one-pair FAR and FAR=0 are extrapolation here: the top impostor cluster is 3-way tied");

    // 报告里必须带这两块，并且不能因 snprintf 静默截断而碎行（曾实测：128 字节的 buf
    // 把"measurement resolution"那句砍在 "this sample can certify"，表头与它粘成一行）。
    const std::string text = rep.to_text(3);
    check(text.find("AUC (1:1 genuine vs impostor)") != std::string::npos, "report prints the AUC line");
    check(text.find("matched-FAR operating points") != std::string::npos, "report prints the matched-FAR block");
    check(text.find("can certify at n=") != std::string::npos, "resolution line is complete (the 128-byte truncation is gone)");
    size_t longest = 0;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line); ) longest = std::max(longest, line.size());
    check(longest < 256, "no report line reaches the snprintf buffer (silent truncation)");

    // 整份报告必须是可打印文本。曾经的实测 bug：fmt() 把 snprintf 写进一个 12 格的
    // std::string 再整串送出，结尾 NUL 留在中间 —— 人眼看是空白，grep 说输出是二进制
    // 文件，日志采集器读到的是断在列名之前的一行。
    check(text.find('\0') == std::string::npos, "report contains no NUL (snprintf terminator)");
    bool printable = true;
    for (char ch : text) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (ch != '\n' && (u < 0x20 || u == 0x7f)) printable = false;
    }
    check(printable, "every report char is printable (no stray control bytes)");
}

// 扫描网格只有一个定义处。CLI 从前自己写了一遍（app 层 `t += 0.05`、CLI `i * 0.05`），
// 改一边就静默漂移，报告与 CSV 成两套坐标；累加那一版连末点都不是 0.95。
void check_sweep_grid_is_one_place() {
    const auto ts = facer::sweep_thresholds();
    check(ts.size() == 19, "19 scan points");
    check(near(ts.front(), 0.05) && near(ts.back(), 0.95), "grid spans 0.05..0.95");
    bool exact = true;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (!near(ts[i], static_cast<double>(i + 1) * 0.05)) exact = false;
    }
    check(exact, "no accumulated drift: 0.95 is exactly 0.95");

    // 省略 thresholds 的默认调用用的就是这个网格（报告、CSV 同一套坐标）
    facer::EvalPerson a, b;
    a.name = "A"; a.gallery = {dir(0.9)}; a.probe = {dir(0.8)};
    b.name = "B"; b.gallery = {dir(-0.2)}; b.probe = {dir(-0.2)};
    const auto rep = facer::evaluate_dataset({a, b});
    check(rep.rows.size() == ts.size(), "default call scans exactly the shared grid");
    bool same = rep.rows.size() == ts.size();
    for (size_t i = 0; same && i < ts.size(); ++i) if (!near(rep.rows[i].thresh, ts[i])) same = false;
    check(same, "report rows sit on sweep_thresholds(), not on a private grid");
}

// 1:N 的联合事件：本人分数够、但别人更高 —— 1:1 表里"正确接受"，1:N 表里必须记失败。
void check_one_n_is_joint() {
    facer::EvalPerson a, b;
    a.name = "A"; a.gallery = {dir(0.0)};   a.probe = {dir(-10.0)};
    b.name = "B"; b.gallery = {dir(-10.0)}; b.probe = {dir(-10.0)};

    const auto rep = facer::evaluate_dataset({a, b}, {0.98, 0.99});
    check(rep.persons == 2 && rep.gallery_photos == 2 && rep.probe_photos == 2,
          "2 identities x 1 gallery + 1 probe");
    check(rep.genuine11.count() == 2 && rep.impostor11.count() == 2,
          "1:1 pair counts: 2 genuine, 2 impostor");
    check(rep.one_n.size() == 2, "1:N records = one per probe");

    const facer::EvalRow* r98 = nullptr;
    for (const auto& r : rep.rows) if (near(r.thresh, 0.98)) r98 = &r;
    check(r98 != nullptr, "requested threshold present in the table");
    if (!r98) return;
    // 两个 genuine 对 (cos10=0.9848, cos0=1.0) 都 >= 0.98 -> 1:1 全对
    check(near(r98->frr_11, 0.0), "1:1 FRR at 0.98 = 0 (both genuine pairs above)");
    // 但 A 的探针在 fusedB 上拿到 1.0 > 自己的 0.9848 -> 身份没被返回
    check(near(r98->frr_1n, 0.5), "1:N FRR at 0.98 = 1/2 (out-ranked, not below-threshold)");
    check(near(r98->far_1n, 1.0), "1:N FAR at 0.98 = 1 (both probes find an impostor above)");

    const facer::EvalRow* r99 = nullptr;
    for (const auto& r : rep.rows) if (near(r.thresh, 0.99)) r99 = &r;
    if (r99) check(near(r99->far_1n, 0.5), "1:N FAR tightens when the threshold rises (1 -> 1/2)");
}

// 融合规则：两张 ±3° 的照片，融合后应在 0° —— 1:N 的本人分因此是 1.0，
// 而 1:1 的两张各自只有 cos3。两个均值不同就是这个区分。
void check_fusion_rule() {
    facer::EvalPerson a, b;
    a.name = "A"; a.gallery = {dir(-3.0), dir(3.0)}; a.probe = {dir(0.0)};
    b.name = "B"; b.gallery = {dir(90.0)};           b.probe = {dir(90.0)};

    const auto rep = facer::evaluate_dataset({a, b}, {});
    const double c3 = std::cos(3.0 * 3.14159265358979312 / 180.0);
    const double c0 = 1.0;                       // B: probe 90 deg vs own gallery 90 deg
    check(near(rep.genuine1n.mean(), 1.0, 1e-5),
          "fused gallery entry sits at the mean direction (own score 1.0)");
    check(near(rep.genuine11.mean(), (2.0 * c3 + c0) / 3.0, 1e-5),
          "1:1 genuine mean = per-photo cosines, not the fused one");
    check(rep.genuine1n.mean() > rep.genuine11.mean(),
          "fusion is not identity: fused mean > per-photo mean");
}

// 独立性模型：FAR(n,t) = 1-(1-p)^n，反推出的阈值必须满足该式（bin 宽内）。
//
// 这里用**高维随机单位向量**而不是平面角度：真实嵌入的分数分布就是这种“宽而连续”
// 的形状；平面角度会在分数顶端聚成一堆（同一个 bin 里分不出高低），导致“库大 10 倍
// ⇒ 阈值更严”在分箱分辨率下变成等号 —— 那是测试自建的假阳性。
void check_independence_model() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rand_unit = [&](int dim) {
        std::vector<float> v(dim);
        double n2 = 0.0;
        for (auto& x : v) { x = nd(rng); n2 += static_cast<double>(x) * x; }
        const double n = std::sqrt(n2);
        for (auto& x : v) x /= static_cast<float>(n);
        return v;
    };
    std::vector<facer::EvalPerson> people;
    for (int i = 0; i < 60; ++i) {
        facer::EvalPerson p;
        p.name = "p" + std::to_string(i);
        for (int k = 0; k < 2; ++k) p.gallery.push_back(rand_unit(8));
        for (int k = 0; k < 2; ++k) p.probe.push_back(rand_unit(8));
        people.push_back(std::move(p));
    }
    const auto rep = facer::evaluate_dataset(people, {});
    // 120 个探针 × 别人家的 118 张注册照 = 14160 对；自己家的 2 张是 genuine。
    check(rep.persons == 60 && rep.impostor11.count() == 120 * 118,
          "60 identities: impostor pair count exact");
    check(rep.genuine11.count() == 240 && rep.one_n.size() == 120,
          "genuine pair count, one 1:N record per probe");

    const double far = 0.05;
    const double t = rep.thresh_for_far(far, 60);
    const double p_expected = 1.0 - std::pow(1.0 - far, 1.0 / 60.0);
    check(t > -1.0 && t < 2.0, "thresh_for_far returns a usable threshold");
    check(std::fabs(rep.impostor11.tail(t) - p_expected) <= 0.0005 + 1e-9,
          "model inverse agrees with the histogram (within one bin)");
    // 同一个目标 FAR，库大 100 倍 => 阈值必须更严。
    check(rep.thresh_for_far(far, 6000) > rep.thresh_for_far(far, 60),
          "same target FAR, 100x gallery => stricter threshold (the whole point of 1:N)");
    check(rep.thresh_for_far(0.0, 60) > 1.0, "target FAR 0 -> unreachable threshold");

    // 报告不得把“量不出来”当成“量到了”：没有 unreachable / resolution 两行，读者
    // 就会把 FAR=1e-9 那一列当真（和当年把 0.2 当真是一样的错）。14160 个对证不出
    // 6000 人库的 FAR=1e-5，那一行必须是 unreachable。
    const std::string text = rep.to_text(6000);
    check(text.find("unreachable") != std::string::npos,
          "report marks unresolvable thresholds instead of printing a fake number");
    check(text.find("measurement resolution") != std::string::npos,
          "report states the smallest FAR this sample can certify");
}

// 启动自检用的那条算术：单配对率 -> 1:N 率。它是唯一路径（serve/mcp 启动行、/readyz、
// 报告的建议列都走它），而它不在任何模型的保护范围内 —— 算错了没人报错，只会把
// "这个阈值在你的库里会错接受多少"说得比实际乐观。
void check_pair_rate_to_one_n() {
    // 无碰撞：每个配对都没超阈 → 1:N 也是 0（不是"未知"）。
    check(facer::one_n_far_from_pair_rate(0.0, 1000) == 0.0,
          "pair rate 0 -> 1:N rate 0 (exact)");
    // n 是**对比次数**。n=0 就是没有对手；n=1 就是单对本身。
    check(facer::one_n_far_from_pair_rate(0.5, 0) == 0.0, "no comparisons -> FAR 0");
    check(near(facer::one_n_far_from_pair_rate(0.0126, 1), 0.0126),
          "one comparison -> the pair rate itself");
    check(near(facer::one_n_far_from_pair_rate(0.0126, 2), 1.0 - 0.9874 * 0.9874, 1e-9),
          "two comparisons -> the binomial union, not 2p");
    // 两个常见调用点：未注册脸对 G 人的库用 n=G；已注册探针（evaluate 的 far_1n 实测列）
    // 用 n=G-1。LFW 实测行：p=1.2639e-2、610 人库、实测 far_1n=0.99672。
    // LFW 实跑对照（t=0.20、610 人库）：模型 1-(1-1.2639e-2)^609 = 0.9996，实测 0.9967。
    // 两者都说"这个阈值下几乎必错"，但不相等：同一个注册记录会出现在很多个冒充对里，
    // 所以那些"对"并不独立。这是已知偏差，不是 bug：它只在 p 很小时才紧（t=0.45：
    // 模型 0.0114 vs 实测 0.0131）。
    check(near(facer::one_n_far_from_pair_rate(0.012638967, 609), 0.9996, 1e-4),
          "LFW t=0.20 model gives 0.9996 (measured 0.9967: same conclusion, not identical)");
    check(near(facer::one_n_far_from_pair_rate(1.8843037e-05, 609), 0.011410, 1e-5),
          "LFW t=0.45 model gives 0.0114 (measured 0.0131 - the idealization is 13% low)");
    check(facer::one_n_far_from_pair_rate(0.012638967, 610)
              > facer::one_n_far_from_pair_rate(0.012638967, 609),
          "an unenrolled face has one more opponent than an enrolled probe (n=G vs G-1)");
    // 小 p 大 N：递推与独立 Monte-Carlo 抽样一致。
    std::mt19937 rng(4242);
    std::bernoulli_distribution hit(0.002);
    const size_t n = 5000;
    int above = 0, trials = 100000;
    for (int s = 0; s < trials; ++s) {
        bool any = false;
        for (size_t k = 0; k + 1 < n && !any; ++k) any = hit(rng);
        if (any) ++above;
    }
    const double mc = static_cast<double>(above) / trials;
    const double model = facer::one_n_far_from_pair_rate(0.002, n);
    check(std::fabs(mc - model) < 0.004,
          "binomial model matches 1e5 independent draws (MC " + std::to_string(mc) +
          " vs model " + std::to_string(model) + ")");
    // 反向函数是正向的逆：拿 p 算 FAR，再从 FAR 算回 p。
    const double p = 0.0017, far = facer::one_n_far_from_pair_rate(p, 800);
    check(near(facer::pair_rate_for_one_n_far(far, 800), p, 1e-9), "inverse round-trips");
    // FAR 目标 0 不是"阈值拉到无穷"，是无解：返回 -1 而不是 0，否则调用方会把
    // "p=0"当成一个可实现的尾概率去查分位数。
    check(facer::pair_rate_for_one_n_far(0.0, 800) < 0.0, "target FAR 0 -> no solution (-1)");
    check(facer::pair_rate_for_one_n_far(1.0, 800) < 0.0, "target FAR 1 -> no solution (-1)");
    check(facer::one_n_far_from_pair_rate(1.0, 5) == 1.0, "pair rate 1 -> 1:N rate 1");
}

// /readyz 与两个 startup 审计行共用的那组字段。为什么值得锁：库里没有一个跨人配对超过
// 阈值时 est.far_1n 是 0——那不是"测出 0"，是"pairs 个配对里没观察到"。打 0.000000 会
// 被读成"已证明安全"，与把 0.2 当真是同一个错的另一个方向。evaluate 报告里已经打
// `unreachable`，端点不能打 0。
void check_readiness_encoding() {
    ThresholdCheck c;
    c.threshold = 0.45f;
    c.est.gallery = 5; c.est.sampled = 5; c.est.pairs = 10;
    // check_recognize_threshold 的规则：estimable = gallery>=2 && pairs>0，
    // certifiable = estimable && above>0。这里按同一规则手填，锁的是**编码**不是算术。
    c.estimable = true;
    c.far_1n_resolution = 0.72;

    c.est.above = 0; c.est.pair_rate = 0.0; c.est.far_1n = 0.0; c.certifiable = false;
    const std::string none = recognize_audit_fields(c, "thresh");
    check(none.find("\"far_1n_estimate\":null") != std::string::npos,
          "an unobserved tail is null, never 0.000000");
    check(none.find("\"far_1n_estimate\":0") == std::string::npos,
          "no bare zero estimate anywhere in the payload");
    check(none.find("\"far_1n_resolution\":0.720000") != std::string::npos &&
              none.find("\"far_1n_above\":0") != std::string::npos &&
              none.find("\"far_1n_pairs\":10") != std::string::npos,
          "the certifiable floor and the raw counts ride along, so a reader can bound it");
    check(none.find("\"far_1n_certifiable\":false") != std::string::npos,
          "the payload says the estimate is not certifiable");

    c.est.above = 3; c.est.pair_rate = 0.05; c.est.far_1n = 0.4013; c.certifiable = true;
    const std::string some = recognize_audit_fields(c, "recognize_thresh");
    check(some.find("\"far_1n_estimate\":0.401300") != std::string::npos,
          "an observed tail is a number");
    check(some.find("\"far_1n_certifiable\":true") != std::string::npos,
          "and it is labelled certifiable");
    check(some.find("\"recognize_thresh\":0.4500") != std::string::npos &&
              none.find("\"thresh\":0.4500") != std::string::npos,
          "one encoder serves both the nested /readyz key and the flat audit key");

    // 库不足两人：没有配对，分辨率本身也无意义——不能掉出一个假 0.0。
    ThresholdCheck empty;
    check(recognize_audit_fields(empty).find("\"far_1n_resolution\":null") != std::string::npos,
          "no pairs -> resolution is null too");
}

// EER 扫描（1:1）。这个数是文档里被引用最多的一个（"LFW 上 EER≈4.1%"），而它曾经有两种
// 说谎方式，都不报错：
//   * 交叉判定用相邻 bin 交叉相减 -> 一个尖峰 bin（LFW 里跨身份重复照片会造成：几千对落在
//     同一个分数上，FAR 在 0.0005 内掉 0.02）能把交叉整个吞掉，扫描走到头没结果，报告就打印
//     默认初始值 threshold=0.0000 at rate=0.00000 —— 读起来像"零误率"。
//   * rate 取两 bin 的四值平均（等价于硬假定 w=0.5）-> 陡尾巴上把率拉到 2 倍高。
// 下面第二个用例就是那个尖峰形状，锁住"能测到"与"率的数量级"。
void check_eer_scan() {
    // (1) 解析可算的平滑交叉：genuine U[0,1]，impostor U[-1,0.5]
    //     -> frr(t)=t，far(t)=(0.5-t)/1.5，交点 t=0.2、率 0.2。
    {
        ScoreDist g, im;
        for (int i = 0; i < 1000; ++i) g.add(static_cast<float>(i) / 1000.0f);
        for (int i = 0; i < 1000; ++i) im.add(-1.0f + 1.5f * static_cast<float>(i) / 1000.0f);
        const EerPoint e = eer_11(g, im);
        check(e.estimable, "a crossing on smooth distributions is found");
        check(std::fabs(e.thresh - 0.20) < 1e-3, "EER threshold matches the analytic 0.20");
        check(std::fabs(e.rate - 0.20) < 2e-3, "EER rate matches the analytic 0.20");
    }
    // (2) 尖峰：25000 个冒充对落在同一个分数上（FAR 在一个 bin 内 -0.0168）。
    //     旧实现这里 rate=0.02889（真值的 2.1 倍）；另一形状下它整个漏掉，打印 0.0000。
    {
        ScoreDist g, im;
        for (int i = 0; i < 1220; ++i) g.add(0.35f + 0.6f * ((i * 37) % 100) / 100.0f);
        for (int i = 0; i < 17; ++i)   g.add(0.02f + 0.1f * (i % 8) / 8.0f);   // FRR ~1.4%
        for (int i = 0; i < 800000; ++i) im.add(-0.4f + 0.6f * ((i * 31) % 1000) / 1000.0f);
        for (int i = 0; i < 25000; ++i) im.add(0.2126f);                        // 尖峰
        const EerPoint e = eer_11(g, im);
        check(e.estimable, "a spike bin does not swallow the crossing");
        check(std::fabs(e.thresh - 0.2128) < 1e-3, "the spike crossing lands on the spike");
        check(e.rate < 0.020, "rate is not inflated ~2x by averaging across the spike bin");
        check(e.rate > 0.010, "and not collapsed to nothing either");
    }
    // (3) 两个分布**同一个 bin 上都有尖峰**：这就是 LFW 610 身份 run 上把 edgeface_xs 的
    //     EER 报成 0.0000/0.00000 的形状。重复照片在 LFW 里同时喂两个尖峰 —— 同一张图挂在两个
    //     身份下 -> 冒充对分数≈同一个值；同一身份的两张相同照 -> 真对也堆在同一个分数上。
    //     此时 FAR 在一个 bin 内从 0.029 掉到 0、FRR 从 0.020 跳到 0.035：交叉整个落在这一格里，
    //     旧的"相邻 bin 交叉相减"两个因子同时为正 -> 判定认为没交叉，扫描一路走到顶，
    //     报告打印默认初始值。同一个 bin 自己的 D 必然变号，所以这里必须测到 ~0.30。
    {
        ScoreDist g, im;
        for (int i = 0; i < 965; ++i)  g.add(0.4f + 0.6f * ((i * 37) % 100) / 100.0f);
        for (int i = 0; i < 20; ++i)   g.add(-0.2f + 0.25f * (i % 10) / 10.0f);
        for (int i = 0; i < 15; ++i)   g.add(0.3000f);                    // 真对尖峰
        for (int i = 0; i < 1000000; ++i) im.add(-0.4f + 0.4f * ((i * 31) % 1000) / 1000.0f);
        for (int i = 0; i < 30000; ++i) im.add(0.3000f);                  // 冒充对尖峰：同一次跨越
        const EerPoint e = eer_11(g, im);
        check(e.estimable, "a crossing inside a double-spike bin is still found");
        check(std::fabs(e.thresh - 0.30) < 2e-3, "and lands on the spike, not at 0");
        check(e.rate > 0.0 && e.rate < 0.06, "with a rate on the crossing, not an unmeasured 0");
    }
    // (3) 空分布：没有交叉可报，字段必须说"没测出来"，两个 0 不能冒充结果。
    {
        ScoreDist g, im;
        g.add(0.5f);
        check(!eer_11(g, im).estimable, "an empty impostor set is not estimable");
        check(!eer_11(ScoreDist{}, im).estimable, "an empty genuine set is not estimable");
        EvalReport rep;
        const std::string txt = rep.to_text(2);
        check(txt.find("threshold=0.0000") == std::string::npos,
              "the report never prints an unmeasured EER as 0.0000");
        check(txt.find("no crossing of FAR/FRR") != std::string::npos,
              "and it says so in words instead");
    }
}

// LFW pair 协议的纯函数部分（解析、切 fold、算率）。为什么锁：pair 协议是实现错了
// 不会报错的那类东西——fold 边界切错、同/跨身份判定反了、文件名拼错导致大面积"没有特征"，
// 每一种都会产出一份看着正常、但与任何公开结果不可比的准确率表。
void check_pair_protocol() {
    // (1) 索引式 pairs.txt：3 字段同身份、4 字段跨身份，索引补零到 4 位。
    {
        const std::string text =
            "10\t300\n"
            "Abel_Pacheco\t1\t4\n"
            "Akhmed_Zakayev\t1\t3\n"
            "Albert_Brooks\t2\tAlbert_Rudy\t3\n"   // 真实排版：name idx name idx
            "\n# comment\n"
            "this line is garbage\n";
        size_t skipped = 0;
        const auto pairs = parse_lfw_pairs(text, &skipped);
        check(pairs.size() == 3, "header, blank, comment and garbage lines are not pairs");
        check(skipped == 1, "the unparsable line is counted, not dropped in silence");
        check(pairs[0].same && pairs[0].a == "Abel_Pacheco/Abel_Pacheco_0001.jpg" &&
                  pairs[0].b == "Abel_Pacheco/Abel_Pacheco_0004.jpg",
              "same-identity pair: index -> 4-digit filename under the identity dir");
        check(!pairs[2].same && pairs[2].a == "Albert_Brooks/Albert_Brooks_0002.jpg" &&
                  pairs[2].b == "Albert_Rudy/Albert_Rudy_0003.jpg",
              "four fields are name idx name idx (the real pairs.txt order), and the pair "
              "is an impostor pair");
        size_t f = 0, pfc = 0;
        check(parse_lfw_pairs_header(text, f, pfc) && f == 10 && pfc == 300,
              "the header declares folds and pairs-per-class");
        check(!parse_lfw_pairs_header("Abel_Pacheco 1 4\n", f, pfc),
              "a file whose first line is data has no header");
    }
    // (2) 标签式（lfw-test.txt 风格）：身份从扁平文件名反推。
    {
        const auto pairs = parse_lfw_pairs("1 Aaron_Eckhart_0001.jpg Aaron_Eckhart_0002.jpg\n"
                                          "0 Aaron_Eckhart_0001.jpg Aaron_Guiel_0001.jpg\n");
        check(pairs.size() == 2 && pairs[0].same && !pairs[1].same,
              "label-style files map 1/0 to same/different");
        check(pairs[1].b == "Aaron_Guiel/Aaron_Guiel_0001.jpg",
              "the identity directory is derived from the flat filename");
    }
    // (2b) 标签在**末尾**且字段是相对路径（lfw_test_pair.txt 的排版）。这一支与
    //      "标签在开头"那支只差字段顺序：写反了会把跨身份对当同身份对，准确率反过来且不报错。
    {
        const auto pairs = parse_lfw_pairs(
            "Abel_Pacheco/Abel_Pacheco_0001.jpg Abel_Pacheco/Abel_Pacheco_0004.jpg 1\n"
            "Abel_Pacheco/Abel_Pacheco_0001.jpg Akhmed_Zakayev/Akhmed_Zakayev_0001.jpg 0\n");
        check(pairs.size() == 2 && pairs[0].same && !pairs[1].same,
              "a trailing 0/1 label is read as the label, not as an index");
        check(pairs[1].a == "Abel_Pacheco/Abel_Pacheco_0001.jpg" &&
                  pairs[1].b == "Akhmed_Zakayev/Akhmed_Zakayev_0001.jpg",
              "path-shaped fields keep their own directory instead of a guessed one");
    }
    // (3) fold 是顺序分块；文件比声明的长时尾部并进最后一 fold，一对都不能丢。
    {
        std::vector<PairSpec> pairs(14);
        for (auto& p : pairs) p.same = true;
        const auto folds = split_folds(pairs, 2, 3);   // 每 fold 2*3=6 对
        check(folds.size() == 2 && folds[0].size() == 6, "two folds of six pairs");
        size_t total = 0;
        for (const auto& fo : folds) total += fo.size();
        check(total == pairs.size(), "no pair is silently dropped at the fold edges");
        check(split_folds(pairs, 0, 0).size() == 1, "no header -> one fold");
    }
    // (4) 率与通过率：两个 fold，阈值 0.5。
    //     fold1: genuine {0.9,0.8,0.2}, impostor {0.1,0.4} -> FAR .5, FRR 1/3, acc (2+3)/5=1.0? 见下
    //     手算：genuine>=0.5 -> 0.9,0.8 (2 对正确); impostor<0.5 -> 0.1,0.4 (2 对正确) -> acc 4/5=0.8
    //     fold2: genuine {0.6}, impostor {0.7} -> FAR 1, FRR 0, acc (1+0)/2 = 0.5
    {
        auto sc = [](double v) { ScoredPair p; p.a = {1.0f, 0.0f}; p.b = {1.0f, 0.0f};
                                // 用两个共线但按 v 缩放的向量不好造 cosine，改用直接构造：
                                p.a = {static_cast<float>(v), 1.0f};
                                p.b = {1.0f, 0.0f};
                                return p; };
        std::vector<std::vector<ScoredPair>> folds(2);
        folds[0] = {{true,  {}}, {}};   // 占位，下面重填
        folds[0].clear();
        for (double v : {0.9, 0.8, 0.2}) { ScoredPair p = sc(v); p.same = true;  folds[0].push_back(p); }
        for (double v : {0.1, 0.4})      { ScoredPair p = sc(v); p.same = false; folds[0].push_back(p); }
        { ScoredPair p = sc(0.6); p.same = true;  folds[1].push_back(p); }
        { ScoredPair p = sc(0.7); p.same = false; folds[1].push_back(p); }
        // cos((v,1),(1,0)) = v/sqrt(v^2+1)：0.9->0.667, 0.8->0.625, 0.2->0.196,
        //                    0.1->0.0995, 0.4->0.371, 0.6->0.514, 0.7->0.573
        const PairReport rep = evaluate_pairs(folds, {0.5});
        check(rep.pair_count() == 7, "every pair carries a score (3+2 in fold 1, 1+1 in fold 2)");
        const std::string txt = rep.to_text();
        check(txt.find("folds=2") != std::string::npos, "the report says how many folds it averaged");
        check(txt.find("1:1 statements") != std::string::npos,
              "and says out loud that these are 1:1 rates, not a 1:N bound");
        // 手算：fold1 FAR 0、FRR 1/3、acc 4/5=0.80；fold2 FAR 1、FRR 0、acc 1/2=0.50
        //  -> mean FAR 0.5000, FRR 0.1667, acc 0.6500, 样本 std(acc)=0.2121
        check(txt.find("0.5000") != std::string::npos, "mean FAR at 0.5 = 0.5000");
        check(txt.find("0.1667") != std::string::npos, "mean FRR at 0.5 = 0.1667");
        check(txt.find("0.6500") != std::string::npos, "mean accuracy at 0.5 = 0.6500");
        check(txt.find("0.2121") != std::string::npos,
              "and the fold-to-fold spread is the sample std, not zero when n=2");
    }
    // (5) 缺特征的一对：计入 skipped_pairs，不进任何分布。
    {
        std::vector<std::vector<ScoredPair>> folds(1);
        ScoredPair ok;  ok.same = true;  ok.a = {1.0f, 0.0f}; ok.b = {1.0f, 0.0f};
        ScoredPair bad; bad.same = false; bad.a = {};          bad.b = {1.0f, 0.0f};
        ScoredPair dim; dim.same = false; dim.a = {1.0f};      dim.b = {1.0f, 2.0f};
        folds[0] = {ok, bad, dim};
        const PairReport rep = evaluate_pairs(folds, {0.5});
        check(rep.skipped_pairs == 2, "empty or mismatched features are counted as skipped pairs");
        check(rep.pooled.impostor_n == 0, "and never enter the impostor distribution");
    }
}

}  // namespace

int main() {
    std::printf("ScoreDist\n");
    check_score_dist();
    std::printf("AUC / matched-FAR (the model comparison that does not use a threshold)\n");
    check_auc_and_matched_far();
    check_sweep_grid_is_one_place();
    std::printf("1:N is a joint event\n");
    check_one_n_is_joint();
    std::printf("gallery fusion rule\n");
    check_fusion_rule();
    std::printf("independence model for 1:N\n");
    check_independence_model();
    std::printf("pair rate -> 1:N rate (the startup self-check's arithmetic)\n");
    check_pair_rate_to_one_n();
    std::printf("readiness / startup fields (never a bare 0 for an unmeasured tail)\n");
    check_readiness_encoding();

    std::printf("EER scan (a spike bin must not swallow the crossing, nor print 0.0000)\n");
    check_eer_scan();

    std::printf("LFW pair protocol (parse / folds / rates - wrong here means an incomparable table)\n");
    check_pair_protocol();

    std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "ok", g_failures);
    return g_failures ? 1 : 0;
}
