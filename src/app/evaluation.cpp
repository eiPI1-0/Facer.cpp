#include "app/evaluation.hpp"
#include <string>
#include <cctype>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <iomanip>
#include <sstream>

namespace facer {

// ---------------------------------------------------------------------------
// ScoreDist
// ---------------------------------------------------------------------------

int ScoreDist::bin_of(double x) {
    // 两端溢出各自归到一个边界 bin：评测里不该因为一个越界值丢样本，也不该
    // 因为浮点误差把 1.0000001 当成新 bin。
    if (!(x > -1.0)) return 0;        // 含 NaN -> bin 0（最低），不会污染高分尾部
    if (x >= 1.0) return kBins;
    const int i = static_cast<int>(std::floor((x + 1.0) * 0.5 * kBins));
    return std::min(i, kBins);
}

void ScoreDist::add(float score) {
    if (h_.empty()) h_.assign(kBins + 1, 0ULL);
    if (!(score == score)) return;    // NaN 直接丢：它进任何阈值表都是静默污染
    ++h_[bin_of(score)];
    ++n_;
    sum_ += score;
}

double ScoreDist::tail(double t) const {
    if (!n_ || h_.empty()) return 0.0;
    const int b = bin_of(t);
    unsigned long long ge = 0;
    for (int i = b; i <= kBins; ++i) ge += h_[i];
    return static_cast<double>(ge) / static_cast<double>(n_);
}

double ScoreDist::quantile(double q) const {
    if (!n_ || h_.empty()) return 2.0;
    const long double want = static_cast<long double>(q) * n_;
    unsigned long long ge = 0;
    for (int i = kBins; i >= 0; --i) {
        // 找到最小的 bin 下标 i 使 S_i = sum_{j>=i} h_j <= q*n；阈值取该 bin 的下边界。
        if (static_cast<long double>(ge + h_[i]) > want) {
            if (i == kBins) return 2.0;   // 最高 bin 本身就超预算：没有可达阈值
            return -1.0 + static_cast<double>(i + 1) * (2.0 / kBins);
        }
        ge += h_[i];
    }
    return -1.0;   // q >= 1：全分布都满足
}

double ScoreDist::auc(const ScoreDist& other) const {
    if (!n_ || !other.n_ || h_.empty() || other.h_.empty()) return 0.0;
    // bin 0 = 最低分。扫到 bin i 时 below = other 在 i 以下的样本数，所以
    // h_[i]·(below + 0.5·other.h_[i]) 就是“本分布落在 i 的样本”赢（+平手半分）的对数。
    long double below = 0.0, wins = 0.0;
    for (int i = 0; i <= kBins; ++i) {
        wins += static_cast<long double>(h_[i]) * (below + 0.5L * static_cast<long double>(other.h_[i]));
        below += static_cast<long double>(other.h_[i]);
    }
    return static_cast<double>(wins / (static_cast<long double>(n_) * static_cast<long double>(other.n_)));
}

// ---------------------------------------------------------------------------
// 评测
// ---------------------------------------------------------------------------

namespace {

// 与 CosSimilarity::feature_fusion 同一条规则：每张先归一化，求和，再归一化。
// （均值与求和只差一个正系数，归一化后等价 —— 但写成求和是为了和引擎一模一样，
// 免得将来 fusion 改了加权、这里还按均值算。）
std::vector<float> fuse(const std::vector<std::vector<float>>& photos) {
    if (photos.empty() || photos[0].empty()) return {};
    std::vector<float> acc(photos[0].size(), 0.0f);
    for (const auto& f : photos) {
        if (f.size() != acc.size()) continue;    // 维度不齐：跳过，不静默截断
        double n = 0.0;
        for (float v : f) n += static_cast<double>(v) * v;
        n = std::sqrt(n);
        if (!(n > 0.0)) continue;
        for (size_t i = 0; i < acc.size(); ++i) acc[i] += f[i] / static_cast<float>(n);
    }
    double n = 0.0;
    for (float v : acc) n += static_cast<double>(v) * v;
    n = std::sqrt(n);
    if (!(n > 0.0)) return {};
    for (float& v : acc) v /= static_cast<float>(n);
    return acc;
}

// 特征已在外部归一化过（评测外壳按此约定），所以这里只保证一次归一化成立：
// 模型原始输出的范数约 15，不归一化点积就不是相似度。
std::vector<float> unit(std::vector<float> f) {
    double n = 0.0;
    for (float v : f) n += static_cast<double>(v) * v;
    n = std::sqrt(n);
    if (!(n > 0.0)) return f;
    for (float& v : f) v /= static_cast<float>(n);
    return f;
}

double dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return s;
}

}  // namespace

double one_n_far_from_pair_rate(double pair_rate, size_t comparisons) {
    if (comparisons == 0 || pair_rate <= 0.0) return 0.0;   // 没有对手 -> 不可能误接受
    if (pair_rate >= 1.0) return 1.0;
    return 1.0 - std::pow(1.0 - pair_rate, static_cast<double>(comparisons));
}

double pair_rate_for_one_n_far(double target_far, size_t comparisons) {
    if (comparisons == 0) return 0.0;
    if (target_far <= 0.0 || target_far >= 1.0) return -1.0;   // FAR 0 / FAR 1：无解，不是"阈值很大"
    return 1.0 - std::pow(1.0 - target_far, 1.0 / static_cast<double>(comparisons));
}

double EvalReport::thresh_for_far(double target_far, size_t gallery_n) const {
    const double p = pair_rate_for_one_n_far(target_far, gallery_n);
    if (p < 0.0) return 2.0;
    return impostor11.quantile(p);
}

std::vector<EvalReport::MatchedFarRow>
EvalReport::matched_far(const std::vector<double>& target_fars) const {
    std::vector<MatchedFarRow> out;
    out.reserve(target_fars.size());
    for (const double q : target_fars) {
        MatchedFarRow r;
        r.target_far   = q;
        r.thresh       = impostor11.quantile(q);
        r.measured_far = impostor11.tail(r.thresh);
        // “达到这个 FAR 的阈值”必须把至少一个实测冒充对挡在它之上，否则那个 FAR 是
        // 外推而不是测量（与报告里 unreachable 同一条定义）。FAR=0 永远不可测。
        r.reachable    = r.thresh <= 1.0 && r.measured_far > 0.0;
        r.pass_11      = genuine11.tail(r.thresh);
        // 1:N 的通过是**联合**事件：自己得分 >= t 且自己不是被别人压过的（与 rows 里
        // frr_1n 同一条规则，只是取补集）。
        size_t ok = 0;
        for (const auto& p : one_n) {
            if (static_cast<double>(p.first) >= r.thresh && p.first > p.second) ++ok;
        }
        r.pass_1n = one_n.empty() ? 0.0 : static_cast<double>(ok) / static_cast<double>(one_n.size());
        out.push_back(r);
    }
    return out;
}

// 见 evaluation.hpp 的注释：这个扫描的两个坑都有实测反例，别"简化"回一次交叉相减。
EerPoint eer_11(const ScoreDist& genuine, const ScoreDist& impostor) {
    EerPoint out;
    if (!genuine.count() || !impostor.count()) return out;
    double prev_d = 0.0, prev_t = -1.0, prev_far = 0.0, prev_frr = 0.0;
    for (int b = 0; b <= ScoreDist::kBins; ++b) {
        const double t = -1.0 + static_cast<double>(b) * (2.0 / ScoreDist::kBins);
        const double far = impostor.tail(t);
        const double frr = 1.0 - genuine.tail(t);
        const double d = frr - far;
        if (b > 0 && (d == 0.0 || d * prev_d < 0.0)) {
            // FAR 与 FRR 共用一个 t*：rate 才是"交叉处的率"。
            const double w = (prev_d == d) ? 0.0 : prev_d / (prev_d - d);
            out.thresh = prev_t + w * (t - prev_t);
            out.rate = 0.5 * ((prev_far + w * (far - prev_far)) +
                              (prev_frr + w * (frr - prev_frr)));
            out.estimable = true;
            return out;
        }
        prev_d = d, prev_t = t, prev_far = far, prev_frr = frr;
    }
    return out;
}

EvalReport evaluate_dataset(const std::vector<EvalPerson>& people,
                            const std::vector<double>& thresholds) {
    EvalReport rep;

    // 先归一化所有特征，再按人数分组保留索引（跳过没有可用照片的人，否则
    // "别人的最大值"会因为空 gallery 记录而假性偏低）。
    std::vector<const EvalPerson*> ps;
    for (const auto& p : people) {
        if (p.gallery.empty() || p.probe.empty()) continue;
        ps.push_back(&p);
    }
    rep.persons = ps.size();
    for (const auto* p : ps) {
        rep.gallery_photos += p->gallery.size();
        rep.probe_photos += p->probe.size();
    }
    if (ps.empty()) return rep;

    std::vector<std::vector<float>> fused(ps.size());
    std::vector<std::vector<std::vector<float>>> gallery(ps.size()), probe(ps.size());
    for (size_t i = 0; i < ps.size(); ++i) {
        for (const auto& f : ps[i]->gallery) gallery[i].push_back(unit(f));
        for (const auto& f : ps[i]->probe) probe[i].push_back(unit(f));
        fused[i] = fuse(ps[i]->gallery);
    }

    // 1:1：探针 vs 注册侧的每一张照片（同一人 = genuine，不同人 = impostor）。
    // 1:N：探针 vs 融合后的记录；自己的分与"别人的最大值"必须成对记下来。
    for (size_t i = 0; i < ps.size(); ++i) {
        for (const auto& q : probe[i]) {
            double own = fused[i].empty() ? -2.0 : dot(q, fused[i]);
            double best_other = -2.0;
            for (size_t j = 0; j < ps.size(); ++j) {
                if (j == i) continue;
                const double s = dot(q, fused[j]);
                if (s > best_other) best_other = s;
                for (const auto& g : gallery[j]) rep.impostor11.add(static_cast<float>(dot(q, g)));
            }
            for (const auto& g : gallery[i]) rep.genuine11.add(static_cast<float>(dot(q, g)));
            if (own > -2.0) rep.genuine1n.add(static_cast<float>(own));
            if (best_other > -2.0) rep.max1n.add(static_cast<float>(best_other));
            rep.one_n.emplace_back(static_cast<float>(own), static_cast<float>(best_other));
        }
    }

    const EerPoint eer = eer_11(rep.genuine11, rep.impostor11);
    rep.eer_thresh = eer.thresh;
    rep.eer_rate = eer.rate;
    rep.eer_estimable = eer.estimable;

    rep.auc11 = rep.genuine11.auc(rep.impostor11);

    std::vector<double> ts = thresholds.empty() ? sweep_thresholds() : thresholds;
    for (double t : ts) {
        EvalRow r;
        r.thresh = t;
        r.far_11 = rep.impostor11.tail(t);
        r.frr_11 = 1.0 - rep.genuine11.tail(t);
        size_t fa = 0, fr = 0;
        for (const auto& p : rep.one_n) {
            if (p.second >= t) ++fa;                                   // 别人被当成本人
            if (p.first < t || p.first <= p.second) ++fr;              // 本人没被返回
        }
        const double n = rep.one_n.empty() ? 1.0 : static_cast<double>(rep.one_n.size());
        r.far_1n = static_cast<double>(fa) / n;
        r.frr_1n = static_cast<double>(fr) / n;
        rep.rows.push_back(r);
    }
    return rep;
}

// 默认那组 FAR 目标（1e-2..1e-5）够"我的库能不能用这个阈值"这类问题；跨模型**配对**
// 阈值时要按同一个实测 p 比，而小型语料上往往只有 1e-2 一档可测，所以中间要点可以换。
std::vector<double> sweep_thresholds() {
    std::vector<double> ts;
    ts.reserve(19);
    for (int i = 1; i <= 19; ++i) ts.push_back(i * 0.05);   // 累加会漂，乘法不漂
    return ts;
}

std::string EvalReport::to_text(size_t gallery_n) const {
    return to_text(gallery_n, std::vector<double>(kMatchedFarTargets, kMatchedFarTargets + 4));
}

std::string EvalReport::to_text(size_t gallery_n, const std::vector<double>& far_targets) const {
    std::ostringstream o;
    o << "identities=" << persons << "  gallery_photos=" << gallery_photos
      << "  probe_photos=" << probe_photos << "  gallery_size(1:N)=" << gallery_n << "\n";
    // 256 不是宽裕：snprintf **静默截断**，128 时下面那条 measurement-resolution 说明被
    // 砍在 "this sample can certify" 处、连同结尾换行一起丢，表格与它粘成一行（实测）。
    // 加行前先数一遍字节，或者用 ostringstream。
    char buf[256];
    std::snprintf(buf, sizeof buf, "genuine 1:1  mean=%.4f  n=%zu\n",
                  genuine11.mean(), genuine11.count());
    o << buf;
    std::snprintf(buf, sizeof buf, "impostor 1:1 mean=%.4f  n=%zu\n",
                  impostor11.mean(), impostor11.count());
    o << buf;
    std::snprintf(buf, sizeof buf, "genuine 1:N  mean=%.4f  n=%zu\n",
                  genuine1n.mean(), genuine1n.count());
    o << buf;
    std::snprintf(buf, sizeof buf, "max-other 1:N mean=%.4f  n=%zu\n",
                  max1n.mean(), max1n.count());
    o << buf;
    // 交叉没找到就明写没找到。这里曾经是默认初始化的 0.0000/0.00000，那是本文件里
    // 最容易被误读的一行：它看起来像"该模型零误率"。
    if (eer_estimable) {
        std::snprintf(buf, sizeof buf, "EER (1:1): threshold=%.4f at rate=%.5f\n\n",
                      eer_thresh, eer_rate);
    } else {
        std::snprintf(buf, sizeof buf,
                      "EER (1:1): no crossing of FAR/FRR on the %.4f bin grid - no number "
                      "reported (not: zero error rate)\n\n", 2.0 / ScoreDist::kBins);
    }
    o << buf;

    // 尺度无关的那一行：它只问"随机一对真对能不能赢过随机一个冒充对"，所以与每个
    // 模型的分数尺度无关。写在这里而不是只写在文档里：下一句就是阈值表，而
    // 阈值表不能拿来做跨模型比较（阈值合的是当前模型的噪声尺度）。
    std::snprintf(buf, sizeof buf,
                  "\nAUC (1:1 genuine vs impostor) = %.4f   [scale-free: the comparison that"
                  " does not depend on the threshold]\n\n", auc11);
    o << buf;

    // 匹配-FAR 工作点：阈值由**冒充分布**定，通过率由**真对分布**读。两边花同一个误接受
    // 预算，比的是通过率——这才是跨模型的那张表。固定阈值下比出的排序，很大一部分是
    // "阈值有没有跟着换"（实测：edgeface_xs 在 t=0.45 只过 0.727，在自己 FAR=5e-3 点上过 0.955）。
    o << "matched-FAR operating points (the threshold is set by the impostor tail at the target\n"
         "FAR; both pass rates are then read at that same threshold; pass = 1 - FRR, 1:N is the\n"
         "joint event, same rule as the table below):\n";
    std::snprintf(buf, sizeof buf,
                  "target FAR1:1   thresh   measured FAR1:1    pass 1:1    pass 1:N   indep FAR1:N(n=%zu)\n",
                  gallery_n);
    o << buf;
    for (const auto& m : matched_far(far_targets)) {
        if (!m.reachable) {
            std::snprintf(buf, sizeof buf, "%13.1e   unreachable%12s%12s%12s%12s%16s\n",
                          m.target_far, "", "", "", "", "");
            o << buf;
            continue;
        }
        std::snprintf(buf, sizeof buf, "%13.1e   %6.4f   %13.6f   %10.4f   %10.4f   %14.3e\n",
                      m.target_far, m.thresh, m.measured_far, m.pass_11, m.pass_1n,
                      one_n_far_from_pair_rate(m.measured_far, gallery_n));
        o << buf;
    }
    // 与下面那一节同一个分辨下限：一个冒充对 = 1/n 的尾概率，更小的目标分不出。
    const double one_pair = impostor11.count() ? 1.0 / static_cast<double>(impostor11.count()) : 0.0;
    std::snprintf(buf, sizeof buf,
                  "a target below one impostor pair (%.3e of the 1:1 tail, %zu pairs) is"
                  " extrapolation, not measurement: those rows print unreachable.\n\n",
                  one_pair, impostor11.count());
    o << buf;

    o << "thresh   FAR1:1     FRR1:1     FAR1:N     FRR1:N\n";
    for (const auto& r : rows) {
        std::snprintf(buf, sizeof buf, "%5.2f   %-9.6f %-9.6f %-9.6f %-9.6f\n",
                      r.thresh, r.far_11, r.frr_11, r.far_1n, r.frr_1n);
        o << buf;
    }

    o << "\nthreshold for a target FAR, 1:1 (measured pairs) and 1:N (independence model,"
         " n = gallery size):\n";
    // “这个样本量能量到多小的 FAR”必须一并输出。两层限制：
    //   pair 层：一个误接受对 = 1/n_pairs，更小的尾概率分不出。
    //   1:N 层：gallery 规模 n 把 pair 层分辨率放大 ~n 倍（N 个对里只要有 1 个中就
    //   算误接受），所以 n 越大，可证的 FAR 越高。不写这两行，表格会假装支持 FAR=1e-9。
    const double resolution = impostor11.count() ? 1.0 / static_cast<double>(impostor11.count()) : 0.0;
    const double certifiable = one_n_far_from_pair_rate(resolution, gallery_n);
    std::snprintf(buf, sizeof buf,
                  "measurement resolution: one impostor pair = %.3e of the 1:1 tail "
                  "(%zu pairs); the smallest 1:N FAR this sample can certify at n=%zu is %.3e\n",
                  resolution, impostor11.count(), gallery_n, certifiable);
    o << buf;
    // 一个阈值如果没有任何实测对超出它，那它背后的 FAR 是**外推**而不是测量：
    // 宁可写 unreachable，也不要给一个看起来精确到 1e-4 的数。
    auto fmt = [this](double t) {
        if (t > 1.0 || impostor11.tail(t) == 0.0) return std::string("unreachable ");
        // snprintf 的返回值是"写了几格"，不是"缓冲区多大"。按缓冲区长度取字符串会把结尾
        // 那个 NUL 一起送进报告：人眼看是空白，grep 说输出是二进制文件，日志采集器只会
        // 看到一行断在列名之前。取返回值，再补齐到与 "unreachable " 同宽。
        char b[16];
        const int n = std::snprintf(b, sizeof b, "%.4f", t);
        std::string s(b, n > 0 ? static_cast<size_t>(n) : 0);
        s.resize(12, ' ');
        return s;
    };
    for (const double far : far_targets) {
        o << "  FAR=" << std::scientific << far << std::defaultfloat
          << "  1:1 t=" << fmt(impostor11.quantile(far))
          << "  1:N(n=" << gallery_n << ") t=" << fmt(thresh_for_far(far, gallery_n));
        if (certifiable > 0.0 && far < certifiable) o << "   <- below what this sample can certify";
        o << "\n";
    }
    return o.str();
}

std::string EvalReport::to_csv(size_t gallery_n) const {
    std::ostringstream o;
    o << std::setprecision(8);
    o << "gallery_size,thresh,far_1_1,frr_1_1,far_1_n,frr_1_n\n";
    for (const auto& r : rows) {
        o << gallery_n << ',' << r.thresh << ',' << r.far_11 << ',' << r.frr_11 << ','
          << r.far_1n << ',' << r.frr_1n << '\n';
    }
    return o.str();
}

// ---- LFW 官方 pair 协议 ----------------------------------------------------
// 解析、切 fold、算率都是纯函数：把 pair 协议实现错（fold 边界、同/跨身份判定、文件名
// 拼法）不会报错，只会给出一份看起来正常、但与任何公开结果不可比的准确率表。

namespace {

bool all_digits(const std::string& t) {
    if (t.empty()) return false;
    for (char ch : t)
        if (ch < '0' || ch > '9') return false;
    return true;
}

bool looks_like_image(const std::string& t) {
    const size_t dot = t.find_last_of('.');
    if (dot == std::string::npos || dot + 1 >= t.size()) return false;
    std::string ext = t.substr(dot + 1);
    for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp";
}

// "Aaron_Eckhart_0001.jpg" -> "Aaron_Eckhart"（标签式排版里从文件名反推身份目录）。
std::string identity_of_flat(const std::string& file) {
    const size_t slash = file.find_last_of('/');
    std::string base = (slash == std::string::npos) ? file : file.substr(slash + 1);
    const size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    const size_t us = base.find_last_of('_');
    if (us != std::string::npos && all_digits(base.substr(us + 1))) base = base.substr(0, us);
    return base;
}

// "Abel_Pacheco/Abel_Pacheco_0001.jpg" -> ("Abel_Pacheco", "Abel_Pacheco_0001.jpg")。
// 已经是"目录/文件"形式的字段原样规范化即可，不要再去反推身份目录：反推会丢掉
// 数据集自己的目录名（有些打包里目录名与文件名前缀不一致）。
std::string identity_root(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return (slash == std::string::npos) ? std::string() : path.substr(0, slash);
}
std::string flat_name(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

std::string pad4(const std::string& idx) {
    return std::string(4 - std::min<size_t>(4, idx.size()), '0') + idx;
}

// 一对的 cosine；没有分数（空特征 / 维度不一致 / 非有限值）返回 kNoScore。
// 哨兵而不是 optional：调用点三处，且"没分数"在统计层只是一个计数。
constexpr double kNoScore = std::numeric_limits<double>::quiet_NaN();

double pair_cosine(const ScoredPair& p) {
    if (p.a.empty() || p.b.empty() || p.a.size() != p.b.size()) return kNoScore;
    const std::vector<float> ua = unit(p.a), ub = unit(p.b);
    const double s = dot(ua, ub);
    return std::isfinite(s) ? s : kNoScore;
}

}  // namespace

bool parse_lfw_pairs_header(const std::string& text, size_t& folds, size_t& per_fold_per_class) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream tk(line);
        std::vector<std::string> f;
        for (std::string w; tk >> w;) f.push_back(w);
        if (f.empty() || f[0][0] == '#') continue;
        if (f.size() == 2 && all_digits(f[0]) && all_digits(f[1])) {
            folds = std::stoul(f[0]);
            per_fold_per_class = std::stoul(f[1]);
            return true;
        }
        return false;  // 第一条非空行不是两个数字：这份文件没有头
    }
    return false;
}

std::vector<PairSpec> parse_lfw_pairs(const std::string& text, size_t* skipped) {
    std::vector<PairSpec> out;
    size_t bad = 0;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream tk(line);
        std::vector<std::string> f;
        for (std::string w; tk >> w;) f.push_back(w);
        if (f.empty() || f[0][0] == '#') continue;
        if (f.size() == 2 && all_digits(f[0]) && all_digits(f[1])) continue;  // 头行

        PairSpec p;
        if (f.size() == 3 && (f[0] == "0" || f[0] == "1") &&
            looks_like_image(f[1]) && looks_like_image(f[2])) {
            // 标签式：`1 Aaron_Eckhart_0001.jpg Aaron_Eckhart_0002.jpg`
            p.same = (f[0] == "1");
            p.a = identity_of_flat(f[1]) + "/" + f[1];
            p.b = identity_of_flat(f[2]) + "/" + f[2];
        } else if (f.size() == 3 && all_digits(f[1]) && all_digits(f[2])) {
            // 索引式同身份（pairs.txt）：`Abel_Pacheco 1 4`
            p.same = true;
            p.a = f[0] + "/" + f[0] + "_" + pad4(f[1]) + ".jpg";
            p.b = f[0] + "/" + f[0] + "_" + pad4(f[2]) + ".jpg";
        } else if (f.size() == 4 && all_digits(f[1]) && all_digits(f[3])) {
            // 索引式跨身份（pairs.txt 的真实排版）：`Abdel_Madi_Shabneh 1 Dean_Barker 1`
            // 即 name idx name idx，**不是** name name idx idx。这两个顺序写反不会报错，
            // 只会把每一对跨身份对都读成"读不懂"（本文件 3000 对里正好一半是这种），
            // 报告于是只剩同身份对：impostor 分布空、FAR 无定义、准确率=1.0。
            p.same = false;
            p.a = f[0] + "/" + f[0] + "_" + pad4(f[1]) + ".jpg";
            p.b = f[2] + "/" + f[2] + "_" + pad4(f[3]) + ".jpg";
        } else if (f.size() == 3 && (f[2] == "0" || f[2] == "1") &&
                   looks_like_image(f[0]) && looks_like_image(f[1])) {
            // 标签在**末尾**、且字段本身就是相对路径：`a/b.jpg a/c.jpg 1`
            // （lfw_test_pair.txt 的排版）。与标签在开头那支的区别只有字段顺序，
            // 判定顺序写错就会把跨身份对当同身份对 —— 报告的准确率反过来且不报错，
            // 所以这一支只在"首尾两个字段都像图片、最后一个字段是 0/1"时才走。
            p.same = (f[2] == "1");
            p.a = identity_root(f[0]) + "/" + flat_name(f[0]);
            p.b = identity_root(f[1]) + "/" + flat_name(f[1]);
        } else if (f.size() == 3 && looks_like_image(f[1]) && looks_like_image(f[2])) {
            // 文件名式同身份：`Name a.jpg b.jpg`
            p.same = true;
            p.a = f[0] + "/" + f[1];
            p.b = f[0] + "/" + f[2];
        } else {
            ++bad;
            continue;
        }
        out.push_back(std::move(p));
    }
    if (skipped) *skipped = bad;
    return out;
}

std::vector<std::vector<PairSpec>> split_folds(const std::vector<PairSpec>& pairs,
                                               size_t declared_folds,
                                               size_t per_fold_per_class) {
    std::vector<std::vector<PairSpec>> folds;
    if (pairs.empty()) return folds;
    if (declared_folds == 0 || per_fold_per_class == 0) {
        folds.push_back(pairs);
        return folds;
    }
    const size_t per_fold = 2 * per_fold_per_class;  // 每 fold：先同身份，后跨身份
    for (size_t k = 0; k < declared_folds; ++k) {
        const size_t beg = k * per_fold;
        if (beg >= pairs.size()) break;
        const size_t end = std::min(pairs.size(), beg + per_fold);
        folds.emplace_back(pairs.begin() + beg, pairs.begin() + end);
    }
    // 文件比声明的长时，尾部那些对不能凭空消失：并进最后一个 fold，
    // 否则报告里的对数比文件里少，而读者无从知道少了多少。
    size_t used = 0;
    for (const auto& fo : folds) used += fo.size();
    if (used < pairs.size() && !folds.empty())
        folds.back().insert(folds.back().end(), pairs.begin() + used, pairs.end());
    return folds;
}

PairReport evaluate_pairs(const std::vector<std::vector<ScoredPair>>& folds,
                          const std::vector<double>& thresholds) {
    PairReport rep;
    rep.thresholds = thresholds.empty() ? sweep_thresholds() : thresholds;
    for (const auto& fold : folds) {
        PairFoldStats st;
        for (const auto& pr : fold) {
            const double s = pair_cosine(pr);
            if (std::isnan(s)) { ++rep.skipped_pairs; continue; }
            (pr.same ? st.genuine : st.impostor).add(static_cast<float>(s));
            ++(pr.same ? st.genuine_n : st.impostor_n);
        }
        st.eer = eer_11(st.genuine, st.impostor);
        st.auc = st.genuine.auc(st.impostor);
        rep.folds.push_back(std::move(st));
    }
    // pooled：把所有 fold 的分数合在一起算 AUC/EER。per-fold 的 600 对算出的 EER 抖动很
    // 大（±0.01 量级），跨 fold 合并后才是可以引用的那个数。
    for (const auto& fold : folds)
        for (const auto& pr : fold) {
            const double s = pair_cosine(pr);
            if (std::isnan(s)) continue;  // 已在上面计过 skipped_pairs
            (pr.same ? rep.pooled.genuine : rep.pooled.impostor).add(static_cast<float>(s));
            ++(pr.same ? rep.pooled.genuine_n : rep.pooled.impostor_n);
        }
    rep.pooled.eer = eer_11(rep.pooled.genuine, rep.pooled.impostor);
    rep.pooled.auc = rep.pooled.genuine.auc(rep.pooled.impostor);
    return rep;
}

// 一个 fold 在阈值 t 上的 1:1 通过率：同身份分数 >= t、跨身份分数 < t，两边都算对。
static double fold_accuracy(const PairFoldStats& st, double t) {
    const size_t n = st.genuine_n + st.impostor_n;
    if (!n) return 0.0;
    const double ok = st.genuine.tail(t) * static_cast<double>(st.genuine_n) +
                      (1.0 - st.impostor.tail(t)) * static_cast<double>(st.impostor_n);
    return ok / static_cast<double>(n);
}

std::string PairReport::to_text() const {
    std::ostringstream o;
    char buf[160];

    std::snprintf(buf, sizeof buf,
                  "LFW pair protocol (1:1)  folds=%zu  pairs=%zu (genuine=%zu, impostor=%zu)\n",
                  folds.size(), pair_count(), pooled.genuine_n, pooled.impostor_n);
    o << buf;
    if (skipped_pairs) {
        std::snprintf(buf, sizeof buf, "skipped pairs (unreadable image / no face / align failed): %zu\n",
                      skipped_pairs);
        o << buf;
    }
    o << "\nthreshold   FAR 1:1        FRR 1:1        accuracy 1:1   (mean over folds, +/- std)\n";
    for (double t : thresholds) {
        double sf = 0.0, sr = 0.0, sa = 0.0, sf2 = 0.0, sr2 = 0.0, sa2 = 0.0;
        size_t m = 0;
        for (const auto& st : folds) {
            if (!st.genuine_n || !st.impostor_n) continue;
            const double far = st.impostor.tail(t);
            const double frr = 1.0 - st.genuine.tail(t);
            const double acc = fold_accuracy(st, t);
            sf += far; sr += frr; sa += acc;
            sf2 += far * far; sr2 += frr * frr; sa2 += acc * acc;
            ++m;
        }
        if (!m) continue;
        const double n = static_cast<double>(m);
        // std 用样本方差（n-1）；n==1 时 std=0，明写出来比"看起来很像 0"更诚实。
        const auto sdev = [&](double sum, double sum2) {
            const double var = (m > 1) ? (sum2 - sum * sum / n) / (n - 1.0) : 0.0;
            return var > 0.0 ? std::sqrt(var) : 0.0;
        };
        std::snprintf(buf, sizeof buf,
                      "  %.3f   %.4f +/-%.4f   %.4f +/-%.4f   %.4f +/-%.4f\n",
                      t, sf / n, sdev(sf, sf2), sr / n, sdev(sr, sr2), sa / n, sdev(sa, sa2));
        o << buf;
    }

    // pooled：合并后的分布上算 AUC 与 EER（per-fold 的 600 对抖动太大，不能单独引用）
    o << "\npooled over all folds:\n";
    std::snprintf(buf, sizeof buf, "  AUC (1:1): %.4f\n", pooled.auc);
    o << buf;
    if (pooled.eer.estimable) {
        std::snprintf(buf, sizeof buf, "  EER (1:1): threshold=%.4f at rate=%.5f\n",
                      pooled.eer.thresh, pooled.eer.rate);
    } else {
        std::snprintf(buf, sizeof buf,
                      "  EER (1:1): no crossing of FAR/FRR on the %.4f bin grid - no number "
                      "reported (not: zero error rate)\n", 2.0 / ScoreDist::kBins);
    }
    o << buf;

    o << "\nfold-by-fold EER / AUC:";
    for (size_t k = 0; k < folds.size(); ++k) {
        if (k % 4 == 0) o << "\n";
        if (folds[k].eer.estimable) {
            std::snprintf(buf, sizeof buf, "  f%zu: EER %.4f @ %.4f  AUC %.4f", k + 1,
                          folds[k].eer.rate, folds[k].eer.thresh, folds[k].auc);
        } else {
            std::snprintf(buf, sizeof buf, "  f%zu: EER n/a  AUC %.4f", k + 1, folds[k].auc);
        }
        o << buf;
    }
    o << "\n\n";

    // 这条提醒是本项目的核心告诫，放在数字旁边而不是文档里：pair 协议是 1:1，
    // 用它定 1:N 阈值会把"每对 1.3% 误接受"读成安全，而 610 人库上那是几乎人人被误接受。
    o << "NOTE: pair-protocol rates are 1:1 statements. They do NOT bound the 1:N false-accept\n"
         "      rate of recognize.thresh; see docs/evaluation.md (1:N is a joint event).\n";
    return o.str();
}

}  // namespace facer
