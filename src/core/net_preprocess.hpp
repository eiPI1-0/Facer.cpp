#ifndef FACER_NET_PREPROCESS_HPP
#define FACER_NET_PREPROCESS_HPP

#include <cmath>

#include "opencv2/core.hpp"

namespace facer {

// 网络输入契约：一张 0..255 的 u8 图 -> 网络实际吃进去的那个数。
//
//     y[c][x] = (p[c][x] - mean[c]) * inv_std[c]
//
// 这是**逐通道仿射**，也就是 torchvision `transforms.Normalize(mean, std)` 那一族。
// mean/std 写在一起、还是写成 (lo,hi) 端点，只是同一个仿射的两套坐标 —— 这里选前者，
// 因为 model card 与训练代码就是这么写的（insightface 的 (p-127.5)/127.5、torchvision 的
// Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])）：**用户零算术**，逐字抄进来就行。
// 存 inv_std（= 1/std）而不是 std：热路径一次乘法；除法在 config -> engine 那一处做
// （`api.cpp` 的 embedder_preprocess 是唯一转换点，配置里的旋钮仍然叫 std）。
//
// 通道序规则（刻意的，不是历史的）：mean/inv_std 按**模型看到的通道序**写 —— swap_rb=1
// 时 [0]=R，swap_rb=0 时 [0]=B。这样它们与 model card 里的三元组逐字对应，不需要谁再把
// 它反过来。`tests/preprocess.cpp` 断言 blob 的通道 0 确实是 R / B。
//
// 单位永远是 0..255 像素域（我们永远喂 u8）。0..1 单位的三元组（抄 torchvision 却没乘
// 255）几乎必然是单位错：`validate_config` 硬停并指名这条规则。
//
// 为什么它必须可配、而且必须和权重一起理解：这是**模型契约**，改错的代价和权重改错一样
// —— 不崩、不报错、不 NaN，只是所有分数一起失真。实测（同一批三张注册照，只改喂法，
// 见 docs/models.md 的表）：opencv_zoo 的 SFace 在 [0,1] / [-1,1] / [0,2] 下，陌生人两两
// 余弦是 0.90 / 0.87 / 0.93 —— 全部越过任何合理阈值，表现是“谁都认成同一个人”；而
// **每一种约定下 self-match 都是 1.0000**，所以没有任何自测能发现它。同一个文件在
// [0,255] 下才是 0.010 / 0.048 / 0.051，即一个可用的嵌入模型。
//
// 它在 `core/` 而不是 `app/`，也不属于某一个网络：Detector 与 FeatureExtractor 用的是
// 同一个类型（检测器的是 identity()，今天等价于硬编码的“不动像素、不换通道”）。
// 契约要能脱离权重测，就必须能脱离 Net 存在 —— 这是它进 ctest 的前提。
struct NetPreprocess {
    double mean[3]    = {127.5, 127.5, 127.5};
    double inv_std[3] = {1.0 / 127.5, 1.0 / 127.5, 1.0 / 127.5};
    bool swap_rb = true;  // BGR（OpenCV 原生）-> RGB（模型训练时常量）

    // 工厂名描述的是**映射**而不是模型（模型可以换，映射才是契约）。四个里三个是实测过的：
    // imagenet() 就是 torchvision 的三元组 x255 —— 不让用户做这个乘法，也不让文档表里的
    // 数漂成一个没人改的代码常量。按模型挑约定去 docs/models.md#swapping-the-embedder
    // 查表，不要凭感觉。
    static NetPreprocess arcface() { return NetPreprocess{}; }  // (p-127.5)/127.5，默认
    static NetPreprocess raw_pixels() {                          // 归一化烙在图里的导出
        NetPreprocess p;                                         // e.g. opencv_zoo SFace 2021dec
        p.mean[0] = p.mean[1] = p.mean[2] = 0.0;
        p.inv_std[0] = p.inv_std[1] = p.inv_std[2] = 1.0;
        return p;
    }
    static NetPreprocess zero_unit() {                           // [0,1]（SFace 上的错喂法，留作反例）
        NetPreprocess p = raw_pixels();
        p.inv_std[0] = p.inv_std[1] = p.inv_std[2] = 1.0 / 255.0;
        return p;
    }
    // RGB 序：mean 123.675/116.28/103.53，std 58.395/57.12/57.375（= torchvision x255）
    static NetPreprocess imagenet() {
        NetPreprocess p;
        p.mean[0] = 123.675; p.mean[1] = 116.28;  p.mean[2] = 103.53;
        p.inv_std[0] = 1.0 / 58.395; p.inv_std[1] = 1.0 / 57.12; p.inv_std[2] = 1.0 / 57.375;
        return p;
    }
    // 检测器今天的做法：不动像素，也不换通道。
    static NetPreprocess identity() {
        NetPreprocess p = raw_pixels();
        p.swap_rb = false;
        return p;
    }

    // fast path：默认契约走改造前那条式子，不进 apply_preprocess —— 已发布分数逐位不变
    // 且零额外开销，由 tests/preprocess.cpp 穷举 u8 断言。
    bool is_identity() const {
        return !swap_rb && mean[0] == 0.0 && mean[1] == 0.0 && mean[2] == 0.0 &&
               inv_std[0] == 1.0 && inv_std[1] == 1.0 && inv_std[2] == 1.0;
    }
    bool is_arcface() const {
        return swap_rb && mean[0] == 127.5 && mean[1] == 127.5 && mean[2] == 127.5 &&
               inv_std[0] == 1.0 / 127.5 && inv_std[1] == 1.0 / 127.5 &&
               inv_std[2] == 1.0 / 127.5;
    }
    bool valid() const {
        for (int c = 0; c < 3; ++c) {
            if (!(std::isfinite(mean[c]) && std::isfinite(inv_std[c]) && inv_std[c] != 0.0))
                return false;
        }
        return true;
    }
    static bool same(const NetPreprocess& a, const NetPreprocess& b) {
        if (a.swap_rb != b.swap_rb) return false;
        for (int c = 0; c < 3; ++c) {
            if (a.mean[c] != b.mean[c] || a.inv_std[c] != b.inv_std[c]) return false;
        }
        return true;
    }
};

// 按契约就地仿射一个 blob（blobFromImages 的输出：[N,C,H,W]、CV_32F、连续）。
// 逐通道系数 -> 每段平面一次乘法；112x112x3 = 37,632 个 float，实测 <0.05 ms，
// 而一次 embed 是 4.5 ms 量级 —— 非默认约定的代价 <1%，默认约定不进这里（fast path）。
// 不借道 cv::dnn::Image2BlobParams：它 4.11 才有（CI 的发行版 OpenCV 是 4.6），而且它的
// scale/mean 公式顺序在 4.10 与 4.11 之间变过（5.1 实测是 (x-mean)*scale，dnn.hpp 里
// setInputParams 的注释还写着 scale*x-mean）—— 把模型契约架在一个跨版本会变的函数上，
// 正是这个项目最不该做的事。blob 这一步本来就是我们自己的。
void apply_preprocess(cv::Mat& blob, const NetPreprocess& pre);

}  // namespace facer

#endif  // FACER_NET_PREPROCESS_HPP
