// ctest target `backend_tokens` —— dnn.backend 的词表，以及"这个 OpenCV 构建没有它就必须大声
// 失败"这条契约。不需要模型权重，也不需要那个后端存在：本机（OpenCV 5.1.0）恰好没有 Vulkan，
// 所以第 4 组断言在这里是真的在跑抛错路径。
//
// 为什么值得一个 target：一个设了不生效的后端本来就**无声**（OpenCV 5.1 对缺失的 backend 只打
// 一行 CV_LOG_WARNING，然后继续在 CPU 上跑 —— 实测：OPENCL 与 CPU 的特征逐位相同），而
// `getAvailableTargets` 的回答是构建期事实，写死在代码里迟早说谎。第 3 组断言钉的就是
// "我们的判断来自 OpenCV，不是来自一张手抄的表"。

#include "app/api.hpp"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

using namespace facer;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << std::endl;
        ++failures;
    }
}

// OpenCV 自己对某个 backend 提供的 target（绕过我们的封装，直接问库）。
bool offered_by_opencv(cv::dnn::Backend backend, cv::dnn::Target target) {
    try {
        const auto targets = cv::dnn::getAvailableTargets(backend);
        return std::find(targets.begin(), targets.end(), target) != targets.end();
    } catch (const cv::Exception&) {
        return false;
    }
}

}  // namespace

int main() {
    // ---- 1. 词表：加一个后端要在这里被看见，漏掉就在 CI 上失败 ----
    const std::vector<std::string> expected = {"cpu", "cuda", "openvino", "npu", "opencl", "opencl_fp16", "vulkan"};
    const auto& names = dnn_backend_names();
    check(names == expected,
          "the token table is exactly cpu, cuda, openvino, npu, opencl, opencl_fp16, vulkan (got " +
          std::to_string(names.size()) + " entries)");
    for (const auto& name : expected) {
        check(dnn_backend_known(name), name + " is a known token");
    }
    check(!dnn_backend_known("vukan"), "a typo is not a known token");
    check(!dnn_backend_known("CPU"), "tokens are case sensitive (one spelling, not two)");
    check(!dnn_backend_known(""), "the empty string is not a known token");
    check(dnn_backend_name_list() == "cpu, cuda, openvino, npu, opencl, opencl_fp16, vulkan",
          "the human-readable list matches the table (it is what --dump-config and the error say)");

    // ---- 2. token -> (backend, target) 必须是 engine.hpp 里的那个预设 ----
    struct Expect { const char* name; DNNConfig cfg; };
    const Expect expectations[] = {
        {"cpu",         DNNConfig::cpu()},
        {"opencl",      DNNConfig::opencl()},
        {"opencl_fp16", DNNConfig::opencl_fp16()},
        {"vulkan",      DNNConfig::vulkan()},
        {"cuda",        DNNConfig::cuda()},
        {"openvino",    DNNConfig::openvino()},
        {"npu",         DNNConfig::npu()},
    };
    for (const auto& e : expectations) {
        if (!dnn_backend_supported(e.name)) continue;   // 本构建没编进去：第 4 组负责那条路径
        const DNNConfig got = dnn_config_from_name(e.name);
        check(got.backend == e.cfg.backend && got.target == e.cfg.target,
              std::string(e.name) + " maps to the DNNConfig preset, not to a look-alike pair");
    }
    // OpenCL 是 OPENCV backend 的 target，VKCOM 是独立 backend —— 这两条如果被"顺手统一"掉，
    // 后面所有 --with-vulkan 的构建都会得到错误的 (backend,target) 组合。
    check(DNNConfig::opencl().backend == cv::dnn::DNN_BACKEND_OPENCV &&
          DNNConfig::opencl().target == cv::dnn::DNN_TARGET_OPENCL,
          "opencl = OPENCV backend + OPENCL target (ocl4dnn), not a separate backend");
    check(DNNConfig::vulkan().backend == cv::dnn::DNN_BACKEND_VKCOM &&
          DNNConfig::vulkan().target == cv::dnn::DNN_TARGET_VULKAN,
          "vulkan = VKCOM backend + VULKAN target");
    // openvino 是 backend + CPU，不是某个奇设各的设备：OpenCV 5.1.0 把头文件里那一行写为
    // "supported targets: CPU, OPENCL, OPENCL_FP16"，4.13 的同一行加上 MYRIAD / HDDL / NPU。
    // 以前 openvino 这个 token 去问 MYRIAD（NCS2 USB 棒），在没有插棒的构建上永远不可用。
    check(DNNConfig::openvino().backend == cv::dnn::DNN_BACKEND_INFERENCE_ENGINE &&
          DNNConfig::openvino().target == cv::dnn::DNN_TARGET_CPU,
          "openvino = INFERENCE_ENGINE backend + CPU target, not a device-specific one");
    // npu 与 openvino 同一个 backend、不同设备：一行词表，不是一个新概念。
    check(DNNConfig::npu().backend == cv::dnn::DNN_BACKEND_INFERENCE_ENGINE &&
          DNNConfig::npu().target == cv::dnn::DNN_TARGET_NPU,
          "npu = INFERENCE_ENGINE backend + NPU target (OpenVINO 2024+ plugin)");

    // ---- 3. 支持与否必须来自 OpenCV 的回答，而不是硬编码 ----
    for (const auto& e : expectations) {
        check(dnn_backend_supported(e.name) == offered_by_opencv(e.cfg.backend, e.cfg.target),
              std::string(e.name) + ": our support check agrees with cv::dnn::getAvailableTargets");
    }
    // cpu 在任何构建里都可用；把它拦下是"闸门写反"最典型的形状。
    check(dnn_backend_supported("cpu"), "cpu is always supported");
    check(dnn_backend_supported("vulkan") == offered_by_opencv(cv::dnn::DNN_BACKEND_VKCOM,
                                                              cv::dnn::DNN_TARGET_VULKAN),
          "vulkan is judged by the build, not by a hardcoded list (this machine: " +
          std::string(offered_by_opencv(cv::dnn::DNN_BACKEND_VKCOM, cv::dnn::DNN_TARGET_VULKAN)
                          ? "has it" : "no Vulkan") +
          ")");

    // ---- 4. 拒绝消息里的建议只能推荐真能用的 ----
    // 把刚被拒的那两个再列一遍是自相矛盾（全表拄进错误消息就是这么来的）。
    // 按整词比，不按子串：opencl 是 opencl_fp16 的前缀。
    {
        std::vector<std::string> offered;
        std::string cur;
        for (const char c : dnn_supported_name_list()) {
            if (c == ',') { offered.push_back(cur); cur.clear(); }
            else if (c != ' ') cur += c;
        }
        if (!cur.empty()) offered.push_back(cur);
        check(std::find(offered.begin(), offered.end(), "cpu") != offered.end(),
              "cpu is always offered");
        check(offered.size() <= names.size(), "the offered list is a subset of the token table");
        for (const auto& name : names) {
            const bool listed = std::find(offered.begin(), offered.end(), name) != offered.end();
            check(listed == dnn_backend_supported(name),
                  std::string("the offered list agrees with the support check about ") + name);
        }
    }

    // ---- 5. 不可用 = 抛（带可粘贴的原因），不能"降级到 CPU 继续跑" ----
    if (!dnn_backend_supported("vulkan")) {
        bool threw = false;
        try {
            (void)dnn_config_from_name("vulkan");
        } catch (const cv::Exception&) {
            threw = true;
        }
        check(threw, "an unavailable backend throws instead of quietly running on CPU");
    } else {
        const DNNConfig got = dnn_config_from_name("vulkan");
        check(got.target == cv::dnn::DNN_TARGET_VULKAN,
              "on a Vulkan-enabled OpenCV the token must resolve, not be refused");
    }
    bool unknown_threw = false;
    try {
        (void)dnn_config_from_name("tpu");
    } catch (const cv::Exception&) {
        unknown_threw = true;
    }
    check(unknown_threw, "an unknown token throws too (validate_config catches it first; this is the net)");

    // ---- 6. 5.x 的图引擎忽略 backend/target：这条实测结论要能被问到 ----
    check(dnn_target_honoured() == (CV_VERSION_MAJOR < 5),
          "dnn_target_honoured() is false on OpenCV 5.x (measured: the 5.1.0 graph engine ignores "
          "targets; OPENCL gave bit-identical features and identical latency)");
    check(!dnn_target_honoured() || dnn_backend_supported("cpu"),
          "on a build that honours targets, cpu is still a valid choice");

    if (failures == 0) {
        std::cout << "backend_tokens: all checks passed (OpenCV " << CV_VERSION << ")" << std::endl;
        return 0;
    }
    std::cout << "backend_tokens: " << failures << " check(s) failed" << std::endl;
    return 1;
}
