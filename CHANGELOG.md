# Changelog

Notable changes to this repository. The format follows
[Keep a Changelog](https://keepachangelog.com/); this project uses release tags rather
than a strict versioning scheme.

## Unreleased

### Fixed

- **英文 README 里三处记硬了的数已经量过并更正**：代码量 `8.7k` 行 / `55` 文件 → 实测 **9.9k** 行 / **56**
  文件（`find src -name '*.cpp' -o -name '*.hpp' | xargs wc -l`）；权重体积 `8.1 MiB` → **7.3 MiB**（那是
  MobileFaceNet 时代的数，现在默认是 345,478 B 检测器 + 7,277,264 B EdgeFace-XS）；"latest `v1.3.0`" →
  `v1.6.0`。另外 LFW 那段末尾有一条**孤立的表格行** `| 1:1 EER | threshold ≈ 0.18, rate ≈ 4.1% |`，
  它落在表格外面（渲染成一行字面文本），内容还是 EER 扫描修好**之前**的错数 —— 已删除，正确的值在上面
  的 LFW 表里（2.63% @ t 0.209）。

- **`evaluate` 的 EER 行不再能把"没找到交叉"报成 `threshold=0.0000 at rate=0.00000`。** 那次阅读
  起来像"这个模型零误率"，实际是扫描没结果、打印了默认初始值。两个独立的错：交叉判定用相邻 bin
  交叉相减（跨身份重复照片会在同一个分数上堆几千对，FAR 在一个 0.0005 的 bin 内掉 0.02，两个因子
  同时翻回同号 -> 交叉整个被吞掉），以及 rate 取两 bin 的四值平均（等价于硬假定 w=0.5，陡尾巴上
  偏 2 倍：合成尖峰 0.02889 vs 真值 0.01374）。现在判定只看同一个 bin 自己的 D(t)=FRR1:1-FAR1:1，
  FAR 与 FRR 在同一个 t* 上插值；扫不到就明写 "no crossing ... not: zero error rate"。
  扫描抽成纯函数 `eer_11`，`tests/evaluation.cpp` 加 14 条断言（含复刻线上症状的**双尖峰**用例）。
  变异验证：换回旧判定 -> 6 条失败；换回四值平均 -> 2 条失败。AUC、matched-FAR、阈值网格未动。

- **上一条里我自己写错的两处已按重测更正**（不把错误数字留在对外文档里）：5.1.0 的 `Target` 枚举里
  **没有** `OPENCL_BASE`，`getAvailableTargets(OPENCV)` 的真实回答是 `[CPU, OPENCL, OPENCL_FP16]`；
  那组 "CPU 5.25 / OPENCL 5.19 / OPENCL_BASE 5.24 / VKCOM 5.24 ms" 与 "`OPENCL` 与 `OPENCL_BASE` 在
  OpenCL 构建上同速" 是凭印象写的 —— 本机只有一个 OpenCV（5.1.0），没有第二套 OpenCL 构建可谈。
  现在写的是重测值（6.21 / 6.29 / 5.95 ms，三份特征逐位相同），文档里也明写"别背 target 列表，去问
  库"。顺带：词表位置写成 `config.cpp`，实际在 `api.cpp`。

### Added

- **可选的活体检测（spoofing）：`spoof.enabled` + 第三个网络 MiniFASNet V2。** 一张脸匹配上库只
  回答"是谁"，不回答"在不在镜头前"。`spoof.enabled=1` 时每张实测脸多跑一次
  `models/MiniFASNetV2.onnx`（yakhyo/face-anti-spoofing 的 3-logit 导出，`get_models.sh` 抓取并
  `--check` 校验）：分数是 real-vs-best-attack 的 margin（`[-1,1]`，+1 = 一致判真），`spoof.thresh`
  默认 `0.0` 即上游的 argmax==Real——开关改变的是可见性，不是行为，直到校准阈值出现。裁剪契约与
  上游 `_crop_face` 逐像素一致（bbox 中心 ×2.7、clamp 到图内、不 pad；80×80 输入固定，81×81 被
  Gemm 拒）。线协议：三个外壳共用一个序列化点，有判定才带
  `"liveness":{"score":…,"live":…}`，关掉时字段缺席（不是编造的 0）；demo 里假脸红框 +
  `spoof <score>` 标签、legend 说明规则，判定按轨迹 id 缓存（实测帧覆盖**包括假判定**，外推帧
  沿用，超 `max_lost` 作废）。实测开销：classify 中位 **0.79 ms/脸**（p90 0.81，n=60；对比 embed
  5.94 ms，即 +11.5%），demo 静图源首帧 13.79 → 16.06 ms（+2.3 ms 是一次性网络初始化，不是
  稳态）。校准状态如实写：随仓库发的 23 人语料 66 张照片里 **48 张分数 < 0** —— 历史黑白肖像带
  印刷纹理，而模型训练域是现代摄影（同一身份内照片逐张分裂），所以这个语料上开默认阈值会把多数
  注册照判假；重放校准（手机屏 / 打印照对镜头）等物理介质，命令与表格都在 `docs/spoofing.md`。
  ctest 加第 8 个 target `spoofing`（裁剪几何、门槛语义、缓存覆盖、线协议在场/缺席，不需要权重）。

- **`dnn.backend` 扩到七项，并且"这个 OpenCV 构建没有它"从此硬停：
  `cpu | cuda | openvino | npu | opencl | opencl_fp16 | vulkan`。** 起因是"vulkan 没编进 OpenCV，
  但我们得支持它，以后再编一个 vulkan 版的"，随后又补了一句"还有一个 NPU target 可以加"。五件事：

  1. **词表只有一处。** `src/app/api.cpp` 里的 `BackendToken` 表是 token →
     (`cv::dnn::Backend`, `cv::dnn::Target`) 的唯一来源：`knobs()` 的注释、`validate_config` 的报错、
     demo 的位置参数（`./facer 0 vulkan`）、以及 `/readyz` 与 `model` JSON 里的后端名都从它生成。
     同一个文件里旧的那条 `if/else` switch 已删 —— 它比新词表少 `opencl*` 两项，正是"两处词表已经
     不同"的事故形状（`dnn_config_from_name("opencl")` 以前会把 `opencl` 当 `cpu` 用而不报错）。
  2. **支持与否问 OpenCV，不写死。** 启动时核对 `cv::dnn::getAvailableTargets(backend)` 里有没有那对
     (backend,target)。本机 OpenCV 5.1.0 的回答（本轮亲手探的）：`OPENCV → [CPU, OPENCL, OPENCL_FP16]`
     —— 5.x 的 `Target` 枚举里没有 `OPENCL_BASE` —— 而 `INFERENCE_ENGINE` / `VKCOM` / `CUDA` / `WEBNN`
     / `TIMVX` / `CANN` 全是空。因此 `vulkan` 在这里直接拒绝并说出需要什么（`-DWITH_VULKAN=ON`，或换
     一台有可用 Vulkan 设备的机器；5.1.0 的 `DNN_BACKEND_VKCOM` 自己带 `@deprecated` 标记），而以后编
     一个带 Vulkan 的 OpenCV 时**同一个 token 自动生效，代码不动** —— 当天就兑现了，见下面第 3 条末尾。`dnn.backend` 不是
     `Gallery::source_stamp` 的一部分，所以换后端不会白白重建 `gallery.idx`。
  3. **被引擎忽略的 target 要说出来。** OpenCV 5.x 的图引擎忽略 backend/target：`setPreferableBackend`
     返回 `StsNotImplemented` 并打一行 `CV_LOG_WARNING`（头文件里那句 "Targets are not supported by the
     new graph engine for now"），然后照常往下跑 —— 加闸门**之前**实测：5.1.0 上 `cuda` 只打 OpenCV
     自己那一行警告就在 CPU 上继续。重测（`FeatureExtractor::extract` 隔离、alice 单脸、20 次取中位数，
     本机唯一的 OpenCV 5.1.0）：**CPU 6.21 / OPENCL 6.29 / OPENCL_FP16 5.95 ms**，三份特征**逐位相同**
     （与 CPU 参考的余弦 `1.0000000`、同一个框 `73.1,19.2-95.2,39.6`、同一个 detector conf
     `0.99816`）。现在这种情况会打一行 `warning:` 说明版本与原因，而不是无声地让你把一次 CPU 运行当
     GPU 成绩。

     **同一天机位变了，于是上面那条分支真的跑了一遍**：本机 OpenCV 5.1.0 用 `-DWITH_VULKAN=ON` 重编
     （build info `Vulkan: YES`，后面有 Radeon ICD 与 `/dev/dri/renderD128`）。`getAvailableTargets(VKCOM)`
     现在回答 `[VULKAN]`，所以 `vulkan` 不再被拒绝，走的是**接受 + 警告**那条。重编后用同一配方重测：
     `dnn.backend=vulkan` 打出警告之后返回同一个框、同一个 detector conf，特征与 CPU **逐位相同**
     （与 CPU 参考余弦 `1.0000000`；`compare alice↔bob` 两边都是 −0.189673），代价同一个数（提特征中位
     5.99 vs CPU 6.07 ms）。`getAvailableTargets(OPENCV)` 的**顺序**也变了（`[OPENCL, OPENCL_FP16, CPU]`）——
     这正是本仓库哪都不抄那张表的理由。上面那组 6.21 / 6.29 / 5.95 是重编前那次库的测量，保留作历史。
     已发布锚点在重编后仍在（自匹配 1.000000、runner-up 0.2609、det 0.99990），而 gallery 的 stamp 只带
     `CV_VERSION`、看不见引擎内部，所以**锚点检查就是"同版本号重编却改了数值"时唯一会响的东西**。仍然成立：
     5.1 的 `libopencv_dnn` 里没有 VKCOM 的 layer 代码，发行版的 4.13 构建里有（`cv::dnn::Layer::initVkCom`），
     所以真要把这些模型跑在 GPU 上，需要的是带 `-DWITH_VULKAN=ON` 的 OpenCV **4.x** 构建。
  4. **NPU 是一个设备，不是一个新概念。** `npu` = (`INFERENCE_ENGINE`, `DNN_TARGET_NPU`)：与 `openvino`
     同一个 backend、只差设备（OpenVINO 2024+ 的 Intel NPU 插件）。`DNN_TARGET_NPU` 自 OpenCV **4.6**
     起就在头文件里（4.6.0 / 4.10.0 / 4.11.0 / 4.13.0 都查过），所以 CI 的发行版 4.x 也编译得过；能不能
     跑由 `getAvailableTargets` 在启动时回答 —— 本机没有 OpenVINO 插件，于是它现在报的是"需要
     `-DWITH_OPENVINO=ON` 加上 NPU 设备与插件"。顺手修掉一个用不上的映射：`openvino` 原来指向 `MYRIAD`
     （NCS2 那根 USB 棒，OpenVINO 2023 起已放弃），也就是这个 token 在没插棒的构建上永远不可用；现在它
     指向 `CPU` —— 5.1.0 头文件里 INFERENCE_ENGINE 那一行写的就是 "supported targets: CPU, OPENCL,
     OPENCL_FP16"（4.13 的同一行才加上 MYRIAD / HDDL / NPU）。**故意不做的 token**：`MYRIAD` / `HDDL` /
     `FPGA`（遗留硬件，本机无从验证）、`CUDA_FP16`（同样没得测，且只是同一块 GPU 上的精度开关）、
     `CPU_FP16`（4.10 才有，CI 的 4.6 连名字都不认识 —— 加它就得开版本分支）。要加就是词表里一行 +
     `tests/backend_tokens.cpp` 里一条断言。
  5. **不静默降级。** 这个构建提供不了的 token 由 `dnn_config_from_name` 抛 `cv::Exception`
     （`StsNotImplemented`）：identify 报成 stdout 上的 JSON + 退出码 3，serve / mcp / demo 报成
     `Fatal:` + 退出码 -1。选 `cv::Exception` 是刻意的 —— 这三处出口 catch 的都是它；换成
     `std::exception` 就等于要求 7 个外壳各自加一个 catch，漏一个的现场是 `terminate()`/SIGABRT
     （加闸门之前实测就是这个现场）。

  新 ctest target `backend_tokens`（不需要权重，0.15 s；7 个 target 合计 0.96 s）钉住：七项词表、每个
  token 的 (backend,target) 映射（`opencl` 是 OPENCV backend 的 target，`vulkan` 是独立 backend，
  `openvino` 是 INFERENCE_ENGINE + CPU，`npu` 是 INFERENCE_ENGINE + NPU）、"我们的支持判断必须与
  `getAvailableTargets` 一致"、以及不可用必须抛。变异验证：`dnn_backend_supported` 写死成 `true` →
  4 条失败；删掉那条能力闸门 → 1 条失败。ctest 从 6 个 target 到 **7 个**；`--dump-config` 的注释随之
  重生成（`config.example.yml` 与 dump 仍然逐字节相同）。

  顺带两条同类的"两处手抄迟早不一致"：`--help` 里的后端名单现在**由词表生成**（以前是手写的一行，
  加一个 token 它就少一个 —— 实测过六项 vs 七项），而拒绝消息里那句"那就换一个"只列这个构建
  **真能用**的（`dnn_supported_name_list()`）：把刚被拒的 token 再推荐一遍是自相矛盾。
  `tests/backend_tokens.cpp` 钉住后者 —— 推荐列表必须与支持判断**逐词**一致（不是子串：`opencl`
  是 `opencl_fp16` 的前缀）。变异验证：把推荐列表改成抄全表 → 4 条失败。`src/app/config.hpp` 里
  指向词表的注释也修了（写成 config.cpp 的六项，实际在 api.cpp 的七项）。

- **中文 README：`README.zh-CN.md`。** 与英文版逐节对应（同样的表、同样的数字、同样的代码块；命令与路径
  不翻译），两份文件开头各一行语言切换。这是一条维护契约而不是一次性翻译：**任何一个实测数字现在是两处**，
  改动必须在同一个 commit 里改两遍；`docs/` 与 `CHANGELOG.md` 保持英文，所以中文页链接到英文深挖文档，
  不另存一份。两份不一致时以英文版为准。链接守卫也扩到覆盖这个文件（它会核对 `](...)` 的文件目标与锚点，
  含 GitHub slugger 把 em dash 丢掉这条规则）。

- **`./facer evaluate <dataset> --pairs=<pairs.txt>`：LFW 官方 pair 协议（1:1）。** 之前所有评测都是
  "按身份自己留出照片"，而论文里的 LFW 准确率用的是 pair 协议；没有它，文档里的 LFW 数字永远是
  转引。接受三种排版（`name idx [idx]`、`label imgA imgB`、`pathA pathB label`），10 fold 报
  mean +/- std 与逐 fold，合并后给 AUC/EER，并把"这些是 1:1 率、不约束 `recognize.thresh` 的 1:N
  误接受"印在数字旁边。解析/切 fold/算率都是纯函数（无权重、ctest 覆盖）；`--folds` 可覆盖头行声明。
  两个不会报错的错法被钉进测试：4 字段的真实排版是 `name idx name idx`（写成 `name name idx idx`
  会丢掉整整一半跨身份对，报告于是只剩同身份对 -> FAR 无定义、准确率 1.0，开发过程中真的踩到），
  以及 fold 分块是 `2*per_fold_per_class`、尾部余对并进最后一 fold。

### Measured（LFW，原图打包 `lfw/`，5749 身份；本机手跑，CI 不下权重）

- 留出 1:N（600 身份抽样、每人 2 注册 + 2 留出、库 N=600、1,437,600 冒充对，OpenCV 5.1.0）：
  默认 `recognize.thresh: 0.45` 下 **EdgeFace-XS 错接受 0.92% / 错拒绝 3.3%**（MobileFaceNet 1.83% / 3.2%）；
  旧的 0.20 阈值是 **100% 错接受**。AUC 0.9875 vs 0.9876，EER 0.0258（t 0.2031 vs 0.1658）。
- 官方 pair 协议（6000 对 / 10 fold，4720 张唯一图片，0 丢弃）：**EER 2.63% @ t 0.209 / AUC 0.9877 /
  最佳 fold 平均准确率 98.37% @ t 0.30**；MobileFaceNet 2.53% @ t 0.156 / 0.9886 / 98.33%。
  同一 pair 集的另一种打包（`lfw_test_pair.txt`，无 header、标签在行尾）给出**完全相同**的 AUC 与 EER，
  这是对解析器的真实数据交叉验证。
- 结论与 24 身份公开语料一致：**0.45 下两个模型分不开**（0.92% vs 1.83%），差别在远尾的冒充均值，
  代价是每脸 1.9 倍耗时。README 与 `docs/`、`docs/models.md` 里的 LFW 行已从"MobileFaceNet 转引"
  换成本机实测（两模型同一身份样本、同一留出探针）。

## v1.6.0 — 2026-12-03 — OpenCV 5 runs, the embedder contract is per-channel, and the default model changed while its threshold did not

### Changed

- **默认嵌入模型换成 EdgeFace-XS（γ = 0.6）** —— `paths.embedder_model` 的默认值，`recognize.thresh`
  **仍是 0.45**。换的理由不是"分数更高"，是可获取性与可再分发：这份导出是
  [yakhyo/edgeface-onnx](https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_xs_gamma_06.onnx)
  的公开 release 资产，`scripts/get_models.sh` 因此把它和检测器一起下（固定 URL + sha256
  `9206e2eb…139a5ff` + 7,277,264 字节；新增的 `--check` 只校验磁盘上的字节、不联网，缺文件或摘要
  不符就 exit 1 —— 实测：本机两份 verified，把文件改名后 `--check` 报 missing 并返回 1），而一直当默认的
  MobileFaceNet 从来没有确认可再分发 terms，脚本不再下它（它仍是 augmentation harness 的固定参考
  `--reference=`）。契约不变（112×112、512-d、`arcface()` 预设的 127.5/127.5），所以**代码零改动**，
  只有默认值 —— 但 `gallery.idx` 的戳含 embedder 的 sha256，换默认会让旧索引重建一次（有意，实测
  `Loaded 23 person(s) … (rebuilt)`）。
  许可写清而不是假设：托管这份文件的仓库带 MIT（`LICENSE` 1080 B，实测拉到）；训练代码仓库
  `yakhyo/edgeface` 没有 LICENSE；EdgeFace 论文的 model card 给权重写的是 CC BY-NC-SA 4.0，而这份文件
  的 release 页没重复那条。三方没人对齐过，商用前先问作者。
  **阈值是配过的**，不是顺手留着：在同一留出划分、**1104 个冒充对**（比发布语料的尾长 5 倍）的
  24 身份公开语料上，两个导出在 0.45 处实测 FAR1:1 与 FAR1:N 都是 0.0000、FRR1:N 都是 0.1875，各自
  达到 FAR1:1 = 1e-2 的阈值是 0.3065 / 0.3085 —— 没有任何测量支持改这个数（改成一个证书不出来的数字
  正是阈值变成迷信的方式）。换默认真正可见的后果有两个：每脸耗时 **3.10 → 5.94 ms**（1.9×，单独量
  `FeatureExtractor::extract` 40 次中位；不要拿 HTTP 壳的 timing 当耗时，SHA-256 结果缓存会把第一次
  请求的耗时回放给同一张图的后续请求）；发布语料里 `curie/04` 在 0.45 处现在匹配到**别人**
  （`fleming` 0.5097），而它自己人的融合记录只有 0.4945。
  随模型变的已发布锚点同批重测（OpenCV 5.1.0）：`compare alice↔bob` = **−0.189673**（MobileFaceNet：
  5.1 上 −0.027679、4.13 上 −0.028715），`identify alice` 自匹配仍 1.0000，次名从 0.9803 掉到 0.2540；
  窗口路径（`cv::VideoCapture` 解同一张 jpg）的分数 0.9990（MobileFaceNet 0.9988）。README 的 LFW 两行
  明确标注为 MobileFaceNet 的测量：LFW 主机本机 DNS 不通，**新默认在这里没有 LFW 数字**，文档里明写
  而不沿用旧数（见 `docs/evaluation.md` 的对比块）。

- **嵌入模型的输入契约换成逐通道仿射，旋钮相应重命名（breaking）。** 契约类型是
  `facer::NetPreprocess`（`src/core/net_preprocess.hpp`）：`y[c] = (p[c] − mean_c) · inv_std_c`。
  旋钮 `embedder.range_min` / `embedder.range_max` 被
  `embedder.mean_r/g/b` + `embedder.std_r/g/b` 取代（`embedder.swap_rb` 不变），默认值
  `127.5`/`127.5` = 原来的 `[-1,1]`。为什么换坐标而不是加旋钮：`(lo,hi)` 与 `(mean,std)` 是同一个
  仿射族的两套坐标，而 `(mean,std)` 就是 model card 与训练代码写的那一套（insightface 的
  `(p−127.5)/127.5`、torchvision 的 `Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])`），
  **抄 card 零算术**；旧的 `lo/hi` 逼用户做两步算术（`mean = −255·lo/(hi−lo)`、`std = 255/(hi−lo)`），
  而且只能表达三通道共用的一个标量 —— `blobFromImage` 老签名的 `scalefactor` 是标量，表达不了
  per-channel std，这正是上一轮给一份 ImageNet 归一化的导出时碰到的洞（当时只能用一条线性近似喂）。
  新能力：**逐通道** mean/std，因此 torchvision 的 `Normalize` 可以逐字写进来。
  两条规则消掉新坑：mean/std 按**模型看到的通道序**写（默认 `swap_rb=1` 即 RGB，`swap_rb=0` 就把
  三元组反过来）；单位永远是 0–255 像素域，`validate_config` 把“抄 torchvision 忘乘 255”那个形状
  （mean 全在 0..1、std 全 < 8）硬停并指名这条规则，`std ≤ 0` 也硬停。
  **默认路径逐位不变**：默认契约走改造前那条 `blobFromImages(1/255)` + `(b−0.5)/0.5`，提前返回不进
  新的仿射函数，由 `tests/preprocess.cpp` 穷举 u8 的 256 个取值断言 —— 实测锚点未动：`identify alice`
  自匹配 `1.0000`、`compare alice↔bob = -0.027679`（OpenCV 5.1 上的那个数）、augmentation 基线
  `+0.7418 / −0.0225 / +0.7642`。坐标改写本身也是量过的：同一个仿射用两套坐标喂同一份导出，
  margin **都是 +0.612218**。非默认契约的代价是 3×112×112 个 float 两趟（<0.05 ms，<1% 的 4.5 ms
  embed）。`gallery.idx` 的戳里 `range=` 换成 `mean=/std=`，所以旧索引会重建一次（有意）。
  harness 的 flag 同步改名：`--embed-contract=<arcface|raw_pixels|zero_unit|imagenet>` /
  `--embed-mean=r,g,b` / `--embed-std=r,g,b`；旧的 `--embed-range=lo:hi` 不静默接受，而是打印它
  在新坐标下的等价写法。`Detector` 现在也用同一个类型描述自己的归一化（默认 `identity()`，与
  改造前硬编码的 `blobFromImage(img, 1.0, size, Scalar())` 逐位等价），但**没有**加 detector 的
  mean/std 旋钮 —— 目前没有一份 YuNet 导出需要它，类型先把路铺好。
  顺手量了 per-channel 的收益（fused yunet 160×120、3 身份、12 warp + 原图、seed 12345、OpenCV 5.1）：
  一份 ImageNet 归一化的 `mobilenetv2.onnx`，默认契约 margin `+0.5695`，真 per-channel 三元组
  `+0.6106`，拟合到该三元组均值/方差的单标量 `+0.6122` —— 喂对契约比喂错高 `+0.041`，但
  per-channel 相对好的单标量只多 `−0.0016`：同一份 harness 上 mobilefacenet 是 `+0.7642`，差距在
  embedder 本身，不在预处理。表与结论在 `docs/models.md#swapping-the-embedder`。

- **A/B harness 的“不像人脸模型”判据从常数换成同语料参考模型（`tests/augmentation_ab.cpp`）。**
  旧的 `margin < 0.30` 是绝对线，而 margin 的绝对值是语料相关的：3 身份语料上 mobilefacenet
  是 `+0.874`，25 身份语料上只有 `+0.3407`（within `+0.4066`、between `+0.0659`、
  41,925 同人对 / 836,550 异人对）——同一条线会把真的人脸模型 `edgeface_xs`（`+0.2926`）误判。
  现在 harness 自己再跑一遍参考模型（默认 `models/mobilefacenet.onnx`，112×112，arcface 契约，
  `--reference=<path|none>` 可换可关），同一身份集、同一次 warp 抽样，打印 `model / reference`
  比值；`< 0.50` 才怀疑“不是人脸模型或预处理不对”，`0.50–0.95` 只报“比参考差但不是那个形状”。
  实测比值：`mobilenetv2` 0.760、`edgeface_xs` 0.859（同一语料）。顺带修了一个真 bug：
  warp 用的 `std::mt19937` 是**全局且只在启动时播种**，所以同一进程里的第二跑会沿着上一次
  的序列继续抽 —— 同一模型同一语料得到两个 margin（`+0.340668` vs `+0.346036`）。现在
  `run_ab` 每次都 `rng.seed(WARP_SEED)`，参考跑打印出的 margin 与单独跑该模型一字不差。
  “Fused baseline (AGENTS.md): +0.845 …” 那行写死的期望也删了，换成当次量出来的参考。

### Added

- **`evaluate` 报告里新增 AUC 与匹配-FAR 工作点（`src/app/evaluation.*`）。** 新块先按**冒充分布**
  定出达到目标 FAR 的阈值，再在同一阈值上读 1:1 与 1:N（联合事件）的通过率；AUC 由两个直方图
  直接算（O(kBins)，不留每对分数，平手按 mid-rank 半分）。
  为什么不是“固定阈值下比通过率”：同一语料上五个 embedder 的“FAR1:1 刚好为 0 的阈值”从
  0.14 到 0.40 都有，所以 t=0.45 下的排序比的是“换模型时有没有换阈值”。实测翻序：
  默认 mobilefacenet 在 0.45 上过 0.773、edgeface_xs 过 0.727；在自己 FAR1:1=1e-2 点上
  各过 0.864 / **0.955**。不可达的目标（低于一个冒充对、或分数并列挡住了）仍打
  `unreachable`，不伪报一个精确到 1e-4 的数。`tests/evaluation.cpp` 钉住：分离/并列/反向的 AUC
  精确值、平台的下边缘、并列使细 FAR 不可测。

- **A/B harness 现在也能换 embedder（`tests/augmentation_ab.cpp`）。** 位置参数一字不改仍然成立
  （`<det_model> <det_w> <det_h> [data_dir]`），新增 `--embedder=` / `--embed-input=<WxH>` /
  `--embed-contract=<arcface|raw_pixels|zero_unit|imagenet>` / `--embed-mean=r,g,b` /
  `--embed-std=r,g,b` / `--embed-swaprb=0|1`。喂法走
  `FeatureExtractor` 的**构造参数**（与生产路径同一个理由：注册发生在构造里），对齐窗口跟着
  embedder 的输入尺寸走（生产里是 `extractor.inputSize()`）。结果里多了特征维数与成功提取数；
  within 与 between 同时接近 1 时显式警告（喂错输入区间不报错，只把两个均值一起推高），
  margin < 0.30 提示“要么不是人脸识别模型，要么预处理不对”（**这条绝对线已在下面的 Changed 里
  换成同语料参考模型的比值**）；未知 flag / 坏 range 硬停。
  实测：默认约定下 mobilefacenet `+0.7418 / −0.0225 / +0.7642`（= 当前基线，与改动前同一组数字）；
  `--embed-range=raw_pixels` 把它打成 within +0.987 / between +0.959 并触发警告 —— 警告会自己响。

### Fixed

- **`evaluate` 报告里的 snprintf 静默截断（`char buf[128]` → `256`）。** 那条
  `measurement resolution: ...` 说明被砍在 "this sample can certify" 处，连同结尾换行一起丢，
  下一节表头与它粘成一行（输出里可直接看到）。现在报告里最长的一行远小于缓冲区，
  `tests/evaluation.cpp` 断言“没有任何一行接近缓冲区上限”与“那句说明是完整的”。

- **OpenCV 5 的两处兼容修复。5.1.0 下 `make` 干净、`ctest` 6/6、fused 头 `alice` 自匹配 1.0000、
  per-level 2023mar@320 `det 0.9276`。** 两条改动都在 5.1 上编译并跑过；第一条**也**在切到 5 之前的
  4.13 上跑过，数值与改动前已发布的三个锚点一致（`alice` 1.0000、per-level `det 0.9276`、
  `compare -0.028715`）；per-level 那个 0.9276 在 5.1 上也是同一个值。
  1. **认检测头在 5.x 下必然失败。** `make_detector_head()` 此前吃 `Net::getLayerNames()`，而 5.1 的
     ONNX 引擎（ONNX Runtime）返回的是它重写/融合后的**内部节点名**（`Conv_0`、`Concat_74`…），两个
     YuNet 都认不出头：fused 报 `net.getLayerNames() is empty or does not expose the detector output
     names`，per-level 报 `does not expose the per-level head names`（两个权重都实测过）。现在喂
     **`getUnconnectedOutLayersNames()` ∪ `getLayerNames()`**（去重，只在加载时一次）——前者在两代里
     都给出图声明的输出名（4.x 还按选中的输出过滤，所以不能只喂它）。
  2. **`cv::Mat_<T>(rows,cols) << v, v, …` 这个逗号初始化器在 5 里被删了**（`no match for
     'operator<<'`）。全仓只有对齐的相似度矩阵这一处，换成两代都在的 `Matx`：
     `cv::Mat(cv::Matx23d(a, -b, tx, b, a, ty))`。实测在 5.1 下它与手工 `at<double>` 填充**字节全等**，
     `warpAffine` 用两者的输出 `max|Δ| = 0`。（4.13 这次没能在本机重编 —— 4.x 的 C++ 头已不在，
     `Matx → Mat` 构造函数在两代里都有，CI 的发行版 4.x 会编到它。）
- **`gallery.idx` 的戳此前不含 OpenCV 版本**（只有预处理契约 + 模型 size/mtime + 照片），换 OpenCV
  之后旧索引会被**静默复用**：库里的特征是旧版算的、查询是新版算的，分数照样看着正常。实测把 5.1 的
  二进制对着旧索引跑，`alice` 自匹配 **0.9999**；删掉索引重建后回到 **1.0000**。
  现在 `CV_VERSION` 进戳（`source_stamp` 就是写进索引头的那条 `fingerprint`，也是 result cache 键的
  一部分，所以一处覆盖两边）。A/B：不带版本的戳 `70134585…`、带版本 `96d48e02…`；把旧戳的索引放回原地，
  新二进制判它过期并重建，第二次运行才命中（索引字节不再变）。副作用：同一份 `gallery.idx` 会被两代
  OpenCV 交替重建 —— 这是有意的。

### Notes

- 换 OpenCV 大版本端到端分数会漂：`compare` alice↔bob `-0.028715`（4.13）→ `-0.027679`（5.1，两次
  运行一致）。dnn 侧排除过（同一 blob、同一模型，两代 `max|Δ| = 3.7e-6`），`warpAffine` 对同一输入
  逐位一致；嫌疑是解码器 —— `ldd` 显示 5.1 的 imgcodecs 同时链 `libjpeg.so.62` 与 `libjpeg.so.8`，
  旧 4.13 build 只链后者；**这一条没钉死**（要钉得同时持有两代二进制逐像素 diff `imread`）。可参照的是
  同一个 build 里只换解码路径（ffmpeg 重编码成无损 PNG）：自匹配 1.0000 → 0.9988、跨人 cosine → −0.0219，
  即 1e-3 这个尺度本来就在解码器的敏感区里。
- **换 embedder 的 1:1 A/B**（OpenCV 5.1、fused yunet 160×120、`data/` 3 身份 × 13 变体 = 39 个特征，
  234 身份内对 / 507 跳身份对，seed 12345；within / between / margin）：mobilefacenet
  `+0.7418 / −0.0225 / +0.7642`、edgeface_xs_gamma_06 `+0.6921 / +0.0122 / +0.6799`、
  LVFace-T_Glint360K `+0.6746 / +0.0267 / +0.6478`、edgeface_xxs `+0.6558 / +0.0966 / +0.5592`。
  每个模型都试了 `raw_pixels`（margin +0.028 / −0.003 / +0.137）与 `swap_rb=0`（+0.524 / +0.674 /
  +0.591），均不如默认约定，所以这个对照是公平的。**结论：没有换 embedder 的依据。**
  只看 `compare` 的陌生人对 cosine 时 edgeface_xxs 反而更好（−0.12 vs −0.03），加上身份内维度它就
  输掉 0.20 个 margin —— 陌生人分数低不等于 separability 好。
  **更正（同一天）：这条当时得出的"没有换 embedder 的依据"是 1:1 判据的结论，本 release 仍然换了默认
  embedder** —— 依据是 1:N 冒充分布更紧（24 人 / 1104 对语料：冒充均值 0.0058 vs 0.0192，最大冒充对
  0.3721 vs 0.4249）加上可获取性与明确许可，不是 1:1 margin。两份语料上 0.45 处的 FAR 与 FRR1:N 都
  没有变好，这一点写在 `config.hpp` 与 `docs/models.md`，不藏在这里的旧结论后面。
- **augmentation 基线 `0.845 / −0.029 / 0.874` 在当前 `data/` 上复现不出来**，因为 warp 抽样跟着身份集变
  （`data/` 现在只剩三个身份）：同一 seed、同一模型，身份集 3→2 人就 margin `+0.764 → +0.717`。
  这台机现在可比的 mobilefacenet 基线是 **`+0.7418 / −0.0225 / +0.7642`**；只能与“同一身份集重跑
  同一 generator”的基线比。
- 因此：README / docs 里当时的数字（`compare -0.028715`、self `1.0000`、`0.93 / 4.47 ms`、augmentation
  `0.845 / -0.029 / 0.874`）都是 OpenCV 4.13 + MobileFaceNet 上量的。**本 release 已在 5.1 + 新默认下重跑
  并把表刷成 5.1 的数**：`compare` alice↔bob `-0.189673`、`identify` alice `1.0000` / runner-up `0.2609`、
  每脸 `5.7 ms`（检测 `0.9 ms` 不变），augmentation 基线换成本机可比的 `+0.7418 / −0.0225 / +0.7642`
  并改成同 run 参考模型的比值判据。只有 LFW/EER/FAR 那张表留作 MobileFaceNet 的 4.13 数并就地标注
  （umass 的 LFW 主机在这台机器上解析不了，宁可标注不重跑；复现法写在 README 那一行里）。
  CI 仍跑发行版 4.x，所以这些 guard 不会替你发现分数漂移；跨 OpenCV 大版本的分数不可移植这件事写在
  `docs/models.md`。

### Docs

- **OpenCV 5.1 支持写进文档。** README 的徽章与 Requirements 改成 "OpenCV 4.x **or** 5.x"、实测机器行
  加上 5.1.0，并指向 `docs/models.md` 新增的 "Which OpenCV version" 一节：两代都必须改的两处代码
  （认头的张量名来源、`Matx23d`）、逐版本实测表（`compare` -0.028715 vs -0.027679、同 blob 的
  3.7e-6）、索引戳为什么带版本，以及一处归因纠正。`docs/limitations.md` 与 `docs/architecture.md`
  跟着指向它，不重复写数字。
- **纠正：pinned fused export "最后一层不可靠" 是 OpenCV 4.13 经典引擎的性质，不是图的。**
  以 onnxruntime 为参照，5.1.0 在那 6 个 stride-64 anchor 上与参照差 2e-8，4.13 差 8.2e-2（其余
  1070 个都 ≤ 4.8e-7）。`PriorBox::decode` 的两道门仍然都要留着 —— 它们在两代里挡的是同一件事。
  这是一张图对一个参照的探针，参照文件没留在仓里，所以记成"带配方的实测"而不是 ctest 目标。
- **明确决定：CI 不加 OpenCV 5.x job。** 那等于每个 job 编一遍 OpenCV；5.x 这条路走手工实测
  （README 的 "Honest about the edges" 里写明了）。
- **顺手修一处文档陈旧：** README 与 `docs/limitations.md` 里的 "five `ctest` targets / 0.7 s" 是
  v1.5.0 加 `preprocess` 之前写的，现在是六个 target、~0.8 s。

## v1.5.0 — 2026-12-02 — a model contract you can configure, a score you can read on screen, an index stamp that notices preprocessing

### Fixed

- **两条模型契约警告此前是死代码。** `validate_config` 里拿 `cfg.detector_model` / `cfg.embedder_model`
  与字面量 `"./models/…"` 比相等，但 `resolve_asset_paths` 在它之前就已经把 `./models/x.onnx`
  重写成 `models/x.onnx` —— 等式永远不成立。实测（HEAD）：`--set embedder.input_w=160` 与
  `--set detector.input_w=320` 都不弹任何警告。现在按**文件名**认模型，三条契约警告（YuNet 输入尺寸、
  MobileFaceNet 输入尺寸、MobileFaceNet 预处理区间）都实测会弹，默认配置下 0 条。

### Changed

- **仓库改名 `Facer.cpp`**（GitHub 上已改，旧 URL `.../FaceRecognition` 现在 301 到新地址）。名字这次落到了
  代码里：CMake `project(Facer)`，**可执行文件 `main` → `facer`**（`build/facer`、`./facer demo`；
  `--help` 里的 usage 打的是 `argv[0]`，所以帮助文本自己跟上，无需改字符串）。
- **库 target `facerec_common|core|app|serve|httplib` → `facer_*`**，根目录变量 `FACEREC_ROOT` →
  `FACER_ROOT`，C++ 命名空间 `facerec` → `facer`。这三样只影响用 `add_subdirectory` 嵌进自己工程、
  并且手写 `facerec::` / `facerec_core` 的人（本仓库不 `install()`、不 `export()`，所以没有别的通道）。
- **`/metrics` 前缀 `facerec_*` → `facer_*`** —— 这条在 wire 上，所以按破坏性改动记，给一条迁移命令：
  `sed -i 's/facerec_/facer_/g' dashboard.json`。新前缀已实测（起服务 curl `/metrics`：
  `# HELP facer_http_requests_total …`、`facer_faces_detected_total`、`facer_queue_wait_ms`）。
  `/readyz` 与 `startup` 审计行的字段名（`far_1n_estimate` / `far_1n_resolution` / …）**没变**，实测过。
- **部署件同名化**：`deploy/systemd/facerec@.service` → `facer@.service`、`deploy/nginx/facerec.conf` →
  `facer.conf`、镜像 `facerec:1.2.0` → `facer:1.4.0`、`/opt/facerec` → `/opt/facer`、
  `/etc/facerec.yml` → `/etc/facer.yml`、`/etc/facerec/tokens` → `/etc/facer/tokens`、运行用户
  `facerec` → `facer`。顺带修掉一处过去不得不解释的别扭（"target 叫 `main`，装出去叫 `facerec`"）——
  现在 target 名与安装名是同一个。
- 演示窗口标题 `FaceRecognition@eipi10` → `Facer.cpp@eipi10`。README 截图不受影响：`docs/assets/demo.jpg`
  是 960×720 的画面本身，不含窗口边框，旧标题从来没出现在图里。
- 刻意**没**改的：`src/main.cpp` 这个文件名（它就是入口，`scripts/check_layers.py` 的层序表按它算第 5 层）；
  以及 `PLAN.md` / `RFPLAN.md` / 本文件里带日期的旧标识 —— 那是当时的决定，不改写历史。
- 验证：clean reconfigure（target 改名必须）+ `make` + **ctest 5/5（0.75 s）**；`./facer compaer` 仍被当
  未知子命令拒绝；`config.example.yml` 重新生成后与 `./facer --dump-config` 逐字节相同；README + `docs/*.md`
  的链接与锚点守卫 9 个文件 0 断链。
- **注册索引的判定依据补上了预处理契约**（`Gallery::source_stamp`）。过去它只 stat 两个模型文件和每张注册照，
  于是换 `align.border` / 输入尺寸 / `display.rfactor` 时索引会被静默复用 —— 库与查询从此用了两份不同的预处理，
  分数看起来完全正常、只是全错（与 `align.border` 做错时是同一个失败模式，只是发生在索引层）。
  现在这些旋钮串进同一个摘要。实测：只改 `embedder.range_max`（模型与照片一个字节没动）索引摘要从
  `1c6093e003ca…` 变为 `f64a8c9e213a…`，改回默认又逐位回到 `1c6093e003ca…`；`align.border=reflect` 同样触发重建。
  护栏本身也做了变异实验：`demo` 换 `--set embedder.range_min=0 --set embedder.range_max=255` 再启动，日志从
  `Loaded 3 person(s) (index)` 变 `(rebuilt)`（同一约定再启动仍是 `(index)`）；把这三条旋钮从戳里拿掉再跑
  同样的切换，日志还是 `(index)` —— 旧索引被静默复用，不弹任何警告。
- 小数旋钮的 dump 精度：过去一律两位小数，`0.99609375` 这类区间端点 dump 出来是 `1.00`，dump→load 就把
  模型契约改掉了。现在用“能往返的最短表示”，其余旋钮的输出维持原样（`0.60` / `-1.00`）。

  - **演示窗口框上那个数字换成了身份分数**（`display.label: identity`，框上原来两行文字合成一行）。
    以前框角打的是 YuNet 的检测置信度，而身份分数**每帧本来就已经算出来了、只是被丢掉**：
    `recognize_frame` 调 `Gallery::best_match(feature, thresh, sim, hit)`，`sim` 用完即扔，而且
    `best_match` 在**判定拒绝**时也照样填最高分 —— 所以"没匹配上"也有数字可打。现在框上是
    `alice 0.9987`，认不出是 `? 0.3012`（那个数是库里最像的人，它解释"为什么没匹配上"，正是旧版
    只有一个 `Unknown` 时看不出来的信息）。成本实测：8 脸时**所有**文字合计 0.05 ms/帧，提特征是
    4.47 ms/脸 —— 换数字不多一次 forward。想回到旧行为：`--set display.label=detector`。
  - **画面上多一行 legend**（`box number = best match cosine, match if >= 0.45 | gallery 3`）。身份分数是对
    **整个库取 max**，不是概率、也不同库之间可比（同一个 0.20 在 610 人库 99.7% 误识）。把判定线与库人数写在
    数字旁边，比把分数洗得像概率便宜得多 —— 后者只会让假接受更好看。
  - 顺带量到一条与本次改动无关的差异，写进 `docs/interfaces.md`：**demo 的画面走 `cv::VideoCapture`
    （FFmpeg）解码文件源，`identify`/`compare` 走 `cv::imread`**，`meir.jpg` 上两种解码 88% 的像素不同
    （每通道 mean 1.23 / max 97），同一张照片自匹配 `imread` **1.000000** vs 画面路径 **0.998732**。
    两边都不是 bug，但分数只能在同一条路里比 —— 别去追一个和 `identify` 不一致的 demo 数字。
  - 验证：`make` + **ctest 6/6**；截图逐像素核对（把 `putText` 的字形按同一字体/字号/颜色渲染出来，与真实
    Xvfb 窗口截图在笔画像素上比对）：identity 截图命中 `alice 0.9987` = **1.000**（次优候选 0.980），
    detector 截图命中 `alice 0.9999` = **1.000**，与 `identify` JSON 的 `det_score: 0.9999` 一致；
    默认配置下已发布分数不变（`compare` = `-0.028715`，`identify` 自匹配 `1.0000`）。

### Added

  - **`display.label`**（`identity` 默认 / `detector`）：框上那一行打哪个分数。走 `knobs()`，所以
    `--set` / 配置文件 / 取值校验 / `--dump-config` 自动跟上（非法取值硬停：
    `display.label: 'score' must be one of identity, detector`；拼错给相近建议：
    `Unknown knob: display.lable; did you mean display.rfactor display.label`）。它**不进** gallery 索引戳 ——
    这个 knob 不影响特征，改它不该让索引重建。core 侧的配套是 `draw()` 新增可选 `text` 参数
    （null = 旧行为，打 `Face::score`）：文字内容故意由调用方决定，core 不认识"身份分数"这个概念。
    另外框上的文字现在不会在右边贴边的脸上被画布裁掉半截（超界整行左移贴右，框不动）。

- **嵌入模型的输入预处理现在可配**：`embedder.range_min` / `embedder.range_max` / `embedder.swap_rb`。
  对齐后的人脸像素 `0..255` 被线性映射到 `[range_min, range_max]`，再按 `swap_rb` 决定通道序 —— 这就是
  “换一个嵌入模型能不能用”的那三个值，过去硬编码在 `FeatureExtractor::extract` 里。
  为什么它必须可配、而且为什么它是本项目唯一一个“值错了完全不可见”的旋钮：同一个 SFace 导出，只改区间，
  三张注册照两两余弦为 `[0,1]` **0.909** / `[-1,1]` **0.903** / `[0,2]` **0.804** / `[-127.5,127.5]` **0.783** /
  `[0,255]` **0.010** —— 只有最后一个算真正的嵌入模型，而**以上每一种的 self-match 都是 1.0000**。
  顺带纠正一处经验之谈：opencv_zoo SFace 的 demo 写 `blobFromImage(face, 1/255, …)`，但这个导出的图开头
  就有 `_minusscalar0` / `scalar_op*`，归一化已经烙进图里，它要的是原始 0–255 像素。是量出来的，不是抄的。
- **`tests/preprocess.cpp`（ctest 第 6 个 target）**：钉住每条约定映射到的外端点与值域、`swap_rb` 真的换
  通道、batch 与逐张逐图一致，以及**默认约定逐位等于改造前那条 `(p/255-0.5)/0.5` 式**（0 个 float 不同，
  maxabsdiff 0）—— 所以 README/docs 里已发布的分数（自匹配 1.0000、跨人 `-0.028715`）一个都没动，
  实测复核：`./facer compare data/alice/meir.jpg data/bob/nelson.jpg` = `-0.028715`，与 `docs/interfaces.md` 一致。
- **README 头图换成动图** `docs/assets/hero.gif`（4.1 MiB，640×480，62 帧 @15 fps，4.1 s）：`./facer demo` 的
  真实画面，含它自己的 `Inference time` 读数。素材是把两张 NASA 公有领域肖像用**真检测器**裁出脸部贴片，
  贴在中性背景上漂移 —— 刻意排了三段可看的戏：第 31–35 帧一次光照骤降（检测掉一张脸，框由匀速预测维持、
  标签沿用上一个 measured 帧、那一帧不提特征），中段两张脸靠近到约 1.5 个脸宽，结尾 `bob` 一半出右边。
  逐帧实测：72 帧里 tracks 恒为 2（**0 帧出现 >2 个框**），dip 那 5 帧 `measured` 由 2 降到 1，其余帧 2。
  生成件是一次性 harness（`/tmp`，不在仓库里）：它 `#include` 了 `src/cli/demo.cpp`，所以 per-frame 流程与
  `./facer demo` 同一份代码，只是 `imwrite` 代替 `imshow`（把按键节奏从抓帧里去掉）。
  原静帧 `docs/assets/demo.jpg` 保留并在图注里给链接（动图有去噪与调色板量化，静帧更清晰）。

## v1.4.0 — 2026-12-01 — CI for the weight-free half, README as a front page, a 1:N tail that answers `null`

### Fixed

- **`docs/interfaces.md` 的示例换掉了无法复核的锚点，并重新测了一遍。** 旧示例钉在
  `data/BruceLi/photo.jpg` / `data/personB/photo.jpg` 上，而后者在本地 gallery 里已经不存在 ——
  那是一条复制即失败的指令，而且把真实同事的名字放进对外文档。现在示例钉在 README 截图用的那两张
  公有领域 NASA 肖像（`alice` / `bob`）上，数字是重测的：CLI `compare`、MCP `compare_faces`、以及
  喂 `identify --include embedding` 返回的向量的 HTTP `/v1/compare`，三条接口对同一对照片给出同一个
  `-0.028715`。
- **`/v1/compare` 的入参写清楚了**：它收的是两个特征向量（`{"a":[512 floats],"b":[...]}`），不是图片。
  旧句子把三个接口并列说成"同一对照片"，读起来像它也收图片。
- **`./main verify --help` 里的示例阈值还是 `0.20`** —— 默认值自 v1.2.0 起是 `0.45`；帮助文本现在打
  `0.4500`。
- README 与 `docs/limitations.md` 不再说"仓库里带了样本数据"：改点名那个两身份示例图库，并明说仓库里
  没有带标注的人脸数据集，精度数字全部来自 LFW、手工跑。`docs/interfaces.md` 补了一句
  `identify` 的实际行为：`top_k` 会滤掉低于请求参数 `min_score`（默认 0）的库内条目 —— 所以一个
  `-0.029` 的不相关人脸不会出现在 `top_k` 里。

### Added

- **CI** (`.github/workflows/ci.yml`): ubuntu-24.04 with the distro `libopencv-dev`, a Release build,
  the five weight-free `ctest` targets, and two guards a human used to eyeball — `./main --dump-config`
  byte-equals `config.example.yml` (a knob renamed without regenerating the example fails the job), and
  `./main compaer` is refused as an unknown subcommand rather than opened as a video source. It
  deliberately fetches no weights and no photos, so it proves nothing about accuracy or latency — the
  workflow's own header says so, and `docs/architecture.md` §"How changes are validated" says which half
  of the verification stays hand-run. Badge added to the README badge row.

### Changed

- **README rewritten as a front page for readers who arrive knowing nothing.** The hook is the
  measurement the project exists for — the old default `recognize.thresh = 0.20` admits **99.7% of
  strangers** against a 610-person gallery, because a 1:1 per-pair number is not a 1:N operating
  point — followed by "the parts that usually get skipped" (ten properties, each naming the test,
  startup check or endpoint that keeps it true), a consolidated Numbers table, one-screen interface
  tour, configuration table, deliberate non-goals and the docs index. Measured claims are unchanged
  and still traceable to `docs/`; nothing new is asserted.
- **The README now opens with a real screenshot** (`docs/assets/demo.jpg`, 960×720): `./main demo`
  on a two-person still frame, boxes, 5-point landmarks and identity labels drawn by this repo's own
  code. The gallery behind it is two **public-domain NASA portraits** (Jessica Meir, Bill Nelson),
  enrolled as `alice` / `bob` — no private photos, and the `identify` transcript in the README is the
  same run's real JSON.
- **README is a front page again; the detail moved to `docs/`.** 1095 lines → **351**, and eight deep
  dives (~1.0k lines): `interfaces` (flags + exit-code contracts), `serving` (endpoints, cache, the
  capacity budget and the measured shedding comparison, auth/audit, `/metrics`, `deploy/`), `mcp`,
  `models` (pins, hashes, what a swap can silently change), `configuration` (precedence, bad-input
  behaviour, `paths.root`, registration and the gallery index, the knobs table), `evaluation` (the
  1:1 vs 1:N arithmetic and both LFW runs), `architecture` (layers, traps, validation), `limitations`.
  Moved **verbatim** — the only edits were 3 cross-file anchor rewrites and the drop of the old
  Contents table; README gained a Documentation index and one-screen summaries of everything it no
  longer carries.
- **README leads with the four claims, then proves them.** A claim table —
  **lightweight** (1.3 MiB of our own code, 8.1 MiB of weights, 5.7 ms per face in a frame,
  112 MB RSS at 4 workers, and the honest note that the 298-library linked closure belongs to
  OpenCV's I/O backends, not to this code), **high concurrency** (p50 74 ms / ≈135 req/s at 4
  workers, ≈193 at 8, 1347 req/s through the result cache, `503 + Retry-After` inside one budget),
  **accurate at a stated operating point** (1.3% false accepts against 610 people at 0.45, 99.7%
  at the old 0.2, 3.0% at 1680, 1:1 EER ≈ 0.18 / 4.1%, held-out photos on the production path),
  **MCP-native** (four read-only JSON-Schema tools over stdio or HTTP, one forward pass per call,
  enrollment withheld from prompt-injectable callers) — followed by a "Properties, and what
  enforces each one" table, a Numbers section, a "What this project deliberately does not do"
  list, and a Contents table. All the existing detail is unchanged underneath.
- **The accuracy claim is scoped, not inflated.** The models supply the accuracy; this repository
  supplies the operating point: ArcFace-template similarity alignment, letterbox preprocessing
  shared by registration and inference, and a threshold chosen from held-out photos rather than
  from a 1:1 separability harness.
- Two claims were corrected against the code while writing it: `/readyz` answers
  `far_1n_estimate` / `far_1n_resolution` (not `self_far_1n`), and an unknown config key is a
  *warning + nearest-name suggestion* in a file but a *hard stop* from `--set`.
- **README leads with the contract, not the file tree.** A "Properties, and what enforces each
  one" table (ten properties, each naming the test, startup check or endpoint behind it), a
  Numbers section split into pipeline cost / HTTP / recognition quality / build-and-checks with
  the dataset-and-gallery caveat on every accuracy figure, a "What this project deliberately does
  not do" list (no TLS terminator, no CUDA promise, no encryption at rest for templates, no
  enrollment over MCP, no accuracy claim beyond the measured corpora, no CI), and a Contents
  table. All the existing detail is unchanged underneath. Two claims were corrected against the
  code while writing it: `/readyz` answers `far_1n_estimate` / `far_1n_resolution` (not
  `self_far_1n`), and an unknown config key is a *warning + nearest-name suggestion* in a file
  but a *hard stop* from `--set`.

### Fixed

- **`/readyz` no longer answers `0.000000` for a 1:N tail it never observed.** Against a 2-person
  gallery it reported `far_1n_estimate: 0.0` — which reads as *proven safe*, the mirror image of the
  mistake that made `0.2` the default (99.7% false accepts at 610 people). It now answers `null`,
  with `far_1n_resolution` (that gallery's certifiable floor), `far_1n_above` / `far_1n_pairs` and
  `far_1n_certifiable: false` alongside, so a consumer can bound the tail itself. `evaluate` already
  printed `unreachable` for this case; the endpoint was the last place that still printed a zero.
- **One encoder for those fields** (`recognize_audit_fields`, `src/app/api.cpp`) now feeds all three
  print sites — `/readyz`, `serve`'s `startup` audit line, `mcp`'s `startup` audit line — instead of
  three hand-written lists that would eventually disagree. `persons` was dropped from the two audit
  lines because the shared encoder carries `gallery_persons`: the same number under two names in one
  line is drift waiting to happen. `tests/evaluation.cpp` gained 8 assertions pinning both shapes
  (unobserved → `null` + floor + counts; observed → a number) and the empty-gallery case (resolution
  is `null` too, not a fabricated `0.0`). Live check: `/readyz` and both shells' `startup` lines
  parse as JSON and carry identical far_1n fields.

---

## v1.3.0 — 2026-11-10 — measured thresholds, one source root, one namespace

### Added

- **`./main evaluate <dataset>` — held-out-set evaluation, so the recognition threshold can be
  measured instead of guessed.** A dataset in the same layout as `data/` (one directory per
  person, ≥ 4 photos): the first N photos become the enrollment side, the next M are held out
  and never enrolled, so 1:N numbers are not read off the training set. Reports genuine /
  impostor / max-other distributions at both 1:1 and 1:N, FAR/FRR/EER at every threshold, and
  writes a CSV. The impostor tail is reported as `unreachable` rather than `0` when it is below
  the sample's resolution — the smallest rate that gallery can certify — because a printed
  `0.000000` reads as proof rather than as a missing measurement (at 610 identities the measured
  1:N FAR bottoms out at 8.2e-4 = 1 probe in 1220; below that nothing is observable).
  1:1 and 1:N get separate columns because the same gallery at the same threshold sits **three
  orders apart**: at t=0.80 the per-pair FAR is 6.7e-7 while the 1:N FAR is 8.2e-4.
- **Startup threshold self-check (`check_recognize_threshold` in `src/api.{hpp,cpp}`).** Every
  shell that holds a gallery now prints what that threshold does *to that gallery*, with no
  external dataset: every cross-person pair inside the gallery is already an impostor pair, and
  the per-pair rate converts to the 1:N rate by the binomial. One estimate, one arithmetic path
  (the pure function `one_n_far_from_pair_rate` in `src/evaluation.{hpp,cpp}` — the relation was
  previously asserted in a comment with no code anywhere computing it). `serve` logs a
  `threshold_check` event (WARN at `recognize.self_far_warn`, default 0.01), prints it in the
  banner, and answers it at `/readyz`; `mcp` logs it in both transports; `identify` stays silent
  because it is one-shot. Motivation: a false accept emits no error, no 503 and no latency
  spike — it looks like success, so a too-permissive threshold can run for months unnoticed.
  Its precision is stated rather than assumed: on 200 LFW identities it said 95% where held-out
  probes measured 84% (gallery-side pairs are not probe-side pairs — the sign of the bias is
  empirical), and the same conversion applied to the measured 1:1 tail gives 1.14% at N=610 vs
  1.31% measured directly. Order-of-magnitude agreement is what the check needs: it must
  distinguish 0.2 (99.7%) from 0.45 (1.3%), not resolve a third digit.
- **`recognize.self_far_warn`** — the warning line for that check (a reporting threshold, not a
  safety one: it decides when to shout, not who gets in).
- **`PipelinePool::fingerprint()` — the live gallery's fingerprint, the same string the
  result-cache key already carried.** `/readyz` now reports it next to the person count, so the
  answer "which gallery was this result computed against?" is checkable by eye instead of by
  reading source.

### Changed

- **`recognize.thresh` default: 0.20 → 0.45.** The old value was never calibrated: it came from
  an augmentation harness that only ever measured 1:1 margins, while `identify`/`verify` are 1:N.
  Measured on LFW through the production path (610 identities × 2 enrolled photos, and a
  disjoint 1680 × 1 — their 1:1 tails agree to ~2% on FAR): the per-pair false-accept rate at 0.20 is
  1.26%, but `identify` takes a max over the gallery, so the probability that a stranger matches
  *somebody* is **99.7% at 610 people and 100% at 1680**. 0.45 brings that to 1.3% / 3.0% for
  +0.9 pt of false rejects; going higher buys FAR linearly and pays rejections superlinearly
  (0.45 → 0.55 halves FAR again and *doubles* FRR). README's "Choosing the recognition threshold"
  has the full table. If 0.2 was set deliberately, set it explicitly — the self-check now says
  out loud what it costs.

- **Source layout: one source root, layers instead of a pile.** `src/` is now the only root (CMake
  adds exactly one include directory), every project include names the layer it reaches into
  (`#include "core/engine.hpp"`), and the order `common → core → app → serve → cli`
  (`src/main.cpp` on top) is **asserted** by a new `ctest` target (`scripts/check_layers.py`): it
  fails on an upward include, on an unqualified project include, and on a `src/**/*.cpp` that is not
  listed in `CMakeLists.txt`. That last failure used to be silent — the source list was written out
  four times (the executable plus three tests, each with its own copy), so a file missing from a
  test's list compiled and simply never linked. The repo root now holds no code: `FaceRecognition.h`,
  the forwarding header left over from an earlier split, is deleted, and `main.cpp` moved to
  `src/main.cpp`. The build is four layer libraries (`facerec_common` / `_core` / `_app` / `_serve`)
  plus a `facerec_httplib` INTERFACE target that carries both httplib macros, so a new target can no
  longer forget one and silently run with a different limit; the tests link the libraries instead of
  repeating file lists. No behaviour change: clean build 32.9 s → 30.1 s on the same machine, 26
  objects with no source compiled twice (four files used to be listed three times each), `ctest` 5/5, `identify`
  self-match 1.000 / cross-identity 0.0226, `serve` answers `/healthz` `/readyz` `/metrics` with 200
  and every stderr line still parses as JSON, `mcp --transport stdio` lists the same four tools, and
  `--dump-config` is byte-identical to `config.example.yml`.

- **`cli` is now one file per subcommand.** `src/cli/cli.cpp` (1266 lines, one 11.55 s translation
  unit) is replaced by `src/cli/args.{hpp,cpp}` (the config plumbing every command shares) and one
  file per command — `identify` `enroll` `token` `serve` `mcp` `compare` `verify` `evaluate` — plus
  `src/cli/demo.{hpp,cpp}` for the live window loop, which also absorbed `run_pipeline` and
  `recognize_frame` from `src/main.cpp` (that file is now 97 lines: usage + dispatch). The `cmd_*`
  names and signatures still live in `src/cli/cli.hpp`, so the dispatch table did not change, and no
  command behaviour did: every `--help` is byte-identical apart from include-block changes. Measured:
  recompiling after editing one command 11.55 s → **1.4-1.9 s**, largest cli translation unit 8.67 s,
  clean build 32.9 → **29.8 s** (`-j16`); the cli layer's total compile CPU rises to 37.2 s because
  each file parses its own headers, which parallelism hides. `print_usage` deliberately stays in
  `src/main.cpp`: the command list *is* the dispatch table there, and splitting them guarantees one
  of the two eventually lies.

- **The recognition core is now in `namespace facerec`**, and `src/serve/auth.hpp` no longer includes
  `<httplib.h>` — it forward-declares `httplib::Server` at **global** scope (inside `facerec` it would
  compile and fail only at link time), and `auth.cpp` includes the header, since it defines
  `install_access_control` and needs the complete type. Before, the library was half named / half
  global: everything from `api` up was `facerec::`, while `Detector`, `FeatureExtractor`,
  `Similarity`, `Face`, `PriorBox`, `FaceTracker`, `nms`, `letterbox` and the alignment helpers sat in
  the global namespace. Consumers needed almost no edits — `app/` and `serve/` were already inside
  `namespace facerec`; only the global-scope files (`cli/*.cpp`, `tests/*.cpp`) gained a
  using-directive. Measured effect of the httplib change: `src/cli/token.cpp`, which only uses the
  token table, compiles in **0.92 s instead of 7.98 s**, and `<httplib.h>` is now included by exactly
  four files, all under `src/serve/`, because two `#include <httplib.h>` lines in `cli/serve.cpp` and
  `cli/mcp.cpp` turned out to be vestigial (neither file names an `httplib::` symbol). That alone took
  those two translation units from 8.7 s to **1.4 s** each and the clean build from 29.0 s to
  **22.7 s**. Removing a transitive include bit once: `token.cpp` had been getting `<fstream>`
  through httplib.

### Fixed

- The `recognize.thresh` knob comment asserted the old default "is not a per-pair number… pick
  it with `./main evaluate`" while quoting a default (0.2) that was itself ~100% permissive at
  the very gallery size the comment named. The comment was right about the mechanism and wrong
  about its own value.

### Added

- **Admission control (edge shedding) with one capacity-wait budget across both admission
  points.** Waiting for capacity happens twice — in cpp-httplib's task queue (accept thread →
  worker) and in `PipelinePool` (handler → pipeline) — and only the second one had a bound, so the
  worst case was *queue ∞ + pool 5 s*. `src/admission.hpp` carries the wait as one transmittable
  quantity (per worker thread, no locks): the task-queue wrapper stamps it when a worker picks up a
  connection, the pre-routing hook settles it onto the request, and the pool gets
  `deadline − already_waited`. Past the deadline a request is refused before any pipeline is
  touched: 503 with `code:"queue_expired"` and `Retry-After: 1` (a 503 without `Retry-After` makes
  the client re-push the load it just shed; the pool-stage 503 now carries it too).
  Measured on an open-loop flood — 140 req/s against 2 workers (capacity ≈ 98 req/s), 6 s:
  without shedding p50 grows **linearly** 232 → 2338 ms while nothing is refused; with a 150 ms
  deadline p50 stays **flat at ~161 ms** (max 173), and throughput is unchanged at 98.7/s — the
  excess gets fast refusals instead of unbounded latency. Continuity verified per request:
  `queued_ms + waited_ms` equals the deadline (48+52, 30+70, 66+34).
- **`--queue-max-pending`** (default 0 = unbounded): hard cap on connections waiting in front of
  the workers, using cpp-httplib's own `ThreadPool(n, max_queued_requests)` rather than a new queue
  (measured: `--workers 2 --queue-max-pending 4`, 30 simultaneous arrivals → 6 served, 24
  connections closed, `facerec_queue_dropped_total 24`). It answers no HTTP status because the drop
  happens before the request is parsed, and it also drops probes (measured 5/5 `/healthz` dropped
  in that configuration) — so it is a resource backstop, off by default.
- **Probes and `/metrics` are exempt from shedding** (verified 200 during the flood): killing a
  probe turns an overload into a restart, and killing `/metrics` removes the data needed to see it.
- `facerec_queue_expired_total` / `facerec_queue_dropped_total` (the two shed paths), and the
  `pool_busy` event now reports `queued_ms` / `budget_ms` / `deadline_ms` so "used the budget in the
  queue" and "queue instant, pool empty" are distinguishable. One-time `queue_shed_start` warn
  marks the onset; subsequent sheds are counters, not log lines.
- `tests/admission.cpp` (3rd ctest): the budget arithmetic, the keep-alive accounting rule (second
  request on a connection waits 0 — httplib queues **connections**, measured 12 requests/1
  connection → `queue_wait_count` +1), and that every declared metric actually appears in
  `to_prometheus()` (that list is hand-written and forgetting a line fails silently). Verified to go
  red when the floor or a metric line is removed.
- **`deploy/` — three deployment artifacts, each with one job.**
  - `deploy/Dockerfile`: multi-stage build (openSUSE Leap 16). The build stage carries
    `opencv-devel`; the runtime stage carries only `libopencv413` plus the binary, runs as a
    non-root user, and keeps `models/`, `data/` and the enrollment index on volumes. Because a
    non-loopback bind without a token table refuses to start, the image ships
    `auth.tokens_file: /etc/facerec/tokens` and fails loudly when it is not mounted.
  - `deploy/systemd/facerec@.service`: a template unit, so `systemctl start facerec@{1..4}` is
    horizontal scaling. `--reuseport` lets all instances bind one port and the kernel distributes
    connections — verified here with two processes, two `ss -lnt` lines, and 60 requests split
    21 / 39 across them.
  - `deploy/nginx/facerec.conf`: TLS termination, `/metrics` restricted to private ranges, and a
    proxy to a loopback-bound instance. nginx does no load balancing, because the kernel already
    does; it only does edge work.

### Added

- **Operational log levels: `log.level` (`off|error|warn|info|debug`, default `warn`).**
  `src/log.{hpp,cpp}` is now the single structured-log writer: one JSON-lines stream, one
  destination (`log.sink`, renamed from `log.audit`), one lock, so audit and operational lines
  interleave in time order instead of living in two places. The two kinds keep different
  guarantees — `audit(...)` is never filtered by level (only `log.sink: off` silences it),
  `event(...)` is. Measured: at `log.level: off` a 401 still writes its audit line with peer and
  `presented`, while every event line disappears.
  Events: `pool_busy` (warn), `lease_wait` (info), `pipeline_error` (error), `unknown_tool` (MCP).
  Until now a 503 left no server-side trace at all, and an exception's text reached only the
  response body.
- **`--http-threads`** (serve and MCP HTTP): the transport thread count. Default equals
  `--workers`, which means a pipeline is always free when a handler asks it — so the pool is not
  the admission point and 503/`pool_busy` cannot fire. Raising it makes them fire for real
  (measured: `--workers 2 --http-threads 16 --queue-timeout-ms 1`, 32 concurrent → 30×503 with
  30 `pool_busy` lines), at the cost of concurrent decodes and CPU oversubscription.
- **`--queue-timeout-ms`** (serve and MCP HTTP): replaces three hard-coded lease timeouts
  (2000 / 5000 / 5000 ms) with one backpressure knob.
- Key suggestions now also match on **group**: `log.audit` (renamed) previously matched nothing
  and dumped the whole table; it now answers `did you mean log.sink log.level`. Edit distance
  cannot bridge a rename, group membership can.
- **CLI `compare <img-a> <img-b>` and `verify <img> --name <person>`** — the same comparison
  the HTTP `/v1/compare` and MCP `compare_faces` paths expose, without needing a server.
  Both print JSON on stdout and share `Pipeline::embed_image` + the cosine formula, so the
  three interfaces cannot drift apart.
  `verify` exits **non-zero when the answer is "no"** (0 verified, 1 not verified, 2 cannot
  answer — unreadable image or no face, 3 pipeline error): an authentication-style decision
  that always exits 0 turns every script that forgets to parse the JSON into a silent pass,
  and a silent pass is the worst failure an auth check has. The verdict and the reason are
  always in the JSON (`verified`, `cosine`, `matched`, `threshold`) regardless of exit code.
- **Fixed a description that was a lie to the model**: `compare_faces` told the LLM it compared
  "the largest face in two images". NMS sorts by **score**, so index 0 is the most confident
  face, which is not always the largest. Kept the code and fixed the wording, because score order
  *is* the order `identify` reports faces in — so "the face compare compares" and "identify's
  `faces[0]`" are provably the same face. Switching to area order would have made two interfaces
  silently compare different faces, which is the cross-interface drift this project keeps hitting.
- **`facerec_queue_wait_ms` histogram** — time a request spent in the HTTP task queue before
  a worker picked it up (`enqueue → execute`), complementing `request_ms` (handler-internal
  only). A new `src/timed_queue.hpp` wraps httplib's `ThreadPool` and records the delta on
  every request, so operators can finally tell "the client waited 800 ms" from "the model took
  800 ms" instead of guessing from `request_ms` alone.

### Changed

- **`--queue-timeout-ms` changed meaning: it is now the end-to-end budget for waiting for
  capacity, not the pipeline-wait timeout.** Any value `N > 0` behaves tighter than before (the
  queue stage used to be unbounded); `0` keeps its historical meaning of *zero tolerance*, and
  `-1` is the new explicit "never shed". The 0 → "off" shortcut was rejected on purpose: silently
  flipping the meaning of an existing value is worse than adding a sentinel.
- **`facerec_requests_total` / `facerec_request_errors_total` are gone**; both were wrong in a way
  that mattered. Their HELP text claimed "HTTP/MCP requests served", but they were incremented at
  three points inside `/v1/identify` only: `400 bad_request` and `503 server busy` were invisible,
  and the MCP transport never incremented them at all. They are replaced by one labeled counter,
  `facerec_http_requests_total{path,status}`, incremented in the single access-log hook in
  `src/auth.cpp` — so every route and every status code (401 / 400 / 413 / 503 / 500) is counted,
  and adding a route cannot under-count it. `quiet` and probe log suppression still silence logs,
  never metrics. `path` is a fixed whitelist; unknown paths collapse into `path="other"`, so a
  client looping over `/random-N` cannot inflate label cardinality.
  Per-process counters are unchanged, and now documented: with `--reuseport` one scrape reaches
  one arbitrary instance, so aggregate per instance.

### Fixed

- README claimed "There is **no authentication** and no TLS", contradicting the implemented
  binding constraint (bearer tokens via `auth.tokens_file`, refusal to start on a non-loopback
  host without a token table, audit line on every 401). Corrected, and TLS is documented as the
  reverse proxy's job.

## v1.2.0 — 2026-11-07 — production shells (CLI / HTTP / MCP)

### Added

- **`./main mcp`** — Model Context Protocol server (JSON-RPC 2.0) over stdio or `POST /mcp`,
  linking the library directly so a tool call costs one forward pass instead of a cold
  `readNet`. Four read-only tools with JSON Schemas: `identify_faces`, `compare_faces`,
  `list_people`, `get_face_crop`. **Enrollment is deliberately not exposed**: writing a
  biometric template is non-retractable and must not be reachable from a prompt-injectable
  caller — `tools/call` to `enroll_person` answers `-32602 unknown tool`. Tool results carry
  a human-readable summary *and* machine-parseable JSON, and `identify_faces` states in the
  description the model actually reads that `"matched": null` means unknown, so candidate
  scores are never turned into an invented identity.
- **`./main identify --image <path>`** — one image in, JSON out, no window, no state.
  `bbox`/`landmarks` are in original-image pixels (the letterbox mapping is inverted), so a
  caller never has to know about `rfactor`. "No face" and "below threshold" are answers, not
  errors: `"faces": []` / `"matched": null` with exit status 0. Request-level `--top-k`,
  `--min-score`, `--include landmarks|crops|embedding` and `--detector-input WxH`, so tuning
  needs no restart and no recompile.
- **`./main enroll --name <person> --dry-run <photos...>`** — validates a registration set
  (readable? face found? aligned?) without writing anything. `--yes` prints the plan; the
  persistent index is still a later phase.
- **`./main serve`** — HTTP service on vendored cpp-httplib: `POST /v1/identify` (raw image
  body *or* JSON with `image_b64`), `/v1/embed`, `/v1/compare`, `GET /v1/people`,
  `/healthz`, `/readyz`. Backpressure is the worker pool itself (one `Pipeline` per worker,
  `503` when none is free), body and pixel limits are enforced before decoding, and
  SIGINT/SIGTERM finishes in-flight requests then exits 0.
- **A layered source tree.** The inference library moved to `src/engine.{hpp,cpp}`
  (`FaceRecognition.h` is now a forwarding header, so old includes still build), and the
  request-level API — `Pipeline`, `IdentifyResult`, JSON — lives in `src/api.{hpp,cpp}`.
  CLI, HTTP and MCP share that one implementation, so their output cannot drift apart.
  `src/json_util`, `src/encoding` and `src/pipeline_pool` hold what the shells used to
  duplicate.
- `./main demo <source>` — the original interactive loop, unchanged; `./main 0` still works
  and is reported as a legacy form on stderr.
- **`GET /metrics`** — Prometheus text exposition: request / error / faces-detected /
  known-vs-unknown-match / cache hit-miss-eviction counters, plus histograms for `decode_ms`,
  `detect_ms`, `embed_ms`, `request_ms` and `match_score`. The score histogram is what makes a
  `recognize.thresh` change reviewable: you see the distribution move instead of guessing.
- **Persistent gallery index** (`paths.gallery_index`, default `./gallery.idx`, empty disables):
  fused enrollment features are stored next to the run and reloaded at startup — no photo is
  decoded or embedded when the index is valid. It carries a fingerprint of the model files and
  of every registration photo (path, size, mtime); any change rebuilds it, and a corrupt index
  rebuilds with the reason printed rather than failing.
- **`--cv-threads N`** (default 1): the server parallelizes across pipeline instances, so
  OpenCV's intra-request thread pool is off unless asked for. `--workers` defaults to the CPU count.
- **A missing weight now names its own fix**: `check_model_files()` adds a copy-pasteable hint
  (current working directory plus `--set paths.root=build`) to the existing "which path, what to
  do" message. Path *resolution* semantics are unchanged — relative `paths.*` still resolve
  against `paths.root` (default cwd), anchoring stays opt-in.

### Fixed

- **stdio MCP framing**: JSON Schemas were written as readable multi-line raw strings, and
  a raw newline inside one message breaks the newline-delimited transport — the server sent
  33 lines for 6 requests and clients failed mid-object. Schemas are now emitted on one
  line. (The HTTP transport hides this bug, so stdio is what has to be tested.)
- `httplib` caps `application/x-www-form-urlencoded` bodies at **8192 bytes** independently
  of `set_payload_max_length`, and `curl --data-binary` defaults to exactly that content
  type — so posting a 900 KB image returned 413 regardless of `--max-request-mb`. The cap
  is raised to 64 MB at compile time; the real limit stays the runtime
  `--max-request-mb` (verified: 2 MB body with a 1 MB limit still returns 413).

- **Request-level detector size** (`/v1/identify` `detector_input`, CLI `--detector-input`):
  detect a group photo or distant face with 640×480 instead of 160×120 to trade CPU for
  recall. The letterbox canvas stays fixed, so the alignment crop always comes from the
  resolution the gallery was built at — the knob changes how many pixels reach the
  detector, not the embedding's domain. Cost is roughly quadratic (1.6 / 11.4 / 35 / 87 ms
  at 160×120 / 320×240 / 640×480 / 960×720 on one image). Sizes must be multiples of 8
  within [32,1024], else 400. Up to 8 distinct sizes are kept per worker (LRU), because an
  unbounded set of request-chosen sizes would be an unbounded memory path.
- **Result cache** (`src/result_cache`, `--cache-entries`, default 256): keyed by
  `sha256(image bytes) + request params + model/gallery fingerprint`, computed *before*
  decoding so a hit skips `imdecode`, detection and embedding. Measured 205 → 1347 req/s
  and p50 72.8 → 4.4 ms when 16 clients repeat one image. `X-Cache: HIT|MISS` is returned
  and `/readyz` reports hit/miss counters. `src/sha256` is self-contained (no OpenSSL).
  The key covers every option that changes the output rather than caching a canonical
  result and re-deriving crops/embeddings — half the code and no recompute edge cases, at
  the cost of a miss when the same image is asked for a different `top_k`.

### Changed

- **`Detector::detect(const cv::Mat&) const -> std::vector<Face>`** returns by value instead
  of handing back an internal reference, and no longer keeps `dets`/`output_blobs` as
  cross-call state. `FeatureExtractor::extract*` and
  `FeatureDatabase::select_max_similarity` are `const`. This is what makes "one pipeline
  instance per worker thread" safe; the old interface could not be used concurrently.
- `FeatureDatabase` gained `select_top_k(feature, k)`, so a caller can report ranked
  candidates instead of only the single best match.
- Server default `cv::setNumThreads(1)`: measured p50 latency is unchanged (10.6 ms) while
  throughput rises 26–32% at 4–8 workers — letting each worker's OpenCV also spawn 16
  threads only makes them compete for cores.
- `features_from_img` takes `const cv::Mat&`; it always cloned internally anyway.

### Fixed

- `./main --dump-config`, `./main <source>` and every other pre-existing invocation keep
  working after the subcommand split (non-command first argument falls through to `demo`).
- **`nan` scores and phantom faces under serving** — the same image sometimes returned an extra
  candidate, sometimes two, with `det_score: nan` or a forged 0.999 score. Two independent causes,
  both fixed:
  1. *Detection*: the pinned fused export computes its **last level** (6 of 1076 anchors, stride 64)
     unreliably under OpenCV 4.13 — buffer-state dependent per `Net` instance, stable within one, and
     *not* a race: a process-wide forward mutex, `cv::setNumThreads(1)` and `net.enableFusion(false)`
     all still reproduce it (12–24 of 48 forwards affected). `decode` then *accepted* those anchors,
     because the score gate was written `score < ignore_score`, which is false for NaN.
     `PriorBox::decode` now rejects non-finite scores (`!(score >= ignore_score)`) and any candidate
     box that cannot be a face in this frame (finite, 2 px ≤ w,h ≤ 8× the frame, ≥1% of its area
     inside). Required because `iou_score` is clamped to [0,1], so garbage conf can forge a high
     score while garbage `loc` yields a degenerate box. Edge-clipped faces still pass: only real
     overlap is required. Before: 4 phantom candidates per one-face photo, every run; after: 24
     concurrent identical requests give exactly **1** distinct result, and real detections are
     bit-equal to before. The tracker, `align_face`, OpenCV's thread pool and buffer reuse were each
     ruled out with measurements (PLAN.md §P5) — the earlier "the tracker is thread-unsafe" and
     "buffer reuse explains it" diagnoses in this session's notes were wrong.
  2. *Transport*: a stable ~1.04 s tail on some requests was cpp-httplib's **listen backlog of 5**
     (`httplib.h:117`; `Server::listen()` takes no backlog argument, so the macro is the only lever).
     Above 5 simultaneous connects the kernel drops SYNs and the client retransmits after 1 s —
     invisible in server-side timings (handler 16 ms, `curl`'s own `connect` 1015 ms). CMake now
     defines `CPPHTTPLIB_LISTEN_BACKLOG=1024`. Measured (Debug, cache off): workers=4 max
     1078 → 67 ms, workers=8 1081 → 126 ms, and 5/64 slow requests → 0.
- **`enroll --yes` reported `"status":"ok"` while writing nothing** — the write path was a stub,
  which on a *biometric enrollment* API is the worst possible failure mode (the caller believes a
  person exists; every later query answers `matched: null`). It now copies the photos that contain
  a usable face into `<data_dir>/<person>/`: `--name` must be one safe path component (`../evil`,
  `a/b`, leading `-` rejected; whitespace normalized exactly like the gallery index does), an
  existing filename is never clobbered (`_1` suffix), unreadable/faceless photos are listed in
  `"skipped"`, and a run that writes nothing fails instead of reporting success. `--dry-run` now
  prints `would_write_to`, and both modes emit valid JSON (a misplaced bracket made the dry-run
  output unparseable — caught by feeding it through `json.load`).
- **Bearer authentication with an impossible-to-forget failure mode.** `./main token --name <id>`
  writes a random 64-hex token's `name:sha256:<hex>` line into a `0600` file (the file stores no
  usable credential) and prints the token once; `auth.tokens_file` makes `serve` and
  `mcp --transport http` require `Authorization: Bearer …` on everything except `/healthz` and
  `/readyz`, compared in constant time. A **non-loopback `--host` without a token table refuses to
  start** (with the fix in the message): the dangerous combination is unrepresentable rather than
  merely undocumented, and it is checked before a single pipeline is built.
- **Structured audit log** (`log.audit`: `stderr` by default, a file path, or `off`): one JSON
  object per request with `svc/method/path/status/ms/caller/bytes`, `auth:"denied"` plus
  `peer`/`presented` on 401, and a `startup` line carrying models, gallery fingerprint and auth
  mode. Query lines carry **no person id, matched name, embedding or image bytes** (PLAN.md D1):
  an audit trail that links requests to identities is a second biometric database. `--quiet`
  silences successes only — a refusal is a security event and is always logged. `enroll` logs the
  person it wrote, because a template write is the irreversible act.
- **The gallery index is created `0600`** and a wider mode now warns once with the exact fix:
  `build/gallery.idx` is plaintext 512-d templates plus names.
- **MCP `list_people` reported directories, not enrolled people**: an empty `data/test/` was
  announced as `"3 person(s) enrolled: … test"` while the JSON beside it listed 2 — and a person
  with no usable photos can never match, so a caller would have inferred an identity that does not
  exist. The summary now comes from the gallery itself and appends
  `[enrolled but no usable photos: <dir>]` when a directory contributed nothing.
- **A person directory whose name contained whitespace had two different ids**: `data/John Doe/`
  was `John Doe` after a cold start and `John_Doe` after the index was reloaded (the line-based
  index normalized on write only). The id and provenance are normalized at build time now, through
  the one shared rule (`normalize_entry_id`, declared in `gallery.hpp`).
- **Raw image uploads were rejected with 413 for anything over 8 KB** whenever the client sent
  `Content-Type: application/x-www-form-urlencoded` — which is exactly what
  `curl --data-binary @photo.jpg` sends by default, so the most natural invocation of the raw
  endpoint failed with a body-less 413 while the JSON form worked. Cause: cpp-httplib caps
  form-encoded bodies at 8 KB, and whether that cap fires at all depends on the number of
  translation units that include `httplib.h` (same request, same header: 200 with two, 413 with
  three — measured with the same binary inputs). Rather than inherit a library quirk, the build
  pins `CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH` far above the payload limit, so
  `--max-request-mb` is the only size gate and `Content-Type` cannot change what the API means.
- A bare first argument that is not a path, URL, camera index or existing file (`./main compaer`)
  is reported as an unknown subcommand instead of being opened as a video source.
- `CMakeLists.txt` sets a default `CMAKE_BUILD_TYPE=Release` when none is given: an unconfigured
  build silently produced `-O0` binaries, and every perf number taken from them was off by ~3×.

## v1.1.0 — 2026-10-27

### Added

- **A configuration layer.** 15 tunables lived as loose locals in `main.cpp`, plus 6 bare
  literals inside constructor calls, so nothing represented "this pipeline's settings":
  nothing to pass, nothing to validate in one place, no A/B without recompiling. They are
  now fields of `PipelineConfig`, each described **once** in `knobs()` (`config.cpp`) with
  its dotted key, member pointer, range and documentation. The config-file parser, the
  `--set` overrides, range validation and `--dump-config` are all generated from that one
  table, so there is no second key list that could drift.
- `--config <path>`: flat `key: value` file with `#` comments. An unknown key warns and
  names the nearest valid key (`recogn_thresh` → "did you mean `recognize.thresh`"); a
  wrong type or out-of-range value stops with `file:line`, the key and the allowed range.
- `--set key=value`: repeatable, one-off override (the tuning loop this project actually
  runs). An unknown key there is a hard stop rather than a warning.
- `--dump-config`: prints the effective configuration after file and CLI inputs.
  `config.example.yml` is its output and is committed, so the shipped example can never
  disagree with the built-in defaults. Dumping then loading the same file changes nothing.
- `paths.root`: all relative `paths.*` values resolve against it, defaulting to the working
  directory — deliberately *not* the config file's directory, so a file that only tweaks
  thresholds cannot silently move your assets. Anchoring is opt-in: `paths.root: .` inside
  the file (that value is file-relative) makes `./build/main 0 --config build/config.yml`
  work from anywhere, retiring the least discoverable constraint this project had ("you must
  run from `build/`").
- Loud failure where there used be core dumps: an unavailable backend
  (`--set dnn.backend=openvino` on an OpenCV without that plugin) and a missing model file
  now print `Fatal: …` and exit non-zero; a missing data directory warns instead of
  loading 0 persons in silence.
- `detector.out_loc` / `out_conf` / `out_iou`: the fused head's output tensor names are config
  keys, so a differently-*named* fused YuNet head is a config change.
- **A second detector head: per-level YuNet-G** (`cls_{s}/obj_{s}/bbox_{s}/kps_{s}`, one anchor
  per cell) — i.e. opencv_zoo `face_detection_yunet_2023mar.onnx` now works from the config file
  alone (`paths.detector_model`, `detector.input_w/h=320`, `display.rfactor=3`). Which head a
  model uses is **inferred from its own layer names**, not configured: `make_detector_head()`
  picks fused if the configured names are present, per-level if a complete `cls/obj/bbox/kps`
  family is, and errors listing the model's outputs otherwise. The decode formulas follow
  OpenCV 4.13 `modules/objdetect/src/face_detect.cpp` (`FaceDetectorYNImpl::postProcess`).
  Measured with the same augmentation harness (seed `12345`, 26 samples, zero detection misses
  both): fused@160×120 within 0.902 / between −0.039 / margin 0.941; per-level@320×320
  0.901 / −0.034 / 0.935 — the bigger input is not a free win. On a small-face ladder at equal
  *detector-space* size, the pinned 120×160 export wins (score 0.51 at 38 px vs nothing), while
  at equal *scene* size the 320 export detects faces the small one misses (0.84 vs nothing);
  that is the tradeoff, and it is documented in the README. This harness is a re-implementation
  and is only comparable to itself, not to the older 0.845 figure.
- `scripts/get_models.sh --with-yunet-320`: fetches that 320×320 export too, pinned to the
  opencv_zoo commit that shipped it and sha256-checked like the default model (a mismatch now
  deletes the partial file and exits non-zero). Re-pinning note: zoo's files are Git-LFS
  objects, so `raw.githubusercontent.com/<repo>/<commit>/<path>` returns the 131-byte pointer —
  `github.com/<repo>/raw/<commit>/<path>` serves the content.
- Model files are sniffed before the network is built: a missing path, a 0-byte file (a failed
  `curl -o`) or a 131-byte Git LFS pointer each used to arrive as an ONNX importer assertion.
  They now stop as `Invalid config: paths.<key>: model file <path> is a Git LFS pointer …` —
  named by the knob that points at them, and deliberately *not* checked by `--dump-config`,
  which should work on a clone with no weights yet.
- **Both head decoders check their layout contract.** `PriorBox::decode` used to return an
  empty face list when the outputs had the wrong type/layout — indistinguishable from "no
  faces in this frame" — and when the model's anchor count differed from the prior grid the
  decode loop read past the end of the tensors (UB). It now names both counts and stops
  (`prior grid has 5875 anchors … the model returned loc=457 conf=800 iou=1600 …`).
- **Zero new dependencies.** The loader is ~35 lines of flat parsing rather than
  `cv::FileStorage`, which refuses any file that does not begin with a `%YAML:1.0`
  signature (it sniffs content and ignores the `.yml` extension) and throws when it
  disagrees — and this way file and `--set` share one parse-and-validate path.

- **`tracker.dist_ratio`, the second association gate.** A detection whose centre moved less
  than this times the mean box size counts as the same track; the budget also widens with
  `0.5 × speed × frames-since-last-detection`, because the error of a predicted position grows
  with how long it has been since a real measurement.
- **Tracks carry their own lifecycle: `TrackView {face, id, measured}`.** `measured` says
  whether this frame's geometry came from a detection or is pure extrapolation, so the app can
  recognize one and not the other (see Fixed). `draw()` paints predicted boxes in a different
  colour and thinner, so a carried box is visible as such.

- **Edge-clipped faces have a fill policy: `align.border`.** When a face sits against the
  frame edge, the square alignment window (`3.2 × eye distance`) sticks out of the image. The
  similarity transform comes from the landmarks, so clipping never changed the geometry — all
  it decided was what the missing pixels were: black. That choice is now a key
  (`constant` | `reflect` | `replicate`), and it is measured rather than assumed: over 312
  edge-clipped cases (2 identities × 13 augmented frames × 4 edges × 25/50/75 % of the window
  cut away; metric = mean cosine to the unclipped reference embedding) `constant` 0.507,
  `reflect` 0.509, `replicate` 0.489. So the default **stays** `constant`, and the default
  default path is identical to the previous implementation: registration plus query through
  the whole app path on three images (one of them edge-clipped) matched to the bit, and
  aligned crops of heavily clipped faces differ by at most ±1 LSB (6 crops checked).
  The competing idea was implemented, measured and deleted rather than kept as a knob: a
  second embedding from a horizontally mirrored crop, gated on edge-clipped faces, beat the
  direct embedding by **+0.006** mean cosine and rescued **1 case in 312** — mirroring moves
  the hole instead of filling it, and the model+aligner are already mirror-invariant
  (self vs self-flip cosine 0.97/0.98).

### Fixed

- **One face could become two boxes that never went away.** A face near the frame edge
  alternates between the whole-face box and the visible-part-only box; the measured IoU between
  those two on adjacent frames is **0.37**, below the tracker's single 0.45 association gate.
  So the next detection was declared a *new* track while the old one kept being predicted —
  both drawn every frame, each with its own label, and the pair was permanent. The real defect
  was the single gate: box IoU conflates "same object" with "same box geometry", and those
  separate exactly at the frame edge, which is where this was observed. Association now scores
  two gates (IoU **or** normalized centre displacement, `tracker.dist_ratio`) over all candidate
  pairs taken in descending score order — detections no longer claim tracks in arrival order,
  which used to make the result depend on the detector's output permutation — and a dedup pass
  (same two quantities) makes "at most one track per face" a hard property rather than luck.
- **Prediction distorted boxes.** `advance()` clamped `x` into `[0, frame_width − box_width]`;
  once a box is wider than the space left, that bound goes negative and the box gets pinned to
  x = 0 *and squeezed*, which made the next association harder and spawned yet another duplicate
  track. Prediction is now a rigid translation of box and landmarks together, and a track that
  leaves the frame entirely is dropped instead of being pinned to the border.
- **Extrapolated geometry was fed to the embedder.** A carried track holds the last *measured*
  landmarks offset by velocity: good enough to draw, meaningless to embed — and the embedding
  comes back looking perfectly normal, which is how a phantom box gets somebody's name on it.
  The app now embeds only `measured` faces and carries the last real label on the track's `id`
  for at most `tracker.max_lost` frames; a measured frame's verdict always replaces the cache,
  *including* "nobody matches", so names no longer linger after the person walks off.
- **One false positive stayed on screen for 16 frames** (`max_lost 15`, `min_hits 1`) — and was
  embedded 16 times. Defaults are `max_lost 5` and `min_hits 2`: a detection that exists for a
  single frame is never shown at all. `min_hits` cannot corroborate the first `min_hits` frames
  of a stream, so those are emitted as measured regardless — otherwise a single still-image
  source would print nothing.

  Measured on one synthetic harness with both versions linked against it (one face unless
  noted): face at the edge with alternating box geometry, 40 frames — **1.98 → 1.00**
  boxes/frame, doubled frames **39/40 → 0**; two faces 1.5 face-widths apart — **2.63 → 2.00**
  boxes/frame, peak **3 → 2**; target vanishes — ghost drawn **14 → 5** frames, embeddings
  **14 → 0**; false positive present for one frame — drawn **11 more frames → never**; motion
  through a 3-frame detection miss — boxes far from the truth **5 → 0**; box-centre error at
  7 px/frame motion **1.70 px mean / 2.92 peak, unchanged**; `detect_every 3` embeddings
  **1.06 → 0.39** per frame. On a 12-frame clip built from a real photo plus a one-frame false
  detection in the background, the old code drew 2 boxes and embedded 2 faces from frame 4 to
  the end; the new one draws 1, keeps the right label through the prediction-only tail, and
  embeds nothing there.

### Changed

- **The alignment fill lives on `FeatureExtractor`, not a library-wide global.** A global
  setter was called *after* the `FeatureDatabase` constructor, i.e. after registration —
  gallery features were built with one fill and queries with another, which is exactly the
  "registration and inference must preprocess identically" rule this project already had.
  Both paths take the same extractor, so they cannot disagree now: `align_detection` takes
  the fill as a parameter, `extract_face_feature(s)` read it from the extractor.
- **`align_detection` dropped its bbox fallback.** It was unreachable (`align_face` only fails
  on degenerate landmarks, which the eye-distance check rejects first) and, if it had run, it
  would have handed the embedder a crop outside the ArcFace convention — a silent score
  degradation with a different distribution than the gallery's. Degenerate landmarks mean an
  empty feature and an `Unknown` label again.
- **`copyMakeBorder` is now called with `cv::BORDER_ISOLATED`.** Without it, OpenCV fills the
  border from the *parent* `Mat` when the source is a submatrix and silently ignores the
  requested border type (verified on 4.13 with `BORDER_CONSTANT` returning parent pixels).
  `align_detection`'s ROI is such a submatrix, so a caller passing an ROI used to get pixels
  from outside the image it handed over.
- **The recognition-label loop is per face**: a local `label` replaces the `max_name`/
  `max_similar` pair that used to leak across iterations, and the dead `i < dets.size()`
  guard is gone (`extract_face_features` returns exactly one entry per detection, empty
  where alignment failed). Behaviour unchanged.
- Docs: `config.example.yml` regenerated with the new keys; the README no longer advertises
  the unused `openface.nn4.small2.v1.t7` leftover.

- `embedder.input_w/h` is now a *geometry* knob, not just a blob resize: the aligned crop is
  warped to exactly the size the extractor declares, instead of always 112×112 and being
  resampled again. `extract_face_feature(s)` take their output size from
  `FeatureExtractor::inputSize()`, so there is no second place where the 112 lives. At 112 the
  change is bit-identical (measured `maxabsdiff = 0` against the previous path on both
  identities), and a foreign embedder at its native shape works (opencv_zoo SFace, 128-d,
  self-match 2/2).
- Precedence is built-in defaults < `--config` file < command line; the
  `cpu|cuda|openvino` and `batch|nobatch` tokens are folded into the same ordered override
  list instead of carrying dedicated variables.
- `main()` is argument parsing and configuration only; the pipeline moved into
  `run_pipeline()`, with a single `cv::Exception` catch at the boundary.
- Documentation and the tuning table now refer to config keys instead of `main.cpp` lines.

---

- `Detector` no longer owns a `PriorBox`; it owns a `DetectorHead` resolved at construction, so
  adding a third layout is one class, not another config key. `PriorBox::decode` became `const`.

---

## v1.0.0 — 2026-10-24

### Fixed

- **Face alignment was a no-op.** `face_alignment` was called with the reference eye
  positions equal to the detected ones, so `scale = ref_dist / dist` evaluated to `0` and
  every embedded face was warped down to a point. Replaced with `align_face`, which fits a
  similarity transform (rotation + uniform scale + translation, closed-form least squares)
  from all five landmarks onto the standard ArcFace 112×112 reference template.
- **`PriorBox::decode` swapped two landmarks.** YuNet emits
  `[right_eye, left_eye, nose, mouth_left, mouth_right]`, but offsets 8/9 were read as
  `mouth_left` and 10/11 as `nose`. Detected by geometry: the "mouth" point sat vertically
  between the eyes and the mouth corners, at the eye midpoint horizontally. Landmark fit
  residuals went from 13–23 px to 3–5 px once corrected.
- **Unscaled detection coordinates when drawing.** `main` no longer left the camera frame
  at camera resolution while `draw()`/`putText()` still multiplied detector coordinates by
  `rfactor` (valid only for a `960×720` frame), so boxes landed in the wrong place with
  proportionally amplified motion. The frame is now resized to `display_shape` up front,
  which also keeps inference preprocessing identical to registration.
- **Tracker boxes leapt past the face.** Velocity was assigned the *total* displacement
  between two detections and then applied once per frame; a fresh track sat still for
  `detect_every` frames and then jumped the whole gap, overshot, lost IoU association and
  died — boxes flickered and lurched. Velocity is now estimated per frame
  (`Δcenter / frames_since_update`) with the anchor pinned to the last matched detection,
  tracks are advanced every frame so matching is temporally aligned, and the first
  estimate is not smoothed.
- **New faces were invisible for ~15 frames.** Track confirmation required 3 detection
  matches while detection itself ran every 5th frame. `min_hits` now defaults to 1.
- **`free()` used on a `new`-allocated object.** `FeatureDatabase`'s destructor called
  `free(similar_calculator)`, and `Similarity` had no virtual destructor. Now
  `std::unique_ptr<Similarity>` with `virtual ~Similarity() = default`.
- **`main` segfaulted with no arguments** by dereferencing `argv[1]` unguarded.
- **Registration never found any photos.** `cv::glob(path + name)` matched the directory
  itself rather than its contents; now `path + "/" + name + "/*"`.
- **Registration could mis-attribute features to the wrong person.** Directory listing
  assumed the first two entries were exactly `.` and `..` and paired `names[i + 2]` with
  `feature_database[i]`, which breaks on any extra dot-entry or readdir reordering. Now
  `list_person_dirs()` (dot/non-directory filtering + sorting) with explicit
  name→feature pairing.
- **`PriorBox::decode` trusted raw `float*` buffers**; input type and continuity are now
  checked, returning no detections on malformed tensors instead of reading out of bounds.

### Added

- **Face tracker** (`face_tracker.{hpp,cpp}`): IoU greedy matching + constant-velocity
  prediction, per-track IDs, and gap filling for frames where detection misses a face
  (occlusion), so boxes stay continuous.
- **Backend configuration** (`DNNConfig`): `./main <id> [cpu|cuda|openvino]`, with CPU as
  the zero-config default.
- **Any input source, not just a camera index**: the first argument is an integer camera
  index (no longer truncated to one digit) or anything `cv::VideoCapture` accepts — image
  file, video file, device path, URL/stream. For non-camera sources the window holds on the
  last frame instead of exiting instantly. Verified: a still image and a 3-frame MP4 both
  run through the full pipeline; a two-person composite resolves both identities correctly.
- **`scripts/get_models.sh`**: fetches the exact YuNet detector this project is built
  against (pinned to the upstream commit that shipped it — the old branch path 404s after
  upstream restructured) and verifies its sha256. Idempotent.
- `-h` / `--help`; unknown options now print usage instead of a bare message.
- **Batch embedding** (`FeatureExtractor::extract_batch`) — one forward pass for all faces
  in a frame. Auto-disabled on CPU targets because OpenCV's CPU backend runs the graph per
  sample and rebuilds internal blobs on batch-size changes (measured 1.31× *slower* on a
  realistic varying-face-count sequence); enabled automatically for GPU/NPU. Overridable
  via `[batch|nobatch]`. Results are bit-identical either way.
- **Pure-function alignment/extraction API**: `align_detection`,
  `extract_face_feature`, `extract_face_features` (the latter keeps
  `features[i] ↔ dets[i]` correspondence and picks batch vs per-face internally), replacing
  duplicated coordinate/index arithmetic in the call sites.
- Startup log of the number of enrolled people, for headless verification.

### Changed

- **Preprocessing now preserves aspect ratio**: `letterbox()` (in `utils.cpp`) scales a
  frame into the 960×720 canvas and centres it on black padding, replacing the straight
  stretch. Both paths use it — the live loop and `features_from_img` (registration) — so
  the two stay comparable. Downscales use `INTER_AREA`; upscaling a 4:3 camera frame is
  byte-for-byte the old behaviour.
  Measured (paired A/B, same 12 warps per identity, one run):
  within-identity 0.805 → **0.845**, between −0.019 → **−0.029**, margin 0.824 → **0.874**.
  Attribution: swapping only the interpolation (`INTER_LINEAR` → `INTER_AREA`) gave
  0.800 / 0.824, i.e. no gain — the improvement comes from not distorting the face.
  A two-person composite (its query feature is preprocessing-invariant) now matches its
  own identities at **0.959 / 0.843** where the stretched gallery gave 0.586 / 0.696,
  while wrong-identity scores stay near 0. Cost: 0.21 → 0.27 ms/frame.
  Consequence: enrollment features move (cosine 0.83 between the two conventions), but the
  gallery is rebuilt from photos at every startup, so nothing needs migrating.
- Failing to open the input source now exits with a non-zero status and names the source
  (previously it printed "Cannot open the camera." and returned success).
- `features_from_img` no longer mutates the caller's `cv::Mat` (it clones internally).
- The unused, unimplemented `FaceRecognition` shell class and `read_directory` were
  removed.
- `nms` rewritten with an explicit kept-vector instead of an `erase`/`remove_if`
  counter trick.
- Build: `cmake_minimum_required` 2.8 → 3.10, C++17 enabled, header no longer listed as a
  source file.
- **Recognition quality (augmentation A/B, true cosine, 12 warped variants per identity):**
  within-identity 0.820 → **0.848**, between-identity 0.534 → **−0.068**, margin
  0.286 → **0.916**. The old eye-only alignment produced badly aligned crops whose features
  looked spuriously similar across identities, which is why the `0.2` match threshold had
  so little headroom before.
- **Tracking accuracy (translation simulation, face moving 6 px/frame):** worst box-centre
  error 31.5 px → **5.9 px**; worst inter-frame box jump 35.1 px → **11.8 px**; no more
  dropped frames.

### Known limitations

Frames from any source are stretched to a fixed 960×720 (`blobFromImage` and the display
resize do not preserve aspect ratio, so portrait inputs lose detection quality); detection
runs at a fixed 160×120, so small/distant faces are missed; `O(N)` linear scan over enrolled
identities; a display is required for the only output path; and there are no automated tests.
The bundled sample data (2 identities × 1 photo) is a regression signal, not an accuracy
benchmark.
