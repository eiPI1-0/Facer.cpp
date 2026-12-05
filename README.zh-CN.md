**简体中文** · [English](README.md)

<div align="center">

<h1>Facer.cpp</h1>

<p><b>纯 C++17 的实时人脸检测 + 识别，只用你现成的 CPU。</b><br>
一个依赖（<code>opencv_dnn</code>）· 不用 dlib · 不用 TensorFlow · 不用 ONNX Runtime · 不用 Python · 不必有 GPU。</p>

<p>
<a href="https://github.com/eiPI1-0/Facer.cpp/actions/workflows/ci.yml"><img src="https://github.com/eiPI1-0/Facer.cpp/actions/workflows/ci.yml/badge.svg" alt="build: ubuntu-24.04, ctest"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache 2.0"></a>
<img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
<img src="https://img.shields.io/badge/OpenCV-4.x%20%C2%B7%205.1-5C3EE8.svg" alt="OpenCV 4.x and 5.1, dnn module">
<img src="https://img.shields.io/badge/dependencies-1%20%28OpenCV%29-brightgreen.svg" alt="One dependency">
<img src="https://img.shields.io/badge/ctest-8%20targets%20%C2%B7%201.1%20s-success.svg" alt="8 ctest targets">
<a href="https://github.com/eiPI1-0/Facer.cpp/stargazers"><img src="https://img.shields.io/github/stars/eiPI1-0/Facer.cpp?style=social" alt="Stars"></a>
</p>

<img src="docs/assets/hero.gif" width="640" alt="实时演示窗口的片段：两张脸被绿色框出，带 5 点关键点和身份标签，缓慢漂移，其中一张部分越过画面边缘；中段有一段检测丢失、框由预测接管的时刻">

<p><sub>上面每一帧都出自本仓库自己的流水线：检测 → 跟踪 → 对齐 → 提特征 → 匹配 → 绘制，
画面里的 <i>Inference time</i> 读数也是真实输出。做法是把两张公有领域的 NASA 官方肖像
<sup>(<a href="https://commons.wikimedia.org/wiki/File:Official_portrait_of_NASA_astronaut_Jessica_Meir_wearing_a_spacesuit_(jsc2025e078605_alt).jpg">1</a>,
<a href="https://commons.wikimedia.org/wiki/File:NASA_Administrator_Bill_Nelson_Official_Portrait_(NHQ202105170001).jpg">2</a>)</sup>
注册成 <code>alice</code> 和 <code>bob</code>，贴到素色背景上缓慢平移，让跟踪器的行为看得见：
第 31-35 帧有个小低谷，检测丢了一张脸，框改由匀速预测接着画，标签沿用最后一次**实测**帧的结果，
那几帧**没有**算特征；结尾处 <code>bob</code> 有一半身子出了右边缘。同一场景的静帧截图：
<a href="docs/assets/demo.jpg"><code>demo.jpg</code></a>。</sub></p>

</div>

| 代码量 | 体积 | 延迟 | 吞吐 | 误接受 |
|---|---|---|---|---|
| **9.9k** 行 C++17，56 个文件 | **7.3 MiB** 权重，112 MB RSS | 每张脸 **5.7 ms** | **135 req/s**（p50 74 ms，4 worker） | 610 人库里 **1.3%** |

检测、对齐、提特征、跟踪、匹配，外加 HTTP 服务和 JSON-RPC/MCP 服务——全部自己写的，全部
本机实测，全部只跑 CPU。

**CPU 是默认，不是上限。** `dnn.backend` 还接受 `cuda`、`opencl`、`opencl_fp16`、`vulkan`、`npu`
和 `openvino`：某个构建有没有这条路，启动时直接问库；不支持的 token 会当场停下，并告诉你重建
要开哪个 CMake 开关——绝不悄悄退回 CPU。批处理跟着后端走：GPU/NPU 目标上自动打开，CPU 上自动
关闭——那里它是一次实测的倒退（人脸数变化的帧序列上慢 1.31 倍）。（今天真正能走 GPU 的是带
对应插件的 4.x 构建：OpenCV 5.x 的图引擎目前会忽略 target，pipeline 会在 stderr 上讲明白——
实测特征与 `cpu` 逐位相同。详见[边界在哪，说清楚](#边界在哪说清楚)。）

---

## 快速开始

**依赖：** OpenCV 4.x **或** 5.x（带 `dnn` 模块）、C++17 编译器、CMake ≥ 3.10。就这些。
在 openSUSE Leap 16.0 + OpenCV 4.13.0 / 5.1.0、g++ 15.3、CMake 3.31.7 上测过——
两个版本的差别在这里：[OpenCV 版本差异](docs/models.md#which-opencv-version)。

```sh
# 1 —— 依赖（选一个）
sudo zypper install opencv-devel  # openSUSE
sudo apt install libopencv-dev    # Debian / Ubuntu
sudo dnf install opencv-devel     # Fedora
sudo pacman -S opencv             # Arch

# 2 —— 构建
git clone https://github.com/eiPI1-0/Facer.cpp
cd Facer.cpp && mkdir -p build && cd build && cmake .. && make

# 3 —— 模型与照片（都不进 git：权重和人脸照片不在本仓库分发）
cd .. && ./scripts/get_models.sh  # 检测器 + embedder + 活体网络，版本写死、sha256 校验 → build/models/
mkdir -p build/data/your_name     # 每人一个目录，照片数量不限
# ... 可选：MobileFaceNet 放到 build/models/mobilefacenet.onnx（A/B 对照的参考模型）

# 4 —— 跑
cd build && ./facer identify --image data/your_name/*.jpg
```

三个钉死的权重（检测器 + 默认 EdgeFace-XS embedder + 可选活体网络 MiniFASNet V2）由脚本下载
并校验 sha256，URL 钉死在 `scripts/get_models.sh` 里。**照片集不下载**：本仓库不分发人脸，也不为它能跑的每个模型背书
（默认 embedder 的许可证情况写在 [docs/models.md](docs/models.md)，这也是脚本只抓它、不抓
MobileFaceNet 的原因）。embedder 的契约（112×112 输入、512 维输出、ArcFace 式对齐），以及换模型
会悄悄改掉什么：[docs/models.md](docs/models.md)。
权重缺失、0 字节、或只是个 Git-LFS 指针文件，都会在进 ONNX 导入器之前拦下，附一句可以直接粘贴
执行的提示。

没有显示器也能用：`identify`、`serve`、`mcp` 都不需要图形界面，只有 `demo` 是 GUI。

---

## 命令一览

九个命令，一个二进制。

| 命令 | 做什么 |
|---|---|
| `./facer identify --image <path>` | 输入一张图，stdout 出 JSON，日志走 stderr |
| `./facer enroll --name <person> [--yes] <photo>…` | 先校验照片，再把这个人加进库 |
| `./facer serve [--port P] [--workers N]` | HTTP 服务 |
| `./facer mcp [--transport stdio\|http]` | 给 LLM 客户端用的 MCP 工具 |
| `./facer token --name <id>` | 签发一个 bearer 凭据，只显示一次 |
| `./facer compare <img-a> <img-b>` | 两张图主脸的余弦 |
| `./facer verify <img> --name <person>` | 退出码 1 = "不是"，2 = "没法回答" |
| `./facer evaluate <dataset>` | 在留出照片上测 1:1 与 1:N 的 FAR/FRR |
| `./facer demo <source>` | 交互窗口 |

`./facer 0` 仍然等于 `./facer demo 0`，所以旧写法继续可用。任何命令加 `--help` 都会打出完整参数表。

**活体检测（spoofing）默认关闭。** `--set spoof.enabled=1` 会给每张脸多跑一个网络（MiniFASNet V2：
每脸实测 **0.79 ms**，对比 embed 的 5.94 ms），JSON 里每张脸带一个 `liveness` 字段；demo 窗口里
被判假的脸画红框、标 `spoof 0.99`，身份标签压掉。默认阈值 `0.0` 就是上游的 argmax==Real；重放
校准如实写在 docs 里——包括随仓库发的历史肖像语料会把分数打成什么样。详见
[docs/spoofing.md](docs/spoofing.md)。

### `identify` —— stdout 只有 JSON，别的什么都没有

```
$ ./facer identify --image data/alice/meir.jpg
{"status":"ok","source":"data/alice/meir.jpg","image_size":[960,1200],"detector_input":[160,120],
 "timing_ms":{"detect":2.10,"embed":11.98,"total":14.08},
 "model":{"detector_model":"models/yunet_120x160.onnx","embedder_model":"models/edgeface_xs_gamma_06.onnx",
          "gallery_size":2},
 "faces":[{"index":0,"bbox":[432.3,202.0,147.1,165.8],"det_score":0.9999,"aligned":true,
           "matched":{"person_id":"alice","score":1.0},
           "top_k":[{"person_id":"alice","score":1.0}]}]}
```

退出码 0 也涵盖 *"没检测到脸"*（`"faces": []`）和 *"有脸但认不出"*（`"matched": null`）——
那是答案，不是失败。`bbox` 和关键点给的是**原图像素坐标**，不是检测器那个 160×120 的空间。
`verify` 是例外：它是认证判定，所以"不是"要非零退出。契约见 [docs/interfaces.md](docs/interfaces.md)。

### `serve` —— HTTP，过载时会说实话

```sh
./facer serve --port 8080 --workers 8
curl -X POST --data-binary @photo.jpg -H 'Content-Type: image/jpeg' localhost:8080/v1/identify
```

| 端点 | |
|---|---|
| `POST /v1/identify` | 原始图像 body **或** JSON，带 `top_k` / `min_score` / `include` / 逐请求检测器尺寸 |
| `POST /v1/embed` · `POST /v1/compare` | 512 维特征 · 两张图的余弦 |
| `GET /v1/people` | 已注册的 id —— 永远不给特征或照片 |
| `GET /healthz` · `GET /readyz` · `GET /metrics` | 探针和 Prometheus 文本；`/readyz` 带缓存状态和这个库的阈值估算 |

**每 worker 一条流水线，这既是并发模型，也是背压。** 超出容量时，等待只有一个端到端预算，
超了就返回 `503 + Retry-After`，不会无界排队。实测：140 req/s 的开环流量压到容量只有 98 req/s
的服务上，开丢弃 p50 稳在约 161 ms，不开丢弃就从 232 ms 一路涨到 2338 ms，**吞吐不变**。
健康探针不参与丢弃。另外，非回环 `--host` 配上空的 token 表会**直接拒绝启动**，`0.0.0.0` 不会
悄悄开成一扇没人守的门。
端点、缓存、鉴权、审计、`/metrics`、`deploy/`：[docs/serving.md](docs/serving.md)。

### `mcp` —— LLM 能调的四个只读工具

| 工具 | 返回 |
|---|---|
| `identify_faces` | 每张脸的 bbox、`matched` 或 `null`、排序后的候选 |
| `compare_faces` | 两张图各自最自信那张脸的余弦 |
| `list_people` | 已注册的人员 id |
| `get_face_crop` | 对齐后的 112×112 PNG |

工具跑在服务进程里，一次调用只花一次前向的开销，不用重新加载模型。**注册故意不做成工具**：
写进库的生物特征模板收不回来，不该让一个可能被提示注入的调用方够得着
（`tools/call enroll_person` → `-32602 unknown tool`）。模型实际读到的工具描述里，
`"matched": null` 就是*不知道*。[docs/mcp.md](docs/mcp.md)。

### `enroll` —— 纯本地，先校验再写入

```sh
./facer enroll --name alice --dry-run a.jpg b.jpg   # 只校验，不写任何东西（默认）
./facer enroll --name alice --yes a.jpg b.jpg       # 把可用的照片复制进 data/alice/
```

只复制里面含可用人脸的照片；已存在的文件不覆盖；`--name` 只准是一个安全的单段路径。
`serve` 和 `mcp` 都注册不了。

---

## 工作原理

```
摄像头 / 文件 ─▶ YuNet 检测器 ─▶ 5 点相似变换对齐 ─▶ EdgeFace-XS ─▶ 512 维
                  (160×120)        (对到 ArcFace 112×112 模板)          特征
                                            │
              FaceTracker：双门限关联、稳定 id、断帧填补（预测坐标，永不提特征）
                                            │
                     与 data/<person>/ 每人一条融合特征算余弦相似度
```

先验框解码、NMS、对齐变换、跟踪器、匹配器、HTTP 服务、MCP 服务，加上 JSON/base64/sha256
工具，全部在这个仓库里。每层同时是一个 CMake target：构建图**就是**架构，不是对架构的描述。

下面这几个决定都是花钱买来的：每条背后都有一轮测量，测出来的都是"最像正确答案的做法，
往往是错的"。

- **要对齐，不要裁剪。** 最小二乘相似变换对到 ArcFace 模板，关键点配对由拟合残差最低选出。
  正确配对落在 3–5 px RMS，每一种错误配对落在 16–23 px。
- **要 letterbox，不要拉伸。** 把非 4:3 的画面拉伸进检测器画布会把人脸压变形：修好之后
  同人余弦 0.805 → 0.845，分离裕度 0.824 → 0.874（这是 3 身份语料 —— 裕度的绝对值与语料强相关，
  所以只能在同一 run 里成对读，不要跨语料比较）；双人合成图匹配 0.959/0.843 而不是 0.586/0.696。
  插值不是原因（只换 `INTER_AREA`：0.800）；纵横比才是。
- **关联要用两道门限。** 到了画面边缘，单靠 IoU 留不住一张脸：整脸框和只剩可见部分的框，相邻帧
  IoU 实测只有 **0.37**。只用 0.45 的 IoU 门限，一张脸会裂成两条并行的轨迹。中心位移这道门限
  少不得；再加第三道 `dedup()`，"每张脸至多一条轨迹"才成为硬保证。
- **检测便宜，提特征贵。** 每张脸 0.93 ms 对 5.9 ms（MobileFaceNet 3.1 ms）。所以检测每帧都跑
  （`detect_every: 1`）；把它"优化"掉省不下多少，框误差却会从约 6 px 涨到约 18 px。
- **预测出来的框照画，但从不参与识别。** `TrackView::measured` 是一份契约：外推出的那张脸，关键点是
  "最后一次实测 + v·age" —— 画出来好看，拿来提特征就是垃圾，而且这份垃圾特征**看上去**完全正常。
- **`PriorBox::decode` 里那两道闸门拆不得。** 固定版本的 YuNet 导出，1076 个先验框里有 6 个算得
  不可靠，所以分数闸门写成 `!(score >= ignore)`，NaN 会被它挡下；再加一道几何闸门扔掉退化框，因为
  `iou_score` 被裁剪过，垃圾置信度能拼出一个 0.99。

最耗调试时间的几个坑（`cv::Size{width,height}` 的顺序、检测器空间的坐标、子矩阵上的
`copyMakeBorder`、余弦那份契约）：[docs/architecture.md](docs/architecture.md)。

---

## 实测数字

这台机器：16 核 x86_64，纯 CPU，OpenCV 4.13.0，`-O3`。每个数字都能用本文件和 `docs/` 里的命令
复现。OpenCV 版本本身就是测量条件的一部分：同一份源码在 5.1.0 上分数会差约 1e-3
（[为什么](docs/models.md#which-opencv-version)）。

| 流水线成本 | 实测 |
|---|---|
| 检测（YuNet，160×120） | **0.93 ms** |
| 提特征，每张脸 | **5.94 ms** EdgeFace-XS（MobileFaceNet 3.10 ms，4.13 构建上是 4.47 ms） |
| letterbox 到 960×720 | 0.27 ms |

| HTTP 服务（一张 1.3 MB JPEG，每请求新建连接） | 实测 |
|---|---|
| 4 worker | p50 **74 ms**，约 135 req/s |
| 8 worker | p50 100 ms，约 193 req/s —— 再往上 CPU 就是墙 |
| 相同请求，开启 SHA-256 结果缓存 | 205 → **1347 req/s** |

匹配阈值是个 **1:N** 的数，不是 1:1 的：单次比对的误接受率 p，放进 N 人的库里会按
1−(1−p)^(N−1) 放大——单次 2.8% 在 600 人库里就是接近 100%。推导和两次实测见
[docs/evaluation.md](docs/evaluation.md)，下面这几行是量出来的结果。

| 识别质量（LFW，生产路径，600 人库 —— 1:N 是留出集跑法，1:1 是官方 pair 协议） | 实测 |
|---|---|
| `recognize.thresh: 0.45` 下的误接受 | 600 人库里 **0.92%**（MobileFaceNet 1.83%） |
| 旧默认 `0.20` 下的同一个指标 | 600 人库里 **100%** |
| 1:1 EER / AUC，官方 6000 对 | EER **2.63%** @ t 0.209，AUC 0.9877（MobileFaceNet：2.53% @ t 0.156，AUC 0.9886） |
| 最佳 1:1 对准确率（fold 平均） | 98.37% @ t 0.30（MobileFaceNet 98.33% @ t 0.25） |

LFW 在这台机器上是一份原始打包的本地副本（`lfw/<Identity>/`，5749 个身份）。跑分的机器访问不到
`vis-www.cs.umass.edu`，语料是手工放进去的，上面每一行 LFW 数字也都是手跑的：CI 不抓任何权重。
复现：`./facer evaluate <path>/lfw --gallery-photos 2 --probe-photos 2 --limit 600 --workers 10`，
pair 协议再加 `--pairs <path>/pairs.txt`。两个 embedder 的几列来自同一批身份采样、同一批留出探针。
结论和之前那个 24 身份的公有领域语料一样：两个 embedder 在 0.45 下分不开（600 人库里 0.92% vs
1.83% 误接受，EER 都在 2.5-2.6%，AUC 0.9877 vs 0.9886）。现在这个默认模型的优势只在远尾：
"不是同一人"的相似度均值低得多，代价是每张脸贵 1.9 倍。0.45 没有重新调，是因为在这台机器上，
没有任何测量能在任何阈值上把两个模型分开。没依据就去挪阈值，那个数就成了信仰。

| 构建与检查 | 实测 |
|---|---|
| 干净构建，`-j16` | **23 s** |
| `ctest`（8 个 target） | **1.1 s** —— 且不需要任何模型权重 |
| 改一个子命令后的重编译 | 1.4 – 1.9 s |

**自己验一遍**（三条命令，不需要摄像头）：

```sh
cd build && ctest --output-on-failure        # 闸门、跟踪器、准入、评估、预处理、活体、后端 token、分层

./facer serve --port 8080 --workers 4 &       # 两个都在 build/ 里跑
python3 ../scripts/stress.py 8080 8 50 photo.jpg    # keep-alive 压测：qps、p50/p90/p99

./facer evaluate /path/to/dataset --gallery-photos 2 --probe-photos 2 --workers 8
```

1:1 和 1:N 之间的换算、两次 LFW run，以及为什么 1:1 的数字（EER，或任何增强测试）不能直接
拿来定 1:N 服务的阈值：[docs/evaluation.md](docs/evaluation.md)。

---

## 工程细节，每条都带出处

一个识别器有意思的地方，不在顺利跑通时好不好看，而在它**拒绝偷偷做什么**。表里每一行是一条
性质，后面是让它一直成立的那个机制。

| 性质 | 由什么保证 |
|---|---|
| 一条 `matched` 答案说的是**你的**库，不是一个裸余弦：阈值对*刚加载的那个库*的效果在启动时算出来、写进日志告警，`/readyz` 上也答 | `check_recognize_threshold` + **一个**共享编码器（`recognize_audit_fields`，`src/app/api.cpp`）同时供给启动审计行和 `/readyz`；尾部不可测时给 `null` 并附上可证明的下界 |
| 准确率声明来自库从未见过的照片 | `./facer evaluate <dataset>`；报告里的数字本身在 `tests/evaluation.cpp` 里被断言 |
| `nan` 分数和幻影框到不了客户端，哪怕固定版本的检测器 1076 个先验框里有 6 个算得不稳 | `PriorBox::decode` 里两道承重的闸门；在 `tests/decode_gates.cpp` 里做过变异测试 |
| 过载在**一个**端到端预算内返回 `503 + Retry-After`，永不无界排队；探针永不被丢弃 | 两个等待点共用一份准入预算（`src/serve/admission.hpp`、`timed_queue.hpp`）；计数在 `tests/admission.cpp` 里被断言 |
| 检测器这一帧没看见的脸不能获得标签 | `TrackView::measured` 契约；标签按轨迹 id 缓存，每个实测帧都覆盖 —— **包括**覆盖成"没匹配" |
| 可能被提示注入的调用方注册不了生物特征模板 | MCP 暴露四个只读工具；`tools/call enroll_person` → `-32602` |
| 落盘凭据对读到它的人无用 | token 只以 SHA-256 存储、常量时间比较、由 32 字节 CSPRNG 签发；非回环绑定配空 token 表直接拒绝启动（`./facer token`） |
| 审计日志里永远没有生物特征 | 请求行只带 `method`/`path`/`status`/`ms`/`caller`/`bytes`——不带图像字节、特征或姓名；`401` 即使在 `--quiet` 下也记 |
| 每个可调项只声明一次 | `knobs()` 表生成文件解析、`--set`、范围校验、`--dump-config` 和 `config.example.yml`；配置文件里的未知键 = 警告 + 最近名字建议，`--set` 里的未知键 = 硬停 |
| 架构不会悄悄长回一团乱麻 | `layers` 这个 ctest target：向上包含、非限定项目包含，或有 `.cpp` 没进 `CMakeLists.txt`，构建就失败 |

---

## 一屏看完配置

优先级是 **内置默认 < `--config` 文件 < 命令行**，`./facer --dump-config` 打出整张表（含默认值和注释）。

| 键 | 默认 | 什么时候你会动它 |
|---|---|---|
| `recognize.thresh` | `0.45` | 匹配阈值 —— 一个**依赖库大小**的数，算术见 [docs/evaluation.md](docs/evaluation.md) |
| `detector.input_w/h` | `160×120` | 调大能买到小脸/远脸的召回，成本大致按平方增长 |
| `detector.conf_thresh` / `nms_thresh` | `0.6` / `0.3` | 检测灵敏度和框抑制 |
| `tracker.iou` / `dist_ratio` | `0.30` / `0.60` | 两道关联门限 |
| `tracker.detect_every` / `max_lost` / `min_hits` | `1` / `5` / `2` | 检测节奏与轨迹生命周期 |
| `align.border` | `constant` | 边缘被裁的脸，对齐窗口怎么填 |
| `display.rfactor` | `6` | 显示画布 = 检测器输入 × 6（也就是 letterbox 的目标尺寸） |
| `spoof.enabled` / `spoof.thresh` | `0` / `0.0` | 活体判定——`0.0` 就是上游的 argmax==Real；重放校准还没做，见 [docs/spoofing.md](docs/spoofing.md) |
| `log.sink` / `log.level` | `stderr` / `warn` | 审计行忽略级别；只有 `sink: off` 能让它们安静 |
| `paths.root` / `data_dir` / `gallery_index` | cwd / `./data/` / `./gallery.idx` | 资源解析和持久化特征索引 |

坏输入会当场响：值越界或类型不对，运行直接停，并指出 `file:line` 和允许范围。
[docs/configuration.md](docs/configuration.md)。

---

## 边界在哪，说清楚

- **二进制里没有 TLS，也没有反向代理。** `serve` 默认只绑 `127.0.0.1`；在它前面终止 TLS。
  `deploy/nginx` 给了示例。
- **GPU 后端不支持就拒绝，不装样子。** `dnn.backend` 接受
  `cpu | cuda | openvino | npu | opencl | opencl_fp16 | vulkan`，一个 token 就是一对
  `(backend, target)`，所以 `openvino` 和 `npu` 是同一个引擎换个设备。"这个 OpenCV 构建里有没有它"
  当场问 `cv::dnn::getAvailableTargets()`，不抄硬编码表。本项目的 OpenCV 没编 CUDA / OpenVINO 插件，
  所以 `cuda`、`openvino`、`npu` 直接不跑，并说出要开哪个 CMake 开关（`-DWITH_CUDA=ON` 等），
  不会背着你退回 CPU。Vulkan 是编进来了（5.1.0 用 `-DWITH_VULKAN=ON` 重编过），所以 `vulkan` 会被
  **接受**——但 OpenCV 5.x 的图引擎会把这个 target 忽略掉：实测特征逐位相同，每张脸的开销和 `cpu`
  一样（`cos = 1.0000000`，5.99 vs 6.07 ms），这时 pipeline 会在 stderr 上讲明白，不让你把一次 CPU
  运行当成 GPU 成绩。还有一层：5.1 的 `libopencv_dnn` 里根本没有 VKCOM 的 layer 代码（4.13 的构建
  里有），所以 5.x 上那个 `[VULKAN]` 说的是核心带了 Vulkan HAL，dnn 并没有对应的执行路径。
  测过、敢当真的默认只有 CPU。`backend_tokens` 这个 ctest target 钉死了词表、映射、
  "支持与否 == 库怎么回答"和拒绝那条路。
- **模板不加密存储。** `gallery.idx` 是明文 512 维向量加姓名，权限 `0600`；缓解手段是文件模式和
  那个能关掉缓存的开关 —— 不是一个安全承诺。
- **注册没有走网络的入口**，MCP 里也没有注册工具。
- **检测固定在 160×120**，很小或很远的脸会漏；没有金字塔，也没有切片。要换召回，就在每次请求里单独
  指定 `detector_input`。
- **识别是 O(N) 全扫**，而大 N 下真正的天花板是准确率不是算力：610 人库要做到 FAR = 1e-3，阈值
  得抬到约 0.71，那已经会拒掉 29% 的真脸。几千人的库要的是更强的 embedder，不是更快的索引。
- **准确率声明不出实测范围。** README 截图和文档示例用的库只有两个身份、各一张照片（公有领域的
  NASA 肖像，注册成 `alice` 和 `bob`），那是回归信号，不是基准。仓库里不带任何带标注的人脸数据集，
  每个准确率数字都是 `./facer evaluate` 手跑出来的 LFW 结果。
- **CI 只覆盖不需要权重的那一半，而且只在 OpenCV 4.x 上。** `.github/workflows/ci.yml` 在
  ubuntu-24.04 上用发行版的 OpenCV 4.x 构建，跑那八个 `ctest` target，外加配置 dump 和 CLI 两个守卫：
  不抓权重、不放照片、不联网，所以它不证明任何关于准确率或延迟的事。那些数字保持手跑，命令都写在
  仓库里，读的人可以自己复现，不必选择相信。5.x 也是同样办法验的：手工对 5.1.0 构建、运行——要在
  CI 里覆盖它，等于每个 job 先把 OpenCV 编一遍。没有 linter，也没有格式化配置。

完整清单，以及每条背后的测量：[docs/limitations.md](docs/limitations.md)。

---

## 文档

这个文件的前半部分是主张和证据，展开的内容都在 `docs/` 里，守同一条规矩：每条声明都写明
背后那个测量。

| | |
|---|---|
| [docs/interfaces.md](docs/interfaces.md) | `identify` · `compare` · `verify` · `demo` —— 参数、退出码契约，以及为什么 `verify` 在"不是"时非零退出 |
| [docs/serving.md](docs/serving.md) | `serve` —— 端点、请求级检测器尺寸、结果缓存、一份容量预算和丢弃换来什么（有实测）、鉴权、审计、`/metrics`、`deploy/` |
| [docs/mcp.md](docs/mcp.md) | 四个 MCP 工具及其 schema，以及为什么注册故意不做成工具 |
| [docs/models.md](docs/models.md) | 两个固定的 ONNX 导出（sha256、上游 commit）、换模型会悄悄改变什么、两种 YuNet 头的互测 |
| [docs/configuration.md](docs/configuration.md) | 优先级、扁平文件格式、坏输入、`paths.root`、注册语义、库索引、完整的旋钮表 |
| [docs/evaluation.md](docs/evaluation.md) | 1:1 与 1:N 的算术、两次互不重叠身份的 LFW run、`unreachable` 与测量分辨率、启动自检怎么估 FAR |
| [docs/architecture.md](docs/architecture.md) | 分层链与命名空间规则、真正花过调试时间的坑、一次改动怎么验证 |
| [docs/spoofing.md](docs/spoofing.md) | 可选的活体网络：3-logit 导出意味着什么、分数怎么算、每脸实测开销、线协议字段，以及校准状态（含还没做的那一半） |
| [docs/limitations.md](docs/limitations.md) | 完整清单，包括固定检测器导出不可靠的最后一层，以及 `PriorBox::decode` 怎么把它关住 |

---

## 部署

| | |
|---|---|
| `deploy/Dockerfile` | 多阶段：构建阶段带 `opencv-devel`，运行阶段只带一个 `libopencv` 和二进制；非 root，资源和索引在 volume 上 |
| `deploy/systemd/facer@.service` | `systemctl start facer@{1..4}` —— 四个进程、一个端口，`--reuseport` 让内核分发连接 |
| `deploy/nginx/facer.conf` | TLS 终止；`/metrics` 限制在私有网段 |

**横向加，不是纵向加**：一个进程已经吃满所有核（每 worker 一条流水线），能加的维度是进程数，
改一个 flag 就行——没有协调者，也不共享内存。验证过：两个进程同一个端口，`ss -lnt` 里两行
`LISTEN`，60 个请求在访问日志里分成 21 / 39。

---

## 目录、构建、验证

```
src/common → src/core → src/app → src/serve → src/cli        (src/main.cpp 在最上面)
```

`src/` 是唯一的源码根：一条 include 就写明它够到哪一层（`#include "core/engine.hpp"`），而且只准
往下够。每层是一个 CMake target，构建图**就是**架构。`scripts/check_layers.py`（ctest target
`layers`）在出现向上包含、非限定项目包含、或者某个 `src/**/*.cpp` 没进 `CMakeLists.txt` 时让构建失败。
第 0-3 层共用一个 `facer` 命名空间，只有 `src/cli/` 和入口点在外面。

```sh
cd build && ctest --output-on-failure     # 8 个 target，1.1 s，不需要权重
./facer --help                             # 所有命令；'--dump-config' 给出所有旋钮
```

欢迎贡献——尤其是**推翻**上面某个数字的测量，以及一个能在 `tests/` 里钉住的 bug。
`docs/architecture.md` 结尾是作者自己用的验证流程。

## 变更

这个版本修了什么、加了什么、量了什么，见 [CHANGELOG.md](CHANGELOG.md)（更早的在 `git log` 里；
发布有 tag，最新 `v1.6.0`）。

## 许可证

Apache License 2.0——见 [LICENSE](LICENSE)。模型权重是第三方作品，各有各的条款，分发之前
先看上游仓库的说明。