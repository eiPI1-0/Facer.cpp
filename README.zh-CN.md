**简体中文** · [English](README.md)

<div align="center">

<h1>Facer.cpp</h1>

<p><b>纯 C++17 的实时人脸检测 + 识别，跑在你已经有的 CPU 上。</b><br>
一个依赖（<code>opencv_dnn</code>）· 不用 dlib · 不用 TensorFlow · 运行时不用 ONNX Runtime · 运行时不用 Python · 不用 GPU。</p>

<p>
<a href="https://github.com/eiPI1-0/Facer.cpp/actions/workflows/ci.yml"><img src="https://github.com/eiPI1-0/Facer.cpp/actions/workflows/ci.yml/badge.svg" alt="build: ubuntu-24.04, ctest"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache 2.0"></a>
<img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
<img src="https://img.shields.io/badge/OpenCV-4.x%20%C2%B7%205.1-5C3EE8.svg" alt="OpenCV 4.x and 5.1, dnn module">
<img src="https://img.shields.io/badge/dependencies-1%20%28OpenCV%29-brightgreen.svg" alt="One dependency">
<img src="https://img.shields.io/badge/ctest-7%20targets%20%C2%B7%200.9%20s-success.svg" alt="7 ctest targets">
<a href="https://github.com/eiPI1-0/Facer.cpp/stargazers"><img src="https://img.shields.io/github/stars/eiPI1-0/Facer.cpp?style=social" alt="Stars"></a>
</p>

<img src="docs/assets/hero.gif" width="640" alt="实时演示窗口的片段：两张脸被绿色框出，带 5 点关键点和身份标签，缓慢漂移，其中一张部分越过画面边缘；中段有一段检测丢失、框由预测接管的时刻">

<p><sub>上面每一帧都是本仓库自己这条流水线的真实输出 —— 检测 → 跟踪 → 对齐 → 提特征 → 匹配 → 绘制 ——
包括画面上的 <i>Inference time</i> 读数。这段动图是把两张公有领域的 NASA 官方肖像
<sup>(<a href="https://commons.wikimedia.org/wiki/File:Official_portrait_of_NASA_astronaut_Jessica_Meir_wearing_a_spacesuit_(jsc2025e078605_alt).jpg">1</a>,
<a href="https://commons.wikimedia.org/wiki/File:NASA_Administrator_Bill_Nelson_Official_Portrait_(NHQ202105170001).jpg">2</a>)</sup>
注册成 <code>alice</code> 和 <code>bob</code>，贴到中性背景上缓慢平移拍成的，所以能看见跟踪器在工作：
第 31–35 帧是一次轻微的下沉，检测丢了一张脸，它的框由匀速预测接管，标签沿用最后一次**实测**帧的结果，
那几帧**没有**计算特征；到末尾 <code>bob</code> 有一半越出右边缘。同一场景的一帧清晰截图：
<a href="docs/assets/demo.jpg"><code>demo.jpg</code></a>。</sub></p>

</div>

| 代码量 | 体积 | 延迟 | 吞吐 | 误接受 |
|---|---|---|---|---|
| **9.9k** 行 C++17，56 个文件 | **7.3 MiB** 权重，112 MB RSS | 每张脸 **5.7 ms** | **135 req/s**（p50 74 ms，4 worker） | 610 人库里 **1.3%** |

检测 → 对齐 → 提特征 → 跟踪 → 匹配，外加一个 HTTP 服务和一个 JSON-RPC/MCP 服务 ——
全部写在这里，全部在这里实测，全部只用 CPU。

---

## 这个项目存在的理由：那一个数字

GitHub 上有一千个人脸识别 demo。几乎全都停在 *"这是余弦相似度"* —— 一个 **1:1** 的数 ——
然后配上一个从某位作者自己的照片里挑出来的阈值。而你真正要部署的是 **1:N**：拿查询跟库里所有人
算一遍，取最大值。两者差**两个数量级**，而且失效是无声的。

用出厂默认 embedder 在 LFW 上实测 —— 600 个身份，每人 2 张注册、2 张留出，于是 1:N 的库是 600 人，
1:1 的尾部建立在 144 万对冒充样本上（`./facer evaluate <path>/lfw --gallery-photos 2 --probe-photos 2 --limit 600`）：

| 逐对阈值 | 1:1 误接受 | 1:N 误接受（600 人库） |
|---|---|---|
| `0.20` —— 这个项目曾经发布的默认值 | 2.8% | **100% 的陌生人都会匹配到某个人** |
| **`0.45` —— 现在的默认值** | 1.0e-5 | **0.92%** |

一次误接受不抛错、不返回 503、不带来任何延迟尖峰。**它和成功长得一模一样。** 所以本仓库把工作点
当作产品的一部分：

- `./facer evaluate <dataset>` 在库**从未见过**的照片上同时测 1:1 与 1:N 的 FAR/FRR，低于自己测量
  分辨率时打印 `unreachable`，而不是一个自信的数字。
- `serve` 和 `mcp` 会估算当前阈值**对它刚加载的那个库**意味着什么，太松时在启动日志里告警，并在
  `/readyz` 上回答同一组数 —— 尾部不可测时给 `null`（外加这个库能证明的下界），绝不给一个让人
  安心的 `0.0`。
- 仓库里其他一切也按这个标准要求自己：下面每一条声明都指明了那个让它保持为真的测试、启动检查或端点。

准确率属于模型。本仓库添加的东西是：**这个数字是真的**。

---

## 快速开始

**依赖：** OpenCV 4.x **或** 5.x（带 `dnn` 模块）、C++17 编译器、CMake ≥ 3.10。就这些。
在 openSUSE Leap 16.0 + OpenCV 4.13.0 / 5.1.0、g++ 15.3、CMake 3.31.7 上测过 ——
两者真正不同的地方在这里：[OpenCV 版本差异](docs/models.md#which-opencv-version)。

```sh
# 1 —— 依赖（选一个）
sudo zypper install opencv-devel  # openSUSE
sudo apt install libopencv-dev    # Debian / Ubuntu
sudo dnf install opencv-devel     # Fedora
sudo pacman -S opencv             # Arch

# 2 —— 构建
git clone https://github.com/eiPI1-0/Facer.cpp
cd Facer.cpp && mkdir -p build && cd build && cmake .. && make

# 3 —— 资源（被 gitignore：权重和人脸照片不在本仓库分发）
cd .. && ./scripts/get_models.sh  # 固定版本的检测器 + 默认 embedder，sha256 校验 → build/models/
mkdir -p build/data/your_name     # 每人一个目录，照片数量不限
# ... 可选：MobileFaceNet 放到 build/models/mobilefacenet.onnx（A/B 对照用的参考模型）

# 4 —— 跑
cd build && ./facer identify --image data/your_name/*.jpg
```

两个固定权重（检测器 + 默认的 EdgeFace-XS embedder）由脚本自动下载并校验和，URL 死写在
`scripts/get_models.sh` 里。**你的照片集不下载** —— 本仓库不分发人脸，也不为它能跑的每个模型的
许可证背书（默认 embedder 的许可证状况写在 [docs/models.md](docs/models.md) 里，这也正是脚本只抓
它、不抓 MobileFaceNet 的原因）。embedder 的契约（112×112 输入、512 维输出、ArcFace 式对齐）以及
换模型会悄悄改变什么：[docs/models.md](docs/models.md)。
缺失、0 字节或 Git-LFS 指针文件都会在 ONNX 导入器启动之前被拦下，并给一句能直接粘的、关于工作
目录的提示。

没有显示器？`identify`、`serve`、`mcp` 都是无头（headless）的。窗口（`demo`）是唯一的 GUI 路径。

---

## 你拿到什么

九个命令，一个二进制。

| 命令 | 做什么 |
|---|---|
| `./facer identify --image <path>` | 一张图进，JSON 到 stdout，日志到 stderr |
| `./facer enroll --name <person> [--yes] <photo>…` | 先校验照片，再把这个人加进库 |
| `./facer serve [--port P] [--workers N]` | HTTP 服务 |
| `./facer mcp [--transport stdio\|http]` | 给 LLM 客户端用的 MCP 工具 |
| `./facer token --name <id>` | 签发一个 bearer 凭据，只显示一次 |
| `./facer compare <img-a> <img-b>` | 两张图主脸的余弦 |
| `./facer verify <img> --name <person>` | 退出码 1 = "不是"，2 = "没法回答" |
| `./facer evaluate <dataset>` | 在留出照片上测 1:1 与 1:N 的 FAR/FRR |
| `./facer demo <source>` | 交互窗口 |

`./facer 0` 仍然等于 `./facer demo 0`，所以旧写法继续可用。任何命令加 `--help` 都会打出完整参数表。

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

退出码 0 也覆盖 *"没脸"*（`"faces": []`）和 *"有脸但认不出"*（`"matched": null`）—— 那些是答案，
不是失败。`bbox` 和关键点返回的是**原图像素坐标**，不是检测器的 160×120 空间。`verify` 是例外：
它是一个认证判定，所以"不是"要非零退出。契约：[docs/interfaces.md](docs/interfaces.md)。

### `serve` —— HTTP，以及会明说过载的过载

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

**每 worker 一条流水线，这既是并发模型也是背压。** 超出容量时，一个端到端预算给出
`503 + Retry-After`，而不是无界排队 —— 实测：140 req/s 的开环压到 98 req/s 的服务上，带丢弃时
p50 稳定在约 161 ms，不带丢弃时从 232 涨到 2338 ms，而**吞吐不变**。健康探针豁免。
并且：非回环 `--host` 配空的 token 表会**拒绝启动**，所以 `0.0.0.0` 不可能变成一扇没人守的门。
端点、缓存、鉴权、审计、`/metrics`、`deploy/`：[docs/serving.md](docs/serving.md)。

### `mcp` —— 四个 LLM 可以调用的只读工具

| 工具 | 返回 |
|---|---|
| `identify_faces` | 每张脸的 bbox、`matched` 或 `null`、排序后的候选 |
| `compare_faces` | 两张图各自最自信那张脸的余弦 |
| `list_people` | 已注册的人员 id |
| `get_face_crop` | 对齐后的 112×112 PNG |

在进程内，所以一次工具调用只花一次前向，而不是一次冷启动的模型加载。**注册故意不做成工具** ——
写一份生物特征模板是不可撤回的，所以它不能被一个可能被提示注入的调用方触达
（`tools/call enroll_person` → `-32602 unknown tool`）。模型真正读到的那段工具描述里，
`"matched": null` 被定义为*未知*。[docs/mcp.md](docs/mcp.md)。

### `enroll` —— 纯本地，先校验再写入

```sh
./facer enroll --name alice --dry-run a.jpg b.jpg   # 只校验，不写任何东西（默认）
./facer enroll --name alice --yes a.jpg b.jpg       # 把可用的照片复制进 data/alice/
```

只复制含可用人脸的照片，已存在的文件永不被覆盖，`--name` 被限制为单个安全的路径分量。
`serve` 和 `mcp` 都不能注册。

---

## 它怎么工作

```
摄像头 / 文件 ─▶ YuNet 检测器 ─▶ 5 点相似变换对齐 ─▶ EdgeFace-XS ─▶ 512 维
                  (160×120)        (对到 ArcFace 112×112 模板)          特征
                                            │
              FaceTracker：双门限关联、稳定 id、断帧填补（预测坐标，永不提特征）
                                            │
                     与 data/<person>/ 每人一条融合特征算余弦相似度
```

先验框解码、NMS、对齐变换、跟踪器、匹配器、HTTP 服务、MCP 服务，以及 JSON/base64/sha256 工具，
全部在本仓库里。每一层同时也是一个 CMake target —— 构建图就是架构，而不是架构的说明。

这里有若干个决定是**付了学费的**：它们都以一次"显而易见的那种答案其实是错的"测量为代价。

- **要对齐，不要裁剪。** 最小二乘相似变换对到 ArcFace 模板，关键点配对由拟合残差最低选出。
  正确配对落在 3–5 px RMS，每一种错误配对落在 16–23 px。
- **要 letterbox，不要拉伸。** 把非 4:3 的画面拉伸进检测器画布会把人脸压变形：修好之后
  同人余弦 0.805 → 0.845，分离裕度 0.824 → 0.874（这是 3 身份语料 —— 裕度的绝对值与语料强相关，
  所以只能在同一 run 里成对读，不要跨语料比较）；双人合成图匹配 0.959/0.843 而不是 0.586/0.696。
  插值不是原因（只换 `INTER_AREA`：0.800）；纵横比才是。
- **两个关联门限，不是一个。** 单靠 IoU 门限无法在画面边缘把一张脸保持在一起：整脸框与仅可见部分
  框的相邻帧 IoU 实测只有 **0.37**。用 0.45 的单一 IoU 门限时，一张脸会变成两条永久的轨迹。
  中心位移门限是承重的，第三道 `dedup()` 让"每张脸至多一条轨迹"成为硬性质。
- **检测便宜，提特征不便宜。** 每张脸 0.93 ms 对 5.9 ms（MobileFaceNet 是 3.1 ms）。所以检测每帧都跑
  （`detect_every: 1`），把它"优化"掉几乎什么都省不下，框误差却从约 6 px 涨到约 18 px。
- **预测出来的框照画，但永不参与识别。** `TrackView::measured` 是一个契约：外推出来的脸的关键点是
  "最后一次实测 + v·age" —— 画着好看，用来提特征就是垃圾，而这份垃圾特征**看上去**完全正常。
- **`PriorBox::decode` 里的两道闸门是承重的。** 固定的 YuNet 导出在它 1076 个先验里有 6 个算得不可靠，
  所以分数闸门写成 `!(score >= ignore)` —— NaN 会**不通过**它 —— 再加一道几何闸门丢掉退化框，
  因为 `iou_score` 被裁剪过，垃圾置信度能伪造出一个 0.99。

最费调试时间的那些坑（`cv::Size{width,height}` 的顺序、检测器空间坐标、子矩阵上的 `copyMakeBorder`、
余弦那份契约）：[docs/architecture.md](docs/architecture.md)。

---

## 实测数字

这台机器：16 核 x86_64，纯 CPU，OpenCV 4.13.0，`-O3`。每个数字都能用本文件和 `docs/` 里的命令复现。
OpenCV 版本是测量的一部分：同一份源码在 5.1.0 上分数会差约 1e-3（[为什么](docs/models.md#which-opencv-version)）。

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

| 识别质量（LFW，生产路径，600 人库 —— 1:N 是留出集跑法，1:1 是官方 pair 协议） | 实测 |
|---|---|
| `recognize.thresh: 0.45` 下的误接受 | 600 人库里 **0.92%**（MobileFaceNet 1.83%） |
| 旧默认 `0.20` 下的同一个指标 | 600 人库里 **100%** |
| 1:1 EER / AUC，官方 6000 对 | EER **2.63%** @ t 0.209，AUC 0.9877（MobileFaceNet：2.53% @ t 0.156，AUC 0.9886） |
| 最佳 1:1 对准确率（fold 平均） | 98.37% @ t 0.30（MobileFaceNet 98.33% @ t 0.25） |

LFW 是本机的一份原始打包副本（`lfw/<Identity>/`，5749 个身份）—— 这些数字所在的机器访问不到
`vis-www.cs.umass.edu`，所以语料是手工提供的，上面每一行 LFW 都是手工跑的：CI 不抓任何权重。
复现：`./facer evaluate <path>/lfw --gallery-photos 2 --probe-photos 2 --limit 600 --workers 10`，
pair 协议加 `--pairs <path>/pairs.txt`；两个 embedder 的列来自**同一个**身份采样和同一批留出探针。
在 LFW 上，和在那个 24 身份的公有领域语料上一样，两个 embedder 在 0.45 下分不开（600 人库里
0.92% vs 1.83% 误接受，EER 都是 2.5-2.6%，AUC 0.9877 vs 0.9886）—— 现默认模型的优势只是远尾的
冒充均值更低，代价是每张脸 1.9 倍。这也正是 0.45 **没有**重新调过的原因：这台机器上没有任何测量
能在任何阈值上把两个导出分开，而为一个你无法证明的尾部编一个数，正是一个阈值变成迷信的方式。

| 构建与检查 | 实测 |
|---|---|
| 干净构建，`-j16` | **23 s** |
| `ctest`（7 个 target） | **0.9 s** —— 且不需要任何模型权重 |
| 改一个子命令后的重编译 | 1.4 – 1.9 s |

**自己验一遍**（三条命令，不需要摄像头）：

```sh
cd build && ctest --output-on-failure        # 闸门、跟踪器、准入、评估、预处理、后端 token、分层

./facer serve --port 8080 --workers 4 &       # 两个都在 build/ 里跑
python3 ../scripts/stress.py 8080 8 50 photo.jpg    # keep-alive 压测：qps、p50/p90/p99

./facer evaluate /path/to/dataset --gallery-photos 2 --probe-photos 2 --workers 8
```

1:1 与 1:N 之间的算术、两次 LFW run，以及为什么一个 1:1 的数（EER，或任何数据增强 harness）
永远不能用来挑一个 1:N 外壳会用的阈值：[docs/evaluation.md](docs/evaluation.md)。

---

## 工程细节，附带凭证

一个识别器有意思的地方不是happy path，而是它**拒绝悄悄做什么**。每一行是一条性质，以及那个让它
保持为真的东西。

| 性质 | 由什么保证 |
|---|---|
| 一个 `matched` 答案是**你的**库的陈述，不是一个裸余弦：阈值对*刚加载的那个库*的效果在启动时算出、写进日志告警，并在 `/readyz` 上回答 | `check_recognize_threshold` + **一个**共享编码器（`recognize_audit_fields`，`src/app/api.cpp`）同时供给启动审计行和 `/readyz`；尾部不可测时给 `null` 并附上可证明的下界 |
| 准确率声明来自库从未见过的照片 | `./facer evaluate <dataset>`；报告里的数字本身在 `tests/evaluation.cpp` 里被断言 |
| `nan` 分数或幻影框到不了客户端，即使固定版本的检测器在它 1076 个先验里有 6 个算得不可靠 | `PriorBox::decode` 里两道承重的闸门；在 `tests/decode_gates.cpp` 里做过变异测试 |
| 过载在**一个**端到端预算内返回 `503 + Retry-After`，永不无界排队；探针永不被丢弃 | 两个等待点共用一份准入预算（`src/serve/admission.hpp`、`timed_queue.hpp`）；计数在 `tests/admission.cpp` 里被断言 |
| 检测器这一帧没看见的脸不能获得标签 | `TrackView::measured` 契约；标签按轨迹 id 缓存，每个实测帧都覆盖 —— **包括**覆盖成"没匹配" |
| 可能被提示注入的调用方无法注册生物特征模板 | MCP 暴露四个只读工具；`tools/call enroll_person` → `-32602` |
| 落盘凭据对读到它的人无用 | token 只以 SHA-256 存储、常量时间比较、由 32 字节 CSPRNG 签发；非回环绑定配空 token 表直接拒绝启动（`./facer token`） |
| 审计轨迹里永远没有生物特征 | 请求行只带 `method`/`path`/`status`/`ms`/`caller`/`bytes` —— 永不带图像字节、特征或姓名；`401` 即使在 `--quiet` 下也被审计 |
| 每个可调项只声明一次 | `knobs()` 表生成文件解析、`--set`、范围校验、`--dump-config` 和 `config.example.yml`；配置文件里的未知键 = 警告 + 最近名字建议，`--set` 里的未知键 = 硬停 |
| 架构不会悄悄退回一团乱麻 | `layers` 这个 ctest target 会在向上包含、非限定项目包含，或某个 `.cpp` 不在 `CMakeLists.txt` 里时构建失败 |

---

## 一屏看完配置

优先级是 **内置默认 < `--config` 文件 < 命令行**，`./facer --dump-config` 打出整张表（含默认值和注释）。

| 键 | 默认 | 什么时候你会动它 |
|---|---|---|
| `recognize.thresh` | `0.45` | 匹配阈值 —— 一个**依赖库大小**的数，见上 |
| `detector.input_w/h` | `160×120` | 调大能买到小脸/远脸的召回，成本大致按平方增长 |
| `detector.conf_thresh` / `nms_thresh` | `0.6` / `0.3` | 检测灵敏度和框抑制 |
| `tracker.iou` / `dist_ratio` | `0.30` / `0.60` | 两道关联门限 |
| `tracker.detect_every` / `max_lost` / `min_hits` | `1` / `5` / `2` | 检测节奏与轨迹生命周期 |
| `align.border` | `constant` | 边缘被裁的脸，对齐窗口怎么填 |
| `display.rfactor` | `6` | 显示画布 = 检测器输入 × 6（也就是 letterbox 的目标尺寸） |
| `log.sink` / `log.level` | `stderr` / `warn` | 审计行忽略级别；只有 `sink: off` 能让它们安静 |
| `paths.root` / `data_dir` / `gallery_index` | cwd / `./data/` / `./gallery.idx` | 资源解析和持久化特征索引 |

坏输入是响亮的：越界或类型错误的值会中止运行，并指名 `file:line` 和允许范围。
[docs/configuration.md](docs/configuration.md)。

---

## 边界在哪，说清楚

- **二进制里没有 TLS，也没有反向代理。** `serve` 默认只绑 `127.0.0.1`；在它前面终止 TLS。
  `deploy/nginx` 给了示例。
- **GPU 后端是被拒绝，不是被假装。** `dnn.backend` 接受
  `cpu | cuda | openvino | npu | opencl | opencl_fp16 | vulkan` —— 一个 token 就是一对
  `(backend, target)`，所以 `openvino` 与 `npu` 是同一个引擎换设备 —— 而"这个 OpenCV 构建有没有它"是去问
  `cv::dnn::getAvailableTargets()`，不是抄一张硬编码的表：本项目所用的 OpenCV 没有 Vulkan / CUDA /
  OpenVINO 插件，所以 `cuda`、`openvino`、`npu`、`vulkan` 会直接停止运行，并说出重建需要的 CMake 开关
  （`-DWITH_VULKAN=ON` 等），而不是背着你跑在 CPU 上。**不**承诺的是"被接受的 token 就更快"：OpenCV 5.x 的图引擎会忽略
  backend 与 target（实测：`opencl` 与 `cpu` 的特征逐位相同、每脸代价也相同），pipeline 会在 stderr
  上说明。CPU 是测过的默认；`backend_tokens` 这个 ctest target 钉住了词表、映射和拒绝路径。
- **模板不加密存储。** `gallery.idx` 是明文 512 维向量加姓名，权限 `0600`；缓解手段是文件模式和
  那个能关掉缓存的开关 —— 不是一个安全承诺。
- **没有网络传输上的注册**，MCP 里也没有注册工具。
- **检测固定在 160×120**，所以很小或很远的脸会漏；没有金字塔或切片（per-request 的
  `detector_input` 才是买召回的手段）。
- **识别是 O(N) 全扫**，而在大 N 下真正的天花板是准确率而不是算力：610 人时要 FAR = 1e-3 得把阈值
  抬到约 0.71，而那已经会拒掉 29% 的真脸。几千人的库需要一个更强的 embedder，而不是更快的索引。
- **不超出这里实测的范围做准确率声明。** 截图和文档示例背后的示例库只有两个身份、各一张照片
  （公有领域的 NASA 肖像，注册成 `alice` 和 `bob`）—— 那是回归信号，不是基准。仓库里没有任何带标注的
  人脸数据集；每一个准确率数字都来自 LFW，通过 `./facer evaluate` 手工跑出。
- **CI 只覆盖不需要权重的那一半，且在 OpenCV 4.x 上。** `.github/workflows/ci.yml` 在 ubuntu-24.04 上
  对发行版的 OpenCV 4.x 构建，跑那七个 `ctest` target 外加配置 dump 和 CLI 两个守卫 —— 没有权重、
  没有照片、没有网络，所以它不证明任何关于准确率或延迟的事。那些数字保持手工跑的形式，命令留在仓库里，
  让审核者去重复它而不是相信它。5.x 那条路径也用同样的方式验证 —— 手工对 5.1.0 构建并运行 —— 因为
  在 CI 里覆盖它意味着每个 job 都要把 OpenCV 自己编一遍。没有 linter 或格式化配置。

完整清单，以及每条背后的测量：[docs/limitations.md](docs/limitations.md)。

---

## 文档

本文件的前半部分是主张和证据。每一篇深入文档都在 `docs/` 里，且遵守同一个标准：每一条声明都指名了
它背后的测量。

| | |
|---|---|
| [docs/interfaces.md](docs/interfaces.md) | `identify` · `compare` · `verify` · `demo` —— 参数、退出码契约，以及为什么 `verify` 在"不是"时非零退出 |
| [docs/serving.md](docs/serving.md) | `serve` —— 端点、请求级检测器尺寸、结果缓存、一份容量预算和丢弃换来什么（有实测）、鉴权、审计、`/metrics`、`deploy/` |
| [docs/mcp.md](docs/mcp.md) | 四个 MCP 工具及其 schema，以及为什么注册故意不做成工具 |
| [docs/models.md](docs/models.md) | 两个固定的 ONNX 导出（sha256、上游 commit）、换模型会悄悄改变什么、两种 YuNet 头的互测 |
| [docs/configuration.md](docs/configuration.md) | 优先级、扁平文件格式、坏输入、`paths.root`、注册语义、库索引、完整的旋钮表 |
| [docs/evaluation.md](docs/evaluation.md) | 1:1 与 1:N 的算术、两次互不重叠身份的 LFW run、`unreachable` 与测量分辨率、启动自检怎么估 FAR |
| [docs/architecture.md](docs/architecture.md) | 分层链与命名空间规则、真正花过调试时间的坑、一次改动怎么验证 |
| [docs/limitations.md](docs/limitations.md) | 完整清单，包括固定检测器导出不可靠的最后一层，以及 `PriorBox::decode` 怎么把它关住 |

---

## 部署

| | |
|---|---|
| `deploy/Dockerfile` | 多阶段：构建阶段带 `opencv-devel`，运行阶段只带一个 `libopencv` 和二进制；非 root，资源和索引在 volume 上 |
| `deploy/systemd/facer@.service` | `systemctl start facer@{1..4}` —— 四个进程、一个端口，`--reuseport` 让内核分发连接 |
| `deploy/nginx/facer.conf` | TLS 终止；`/metrics` 限制在私有网段 |

**横向扩展，而不是纵向**：一个进程已经用满所有核（每 worker 一条流水线），所以真正重要的维度是进程数
—— 一个 flag 的改动，没有协调者，没有共享内存。已验证：两个进程一个端口，`ss -lnt` 里两行 `LISTEN`，
60 个请求在访问日志里分成 21 / 39。

---

## 目录、构建、验证

```
src/common → src/core → src/app → src/serve → src/cli        (src/main.cpp 在最上面)
```

`src/` 是唯一的源码根：一条 include 就写明它伸进哪一层（`#include "core/engine.hpp"`），并且只允许
指向下方。每一层是一个 CMake target，所以构建图**就是**架构；`scripts/check_layers.py`
（ctest target `layers`）会在向上包含、非限定项目包含，或某个 `src/**/*.cpp` 不在 `CMakeLists.txt` 里时
让构建失败。第 0–3 层共用一个 `facer` 命名空间；只有 `src/cli/` 和入口点在外面。

```sh
cd build && ctest --output-on-failure     # 7 个 target，0.9 s，不需要权重
./facer --help                             # 所有命令；'--dump-config' 给出所有旋钮
```

欢迎贡献 —— 尤其是**推翻**上面某个数字的测量，以及一个能在 `tests/` 里钉住的 bug。
`docs/architecture.md` 结尾是作者自己用的验证配方。

## 变更

这个版本修了什么、加了什么、量了什么，见 [CHANGELOG.md](CHANGELOG.md)（更早的版本在 `git log` 里；
发布有 tag，最新是 `v1.6.0`）。

## 许可证

Apache License 2.0 —— 见 [LICENSE](LICENSE)。模型权重是第三方作品，各有各的条款；再分发之前请先看
上游仓库。