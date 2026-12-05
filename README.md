**English** · [简体中文](README.zh-CN.md)

<div align="center">

<h1>Facer.cpp</h1>

<p><b>Real-time face detection + recognition in C++17, on the CPU you already have.</b><br>
One dependency (<code>opencv_dnn</code>) · no dlib · no TensorFlow · no ONNX Runtime · no Python at runtime · no GPU required.</p>

<p>
<a href="https://github.com/eiPI1-0/Facer.cpp/actions/workflows/ci.yml"><img src="https://github.com/eiPI1-0/Facer.cpp/actions/workflows/ci.yml/badge.svg" alt="build: ubuntu-24.04, ctest"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache 2.0"></a>
<img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
<img src="https://img.shields.io/badge/OpenCV-4.x%20%C2%B7%205.1-5C3EE8.svg" alt="OpenCV 4.x and 5.1, dnn module">
<img src="https://img.shields.io/badge/dependencies-1%20%28OpenCV%29-brightgreen.svg" alt="One dependency">
<img src="https://img.shields.io/badge/ctest-8%20targets%20%C2%B7%201.1%20s-success.svg" alt="8 ctest targets">
<a href="https://github.com/eiPI1-0/Facer.cpp/stargazers"><img src="https://img.shields.io/github/stars/eiPI1-0/Facer.cpp?style=social" alt="Stars"></a>
</p>

<img src="docs/assets/hero.gif" width="640" alt="Clip of the live demo window: two faces boxed in green with 5-point landmarks and identity labels, drifting, one partly past the frame edge, and a burst where detection drops out and the box is carried">

<p><sub>Every frame above is real output of this repository's own pipeline — detect → track → align → embed → match →
draw — including the <i>Inference time</i> readout. The clip was assembled by pasting the two public-domain NASA
portraits <sup>(<a href="https://commons.wikimedia.org/wiki/File:Official_portrait_of_NASA_astronaut_Jessica_Meir_wearing_a_spacesuit_(jsc2025e078605_alt).jpg">1</a>,
<a href="https://commons.wikimedia.org/wiki/File:NASA_Administrator_Bill_Nelson_Official_Portrait_(NHQ202105170001).jpg">2</a>)</sup>
— enrolled as <code>alice</code> and <code>bob</code> — onto a neutral background and drifting them, so the tracker is
visible at work: frames 31–35 are a light dip, where detection loses one face and its box is carried by
constant-velocity prediction with the label held from the last measured frame and no embedding computed there, and by
the end <code>bob</code> sits partly past the right edge. Same scene as one crisp frame:
<a href="docs/assets/demo.jpg"><code>demo.jpg</code></a>.</sub></p>

</div>

| code | footprint | latency | throughput | false accepts |
|---|---|---|---|---|
| **9.9k** lines of C++17, 56 files | **7.3 MiB** of weights, 112 MB RSS | **5.7 ms** per face | **135 req/s** (p50 74 ms, 4 workers) | **1.3%** at 610 people |

Detect → align → embed → track → match, plus an HTTP service and a JSON-RPC/MCP server — all
written here, all measured here, all on CPU.

**CPU is the default, not the ceiling.** `dnn.backend` also takes `cuda`, `opencl`, `opencl_fp16`,
`vulkan`, `npu` and `openvino`: whether a build offers one is asked of the library at startup, and
a token it cannot run stops the run naming the CMake flag that would enable it — no silent downgrade
to CPU. Batching follows the backend: it switches itself on for GPU/NPU targets and off for CPU,
where it is a measured regression (1.31× slower over a varying-face-count frame sequence). (Today
the GPU path means a 4.x build with the matching plugin: OpenCV 5.x's graph engine still ignores
the target, and the pipeline says so on stderr — features measured bit-identical to `cpu`.
Details: [Honest about the edges](#honest-about-the-edges).)

---

## Quick start

**Requirements:** OpenCV 4.x **or** 5.x with the `dnn` module, a C++17 compiler, CMake ≥ 3.10.
That's it. Tested on openSUSE Leap 16.0 with OpenCV 4.13.0 and 5.1.0, g++ 15.3, CMake 3.31.7 —
what actually differs between the two: [OpenCV versions](docs/models.md#which-opencv-version).

```sh
# 1 — dependencies (pick one)
sudo zypper install opencv-devel  # openSUSE
sudo apt install libopencv-dev    # Debian / Ubuntu
sudo dnf install opencv-devel     # Fedora
sudo pacman -S opencv             # Arch

# 2 — build
git clone https://github.com/eiPI1-0/Facer.cpp
cd Facer.cpp && mkdir -p build && cd build && cmake .. && make

# 3 — assets (gitignored: weights and photos are not redistributed here)
cd .. && ./scripts/get_models.sh  # pinned detector + embedder + liveness net, sha256-verified → build/models/
mkdir -p build/data/your_name     # one folder per person, any number of photos
# ... optional: MobileFaceNet at build/models/mobilefacenet.onnx (the A/B harness reference)

# 4 — run
cd build && ./facer identify --image data/your_name/*.jpg
```

The three pinned weights — detector, the default EdgeFace-XS embedder, and the opt-in liveness net
(MiniFASNet V2) — are fetched for you, checksum-verified, from the URLs pinned in
`scripts/get_models.sh`. **Your photo set is not** — this
repository does not redistribute faces, and it does not vouch for the license of every model it can
run (the default embedder's license picture is written out in [docs/models.md](docs/models.md); it is
why `get_models.sh` fetches that one and not MobileFaceNet). The embedder contract (112×112 input,
512-d output, ArcFace-style alignment) and where a model swap silently changes results:
[docs/models.md](docs/models.md).
A missing, zero-byte or Git-LFS-pointer weight is caught before the ONNX importer runs, with a
pasteable hint about the working directory.

No display? `identify`, `serve` and `mcp` are headless. The window (`demo`) is the only GUI path.

---

## What you get

Nine commands, one binary.

| command | what it does |
|---|---|
| `./facer identify --image <path>` | one image in, JSON on stdout, logs on stderr |
| `./facer enroll --name <person> [--yes] <photo>…` | validate the photos first, then add the person |
| `./facer serve [--port P] [--workers N]` | HTTP service |
| `./facer mcp [--transport stdio\|http]` | MCP tools for LLM clients |
| `./facer token --name <id>` | issue a bearer credential, shown once |
| `./facer compare <img-a> <img-b>` | cosine between two images' faces |
| `./facer verify <img> --name <person>` | exit 1 = "no", 2 = "cannot answer" |
| `./facer evaluate <dataset>` | FAR/FRR at 1:1 and 1:N, on held-out photos |
| `./facer demo <source>` | the interactive window |

`./facer 0` still means `./facer demo 0`, so old invocations keep working. `--help` on any command
prints its full flag list.

**Liveness (spoofing) is opt-in.** `--set spoof.enabled=1` runs a third net per face (MiniFASNet V2:
**0.79 ms** measured per face, against the 5.94 ms embed) and puts a `liveness` field on every face
in the JSON; in the demo a face judged fake gets a red box and a `spoof 0.99` label instead of the
identity. The default threshold `0.0` is exactly upstream's argmax==Real, and the replay
calibration is written up as-is — including what the shipped historical-portrait corpus does to
the scores. Detail: [docs/spoofing.md](docs/spoofing.md).

### `identify` — stdout is JSON, nothing else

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

Exit status 0 also covers *"no face"* (`"faces": []`) and *"face found but unknown"*
(`"matched": null`) — those are answers, not failures. `bbox` and landmarks come back in
**original-image pixels**, not the detector's 160×120 space. `verify` is the exception: it is an
authentication decision, so "no" exits non-zero. Contracts: [docs/interfaces.md](docs/interfaces.md).

### `serve` — HTTP, and overload that says so

```sh
./facer serve --port 8080 --workers 8
curl -X POST --data-binary @photo.jpg -H 'Content-Type: image/jpeg' localhost:8080/v1/identify
```

| endpoint | |
|---|---|
| `POST /v1/identify` | raw image body **or** JSON with `top_k` / `min_score` / `include` / per-request detector size |
| `POST /v1/embed` · `POST /v1/compare` | 512-d embedding · cosine between two images |
| `GET /v1/people` | enrolled ids — never embeddings or photos |
| `GET /healthz` · `GET /readyz` · `GET /metrics` | probes and Prometheus text; `/readyz` carries the cache and the gallery's threshold estimate |

**One pipeline per worker is both the concurrency model and the backpressure.** Past capacity, one
end-to-end budget answers `503 + Retry-After` instead of queueing without bound — measured: an
open-loop 140 req/s against a 98 req/s service keeps p50 flat at ~161 ms with shedding, and grows
232 → 2338 ms without it, at the *same* throughput. Health probes are exempt. And a non-loopback
`--host` with an empty token table **refuses to start**, so `0.0.0.0` cannot be a silent open door.
Endpoints, cache, auth, audit, `/metrics`, `deploy/`: [docs/serving.md](docs/serving.md).

### `mcp` — four read-only tools an LLM can call

| tool | returns |
|---|---|
| `identify_faces` | per-face bbox, `matched` or `null`, ranked candidates |
| `compare_faces` | cosine of the most confident face in each image |
| `list_people` | enrolled person ids |
| `get_face_crop` | aligned 112×112 PNG |

In-process, so a tool call costs one forward pass instead of a cold model load. **Enrollment is
deliberately not a tool** — writing a biometric template is not retractable, so it must not be
reachable from a prompt-injectable caller (`tools/call enroll_person` → `-32602 unknown tool`).
The tool description the model actually reads defines `"matched": null` as *unknown*.
[docs/mcp.md](docs/mcp.md).

### `enroll` — local only, validated before it writes

```sh
./facer enroll --name alice --dry-run a.jpg b.jpg   # validate, write nothing (the default)
./facer enroll --name alice --yes a.jpg b.jpg       # copy the usable photos into data/alice/
```

Only photos containing a usable face are copied, an existing file is never clobbered, and
`--name` is restricted to one safe path component. Neither `serve` nor `mcp` can enroll.

---

## How it works

```
camera / file ─▶ YuNet detector ─▶ 5-point similarity alignment ─▶ EdgeFace-XS ─▶ 512-d
                  (160×120)            (onto the ArcFace 112×112 template)          embedding
                                            │
              FaceTracker: two-gate association, stable ids, gap filling (predicted, never embedded)
                                            │
                     cosine similarity against a per-person fused feature from data/<person>/
```

Prior-box decoding, NMS, the alignment transform, the tracker, the matcher, the HTTP server, the
MCP server and the JSON/base64/sha256 helpers are all in this repository. Each layer is also a
CMake target — the build graph is the architecture, not a description of it.

A few decisions here were **paid for**: they cost a measurement that said the obvious answer is
wrong.

- **Align, don't crop.** A least-squares similarity transform onto the ArcFace template, with the
  landmark pairing chosen by lowest fit residual. Correct pairing fits at 3–5 px RMS; every wrong
  pairing lands at 16–23 px.
- **Letterbox, don't stretch.** Stretching a non-4:3 frame into the detector's canvas distorts faces:
  within-identity cosine 0.805 → 0.845, separation margin 0.824 → 0.874 once fixed (a 3-identity
  corpus — margin absolutes are corpus-specific, so read them as a pair from one run, never across
  corpora); a two-person
  composite matches 0.959/0.843 instead of 0.586/0.696. Interpolation was not the cause
  (`INTER_AREA` alone: 0.800); the aspect ratio was.
- **Two association gates, not one.** A single IoU gate cannot keep a face together at the frame
  edge: adjacent-frame IoU between the whole-face box and the visible-part box measures **0.37**.
  With a 0.45 IoU-only gate one face became two permanent tracks. The centre-displacement gate is
  load-bearing, and a third `dedup()` pass makes "≤1 track per face" a hard property.
- **Detection is cheap; embedding is not.** 0.93 ms vs 5.9 ms per face (3.1 ms with MobileFaceNet).
  So detection runs every
  frame (`detect_every: 1`) and "optimizing" it away buys almost nothing while the box error grows
  from ~6 px to ~18 px.
- **Predicted boxes are drawn but never recognized.** `TrackView::measured` is a contract: the
  landmarks of an extrapolated face are last-measured + v·age — fine to draw, garbage to embed,
  and the garbage embedding *looks* perfectly normal.
- **Two gates in `PriorBox::decode` are load-bearing.** The pinned YuNet export computes 6 of its
  1076 anchors unreliably, so the score gate is written `!(score >= ignore)` — NaN *fails* it — and
  a geometry gate rejects degenerate boxes, because `iou_score` is clamped and garbage confidence
  can forge a 0.99.

The traps that cost the most debugging time (`cv::Size{width,height}` order, detector-space
coordinates, `copyMakeBorder` on a submatrix, the cosine contract): [docs/architecture.md](docs/architecture.md).

---

## Numbers

This machine: 16-core x86_64, CPU only, OpenCV 4.13.0, `-O3`. Every figure is reproducible with the
commands in this file and in `docs/`. The OpenCV version is part of the measurement: the same source
on 5.1.0 lands ~1e-3 away on the scores ([why](docs/models.md#which-opencv-version)).

| pipeline cost | measured |
|---|---|
| detect (YuNet, 160×120) | **0.93 ms** |
| embed, per face | **5.94 ms** EdgeFace-XS (3.10 ms MobileFaceNet, 4.47 ms on the 4.13 build) |
| letterbox onto 960×720 | 0.27 ms |

| HTTP service (one 1.3 MB JPEG, fresh connection per request) | measured |
|---|---|
| 4 workers | p50 **74 ms**, ≈135 req/s |
| 8 workers | p50 100 ms, ≈193 req/s — past here the CPU is the wall |
| identical requests, SHA-256 result cache on | 205 → **1347 req/s** |

The match threshold is a **1:N** number, not a 1:1 one: a per-pair false-accept rate p compounds
across a gallery of N as 1−(1−p)^(N−1), so a 2.8% per-pair rate is ~100% against 600 people. The
arithmetic and both runs are in [docs/evaluation.md](docs/evaluation.md); the rows below are the
measurement.

| recognition quality (LFW, production path, gallery of 600 people — 1:N is a held-out run, 1:1 is the official pair protocol) | measured |
|---|---|
| false accepts at `recognize.thresh: 0.45` | **0.92%** against 600 people (1.83% with MobileFaceNet) |
| the same at the old default `0.20` | **100%** against 600 people |
| 1:1 EER / AUC, 6000 official pairs | EER **2.63%** @ t 0.209, AUC 0.9877 (MobileFaceNet: 2.53% @ t 0.156, AUC 0.9886) |
| best 1:1 pair accuracy (fold mean) | 98.37% @ t 0.30 (MobileFaceNet 98.33% @ t 0.25) |

LFW is a local copy in its original packaging (`lfw/<Identity>/`, 5749 identities) - the machine
these numbers come from cannot reach `vis-www.cs.umass.edu`, so the corpus was supplied by hand
and every LFW row above is hand-run: CI fetches no weights. Reproduce with
`./facer evaluate <path>/lfw --gallery-photos 2 --probe-photos 2 --limit 600 --workers 10` and
`--pairs <path>/pairs.txt` for the pair protocol; both embedder columns come from the *same*
identity sample and the same held-out probes. On LFW, as on the 24-identity public-domain corpus,
the two embedders do not separate at 0.45 (0.92% vs 1.83% false accepts against 600 people, both
EERs 2.5-2.6%, AUCs 0.9877 vs 0.9886) - the current default's advantage is a lower impostor mean
at the far tail, and its cost is 1.9x per face. That is also why 0.45 was **not** re-tuned: no measurement on this
machine separates the two exports at any threshold, and inventing a number for a tail you cannot
certify is how a threshold becomes a superstition.

| build & checks | measured |
|---|---|
| clean build, `-j16` | **23 s** |
| `ctest` (8 targets) | **1.1 s** — and no model weights needed |
| recompile after editing one subcommand | 1.4 – 1.9 s |

**Prove them yourself** (three commands, no camera):

```sh
cd build && ctest --output-on-failure        # gates, tracker, admission, evaluation, preprocess,
#                                       backend tokens, layout

./facer serve --port 8080 --workers 4 &       # both from build/
python3 ../scripts/stress.py 8080 8 50 photo.jpg    # keep-alive load: qps, p50/p90/p99

./facer evaluate /path/to/dataset --gallery-photos 2 --probe-photos 2 --workers 8
```

The 1:1 vs 1:N arithmetic, both LFW runs, and why a 1:1 number (EER, or any augmentation harness)
must never pick a threshold that a 1:N shell applies: [docs/evaluation.md](docs/evaluation.md).

---

## Engineering, with the receipts

The interesting part of a recognizer is not the happy path — it is what it refuses to do quietly.
Each row is a property, and the thing that keeps it true.

| property | enforced by |
|---|---|
| A `matched` answer is a statement about **your** gallery, not a bare cosine: the threshold's effect on *the gallery that was loaded* is computed at startup, warned about in the log, and answered at `/readyz` | `check_recognize_threshold` + **one** shared encoder (`recognize_audit_fields`, `src/app/api.cpp`) feeding the startup audit line and `/readyz`, where an unmeasurable tail is `null` with the certifiable floor beside it |
| Accuracy claims come from photos the gallery never saw | `./facer evaluate <dataset>`; the report's own figures are asserted in `tests/evaluation.cpp` |
| A `nan` score or a phantom box cannot reach a client, even though the pinned detector computes 6 of its 1076 anchors unreliably | two load-bearing gates in `PriorBox::decode`; mutation-tested in `tests/decode_gates.cpp` |
| Overload returns `503 + Retry-After` inside **one** end-to-end budget and never queues without bound; probes are never shed | one admission budget at both waiting points (`src/serve/admission.hpp`, `timed_queue.hpp`); accounting asserted in `tests/admission.cpp` |
| A face the detector did not see this frame cannot acquire a label | `TrackView::measured` contract; labels cached per track id and overwritten — including "no match" — on every measured frame |
| A prompt-injectable caller cannot enroll a biometric template | MCP exposes four read-only tools; `tools/call enroll_person` → `-32602` |
| Credentials on disk are useless to whoever reads them | tokens stored only as SHA-256, compared in constant time, issued from a 32-byte CSPRNG; non-loopback bind with an empty token table refuses to start (`./facer token`) |
| The audit trail never contains biometrics | request lines carry `method`/`path`/`status`/`ms`/`caller`/`bytes` — never image bytes, embeddings or names; a `401` is audited even under `--quiet` |
| Every tunable is declared exactly once | the `knobs()` table generates the file parser, `--set`, range validation, `--dump-config` and `config.example.yml`; unknown key = warning + nearest-name suggestion in a file, hard stop from `--set` |
| The architecture cannot quietly rot back into a tangle | the `layers` ctest target fails the build on an upward include, an unqualified project include, or a `.cpp` missing from `CMakeLists.txt` |

---

## Configuration, in one screen

Precedence is **built-in defaults < `--config` file < command line**, and `./facer --dump-config`
prints the whole table with defaults and comments.

| key | default | why you would touch it |
|---|---|---|
| `recognize.thresh` | `0.45` | the match threshold — a **gallery-sized** number, the arithmetic in [docs/evaluation.md](docs/evaluation.md) |
| `detector.input_w/h` | `160×120` | larger buys recall on small or distant faces, roughly quadratically in cost |
| `detector.conf_thresh` / `nms_thresh` | `0.6` / `0.3` | detection sensitivity and box suppression |
| `tracker.iou` / `dist_ratio` | `0.30` / `0.60` | the two association gates |
| `tracker.detect_every` / `max_lost` / `min_hits` | `1` / `5` / `2` | detection cadence and track lifecycle |
| `align.border` | `constant` | how the alignment window is filled for edge-clipped faces |
| `display.rfactor` | `6` | display canvas = detector input × 6 (the letterbox target) |
| `spoof.enabled` / `spoof.thresh` | `0` / `0.0` | the liveness verdict — `0.0` is upstream's argmax==Real; the replay calibration is not done yet, see [docs/spoofing.md](docs/spoofing.md) |
| `log.sink` / `log.level` | `stderr` / `warn` | audit lines ignore the level; only `sink: off` silences them |
| `paths.root` / `data_dir` / `gallery_index` | cwd / `./data/` / `./gallery.idx` | asset resolution and the persistent feature index |

Bad input is loud: out-of-range or wrong-typed values stop the run naming `file:line` and the allowed
range. [docs/configuration.md](docs/configuration.md).

---

## Honest about the edges

- **No TLS and no reverse proxy inside the binary.** `serve` binds `127.0.0.1` by default; terminate
  TLS in front of it. `deploy/nginx` shows how.
- **GPU backends are refused, not faked — and accepted ones are announced.** `dnn.backend` takes
  `cpu | cuda | openvino | npu | opencl | opencl_fp16 | vulkan` — a token is one `(backend, target)`
  pair, so `openvino` and `npu` are the same engine on different devices — and "does this OpenCV build
  offer it" is answered by `cv::dnn::getAvailableTargets()` rather than a hand-copied table: this
  project's OpenCV has no CUDA / OpenVINO plugin, so `cuda`, `openvino` and `npu` stop the run naming
  the CMake flag a rebuild would need (`-DWITH_CUDA=ON`, …) instead of quietly running on CPU. Vulkan
  *is* compiled in (5.1.0 rebuilt with `-DWITH_VULKAN=ON`), so `vulkan` is **accepted** — and then
  OpenCV 5.x's graph engine ignores the target: measured bit-identical features and the same per-face
  cost as `cpu` (`cos = 1.0000000`, 5.99 vs 6.07 ms), which the pipeline prints on stderr instead of
  letting you benchmark a CPU run. 5.1's `libopencv_dnn` exports no VKCOM layer code (a 4.13 build
  does), so on 5.x that entry is the core Vulkan HAL, not a dnn execution path. CPU is the tested
  default; the `backend_tokens` ctest target pins the table, the mappings, "support == what the library
  answers", and the refusal path.
- **No encryption at rest for templates.** `gallery.idx` is plaintext 512-d vectors plus names,
  created `0600`; the mitigation is the file mode and the flag that disables the cache — not a
  security claim.
- **No enrollment over a network transport**, and no enrollment tool in MCP.
- **Liveness is opt-in and its threshold is uncalibrated on physical replay.** `spoof.thresh`'s
  default `0.0` is exactly upstream's argmax==Real; the replay half of the calibration needs a camera
  pointed at a phone screen / a printed photo. On the shipped historical-portrait corpus 48 of 66
  enrolled photos score below 0 at that threshold — the model was trained on modern photography — so
  enabling it against this `data/` rejects most enrolled historical faces until a calibrated
  threshold exists. Measured distribution and the calibration command:
  [docs/spoofing.md](docs/spoofing.md).
- **Detection runs at a fixed 160×120**, so very small or very distant faces are missed; there is no
  pyramid or tiling pass (a per-request `detector_input` buys recall instead).
- **Recognition is an O(N) scan**, and the real ceiling at large N is accuracy, not compute:
  FAR = 1e-3 at 610 people wants threshold ≈ 0.71, which already rejects 29% of genuine faces. A
  gallery of thousands needs a stronger embedder, not a faster index.
- **No accuracy claim beyond what is measured here.** The example gallery behind the screenshot and the
  doc examples holds two identities, one photo each (the public-domain NASA portraits, enrolled as
  `alice` and `bob`) — a regression signal, not a benchmark. There is no labeled face dataset in the
  repo; every accuracy number comes from LFW through `./facer evaluate`, run by hand.
- **CI covers the weight-free half only, on OpenCV 4.x.** `.github/workflows/ci.yml` builds against a
  distro OpenCV 4.x on ubuntu-24.04 and runs the eight `ctest` targets plus the config-dump and CLI
  guards — no weights, no photos, no network, so it proves nothing about accuracy or latency. Those
  numbers stay hand-run recipes, with their commands in the repo so a reviewer repeats them instead of
  trusting them. The 5.x path is verified the same way — built and run against 5.1.0 by hand — because
  covering it in CI would mean compiling OpenCV itself into every job. No linter or formatter config.

The complete list, with the measurements behind each: [docs/limitations.md](docs/limitations.md).

---

## Documentation

The front of this file is the pitch and the evidence. Each deep dive lives in `docs/` and is held to
the same standard: every claim names the measurement behind it.

| | |
|---|---|
| [docs/interfaces.md](docs/interfaces.md) | `identify` · `compare` · `verify` · `demo` — flags, exit-code contracts, why `verify` exits non-zero on "no" |
| [docs/serving.md](docs/serving.md) | `serve` — endpoints, request-level detector size, the result cache, one capacity budget and what shedding buys (measured), auth, audit, `/metrics`, `deploy/` |
| [docs/mcp.md](docs/mcp.md) | the four MCP tools and their schemas, and why enrollment is deliberately not one |
| [docs/models.md](docs/models.md) | the two pinned ONNX exports (sha256, upstream commit), what a model swap can silently change, the two YuNet heads measured against each other |
| [docs/configuration.md](docs/configuration.md) | precedence, the flat file format, bad input, `paths.root`, registration semantics, the gallery index, the full knobs table |
| [docs/evaluation.md](docs/evaluation.md) | the 1:1 vs 1:N arithmetic, two LFW runs over disjoint identities, `unreachable` vs measurement resolution, how the startup self-check estimates FAR |
| [docs/architecture.md](docs/architecture.md) | the layer chain and the namespace rule, the traps that cost real debugging time, how a change is validated |
| [docs/spoofing.md](docs/spoofing.md) | the opt-in liveness net: what the 3-logit export means, the score, the measured per-face cost, the wire field, and the calibration status — including the half not done yet |
| [docs/limitations.md](docs/limitations.md) | the complete list, including the pinned detector export's unreliable last level and how `PriorBox::decode` contains it |

---

## Deployment

| | |
|---|---|
| `deploy/Dockerfile` | multi-stage: the build stage carries `opencv-devel`, the runtime stage carries one `libopencv` plus the binary; non-root, assets and index on volumes |
| `deploy/systemd/facer@.service` | `systemctl start facer@{1..4}` — four processes, one port, `--reuseport` lets the kernel distribute connections |
| `deploy/nginx/facer.conf` | TLS termination; `/metrics` restricted to private ranges |

**Scale out, not up**: one process already uses every core (one pipeline per worker), so the axis that
matters is processes — a one-flag change, no coordinator, no shared memory. Verified: two processes
on one port, two `LISTEN` lines in `ss -lnt`, 60 requests split 21 / 39 in the access log.

---

## Layout, build, verify

```
src/common → src/core → src/app → src/serve → src/cli        (src/main.cpp sits on top)
```

`src/` is the only source root: an include names the layer it reaches into
(`#include "core/engine.hpp"`) and may only point downward. Each layer is a CMake target, so the
build graph *is* the architecture; `scripts/check_layers.py` (ctest target `layers`) fails the build
on an upward include, an unqualified project include, or a `src/**/*.cpp` that is missing from
`CMakeLists.txt`. Layers 0–3 share one `facer` namespace; only `src/cli/` and the entry point sit
outside it.

```sh
cd build && ctest --output-on-failure     # 8 targets, 1.1 s, no weights required
./facer --help                             # every command, and '--dump-config' for every knob
```

Contributions are welcome — especially *measurements* that contradict one of the numbers above, and
a bug that a test in `tests/` can pin. `docs/architecture.md` ends with the validation recipe the
author uses.

## Changes

See [CHANGELOG.md](CHANGELOG.md) for what this revision fixed, added and measured (older revisions
are in `git log`; releases are tagged, latest `v1.6.0`).

## License

Apache License 2.0 — see [LICENSE](LICENSE). Model weights are third-party works with their own
terms; check the upstream repositories before redistributing them.