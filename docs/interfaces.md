# CLI interfaces: identify, compare, verify, demo

One binary, six commands, machine-parseable stdout. The exit-code contracts are the part worth reading twice.

Deep dive split out of [README.md](../README.md), which keeps the short version.
Related: [serving.md](serving.md) for the HTTP surface, [configuration.md](configuration.md) for shared flags

---

### identify — stateless, script- and LLM-friendly

```sh
./facer identify --image photo.jpg
./facer identify --image photo.jpg --top-k 3 --include landmarks,crops
./facer identify --image photo.jpg --detector-input 640x480 --set recognize.thresh=0.35
```

stdout is **only** JSON; logs go to stderr. Exit status is 0 whenever the request was
served — including "no face found" (`"faces": []`) and "face found but unknown"
(`"matched": null`) — because those are answers, not failures. Non-zero means the request
itself was wrong (bad path, unreadable image, invalid config).

```json
{"status":"ok","source":"data/alice/meir.jpg","image_size":[960,1200],"detector_input":[160,120],
 "timing_ms":{"detect":1.9308,"embed":13.0508,"total":14.9817},
 "model":{"detector_model":"models/yunet_120x160.onnx","embedder_model":"models/edgeface_xs_gamma_06.onnx","gallery_size":2},
 "faces":[{"index":0,"bbox":[432.3328,201.9943,147.1088,165.7957],"det_score":0.9999,"aligned":true,
           "matched":{"person_id":"alice","score":1.0000},
           "top_k":[{"person_id":"alice","score":1.0000}]}]}
```

When `spoof.enabled=1` each face object can also carry `"liveness":{"score":0.9851,"live":true}`
— the real-vs-best-attack margin and the threshold decision. With the feature off the key is
**absent**, never a fabricated `0`; one serialisation point defines it for all three shells.
See [docs/spoofing.md](spoofing.md).

That run is `./facer identify --image data/alice/meir.jpg --top-k 2` in a directory whose `data/` holds
**exactly** those two people — the same public-domain NASA portraits the README screenshot enrolls, one
photo each (a scratch directory with `data/alice`, `data/bob` and a `models/` symlink works; extra
gallery entries change `gallery_size` and the ranking). The self-match is therefore exactly 1.0000 and
the numbers above are reproducible. `top_k` omits entries scoring
below the request's `min_score` (default `0`), which is why the other gallery entry — `-0.190` here,
an unrelated face — does not appear; timings are per-run and will differ on your machine.

`bbox` and `landmarks` are in **original-image pixels**, not in the detector's 160×120
space — the letterbox mapping is inverted for you.

### compare / verify — the same check without a server

```sh
./facer compare data/alice/meir.jpg data/bob/nelson.jpg   # {"cosine":-0.189673,...}
./facer verify  data/alice/meir.jpg --name alice           # {"verified":true,...}, exit 0
```

Both use the same `Pipeline::embed_image` + cosine as MCP `compare_faces` and HTTP
`/v1/compare`, so the interfaces cannot disagree about a face: measured `-0.189673` (EdgeFace-XS,
the default; `-0.027679` with MobileFaceNet on OpenCV 5.1, `-0.028715` on 4.13) for the
`alice`/`bob` pair on all three — CLI `compare`, MCP `compare_faces` (images, base64), and
`/v1/compare`, which takes **two feature vectors** rather than images and was fed the `embedding`
arrays `identify --include embedding` returns. `/v1/compare` recomputes the cosine from whatever
vectors it is given; the equality being asserted is that all three embed the same way, not that the
endpoint accepts images.

The face each image contributes is its **most confident** detection — `identify`'s
`faces[0]`, which NMS orders by score, **not** the largest box. Keeping that one ordering
everywhere is what makes "the face compare compares" and "identify's first face" the same
face; describing it as the largest face (as an earlier tool description did) is a lie the
model would repeat to the user.

`verify` **exits non-zero when the answer is no**:

| exit | meaning |
|---|---|
| 0 | verified — best match is the named person at or above `recognize.thresh` |
| 1 | **not** verified (a valid answer: below threshold, or matches someone else) |
| 2 | cannot answer — unreadable image, or no face found |
| 3 | pipeline error |

The JSON verdict (`verified`, `cosine`, `matched`, `threshold`) is printed for every exit
code. `cosine` is the **best match's** score and `matched` names who — not a score against the
named person. So `"verified":false,"cosine":1.000000,"matched":"alice","person":"bob"` (exit 1) means
"this is confidently somebody else", which is a different answer from the other no: `cosine` below
`threshold` means nobody in the gallery is close enough. Scripts should branch on the exit code or
on `matched`, never on `cosine` alone. The non-zero-on-"no" is deliberate and differs from `identify`, which exits 0 even
when no face is found: `identify` reports a measurement, while `verify` is an
authentication-style decision, and a check that always exits 0 turns every script that
forgets to parse the JSON into a silent pass.

```sh
if ./facer verify suspect.jpg --name alice > /dev/null; then echo present; else echo absent; fi
```

### demo — the interactive window

```sh
./facer demo <source> [cpu|cuda|openvino|npu|opencl|opencl_fp16|vulkan] [batch|nobatch]
             [--config <path>] [--set key=value] [--dump-config]
```

`<source>` is either a **camera index** (any integer) or anything `cv::VideoCapture`
accepts — an image file, a video file, a camera device path, a URL/stream. A still image
is processed as its single frame; for non-camera sources the window stays open on the last
frame until you press `Esc`, instead of exiting immediately.

```sh
./facer 0                          # camera 0, CPU backend (legacy form of `demo`)
./facer demo 1 cuda                # CUDA backend (needs OpenCV built with CUDA)
./facer demo 0 openvino            # OpenVINO backend, CPU target
./facer demo 0 npu                 # same backend, Intel NPU (OpenVINO 2024+ plugin + a device)
./facer demo 0 opencl              # OpenCL target of the OPENCV backend (the 4.x engine)
./facer demo 0 vulkan              # VKCOM backend (this machine's OpenCV gained it on 2026-12-03; 5.x still ignores the target)
./facer demo 0 nobatch             # force per-face forward passes
./facer photo.jpg                  # single image
./facer clip.mp4                   # video file
./facer "rtsp://host/stream"       # stream
./facer 0 --config config.yml      # load a config file (see Configuration)
./facer 0 --set recognize.thresh=0.35 --set tracker.detect_every=3
./facer --dump-config              # print the effective config and exit
```

**Which of those tokens work is asked of OpenCV, not guessed.** The token list is one table
(`knobs()` → `dnn.backend`; `--dump-config` prints the same list, generated from it), and at startup
`cv::dnn::getAvailableTargets()` is asked whether *this* build offers the backend+target the token
means. If it does not, the run refuses with the reason and what a rebuild would need
(`-DWITH_VULKAN=ON`, `-DWITH_OPENVINO=ON`, …) — it does not quietly fall back to CPU, because a GPU
flag that silently runs on CPU is how a GPU benchmark ends up being a CPU benchmark.

Three things that token list must not let you forget:

- **OpenCV 5.x's graph engine ignores backends and targets.** `setPreferableBackend` /
  `setPreferableTarget` answer `StsNotImplemented` and OpenCV logs one `CV_LOG_WARNING`
  (`"Targets are not supported by the new graph engine for now"`), then carries on. Measured on this
  machine's 5.1.0 (rebuilt 2026-12-03, `Vulkan: YES` in its build info) — isolated
  `FeatureExtractor::extract`, one face, median of 20, default OpenCV threads: **CPU 6.07 ms /
  OPENCL 6.02 ms / OPENCL_FP16 5.94 ms / VKCOM+VULKAN 5.99 ms** (detect 0.75 / 0.75 / 0.74 / 0.76 ms),
  and every one of those features is **bit-identical** to the CPU one (cosine `1.0000000`, same box,
  same detector conf `0.99816`). So a token this build *does* offer still runs on CPU there, and the
  pipeline prints a `warning:` line saying so instead of letting you benchmark a CPU run. A rebuild
  of the same OpenCV moves those milliseconds by a few percent; the bit-identity is the part that
  does not move, and it is the test worth running: **features identical to CPU = that target was
  never used.**
- **`getAvailableTargets()` is the only honest source — but it answers about the *build*, not about
  what the engine will use.** This machine's OpenCV 5.1.0 answers `OPENCV → [OPENCL, OPENCL_FP16, CPU]`
  (no `OPENCL_BASE`: 5.x's `Target` enum has none), `VKCOM → [VULKAN]` since the 2026-12-03 rebuild with
  `-DWITH_VULKAN=ON`, and **empty** for `INFERENCE_ENGINE`, `CUDA`, `WEBNN`, `TIMVX`, `CANN`. The order
  changes between builds, so never transcribe the list — ask the library (`dnn_backend_supported`).
  The gap between "the build has it" and "the engine uses it" is what the warning exists for: with
  Vulkan compiled in, `dnn.backend=vulkan` is *accepted*, and then OpenCV's own engine answers
  `StsNotImplemented` + one warning and runs on CPU. Sharper evidence: 5.1's `libopencv_dnn` exports no
  VKCOM layer code at all, while the distro's 4.13 build does (`cv::dnn::Layer::initVkCom`) — so on 5.x
  that `VULKAN` entry is the core Vulkan HAL being compiled in, not a dnn execution path. An OpenCV
  **4.x** build with `-DWITH_VULKAN=ON` is the one that puts these tokens on the GPU.
- **A token is a `(backend, target)` pair, and some pairs are deliberately not tokens.** OpenCL is not
  a backend (it is the `OPENCV` backend's own OpenCL implementation, the 4.x engine); Vulkan is its own
  `DNN_BACKEND_VKCOM`; `openvino` and `npu` share the `INFERENCE_ENGINE` backend and differ only in the
  device. Left out on purpose: `MYRIAD` (the NCS2 USB stick — OpenVINO dropped it in 2023, and it used
  to be what `openvino` asked for, which made that token unusable without one plugged in), `HDDL`,
  `FPGA`, `CUDA_FP16`, and `CPU_FP16` (added in OpenCV 4.10, so the CI build — distro 4.6 — cannot even
  name it). Adding one is one row in the table plus one assertion in the test.

`ctest` target `backend_tokens` pins all of it — the table, each token's `(backend, target)` mapping,
that our support check agrees with `getAvailableTargets`, the refusal path, and the version split —
with no weights.

A display is required (`cv::imshow`); on a headless machine use `xvfb-run` or an `Xvfb`
display.

**What the window draws.** One line of text per box, plus one legend line:

```
alice 0.9990          box = tracked face (thin orange box = carried by the tracker, no
? 0.3012                detection behind it this frame; its label is the last measured one)
Inference time: <detect + embed> ms
box number = best match cosine, match if >= 0.45  |  gallery 3
```

- The number on the box is the **identity** score by default (`display.label: detector` puts
  YuNet's confidence there instead). It is the same number `identify` and the HTTP/MCP shells
  decide on — `recognize_frame` goes through the same `Gallery::best_match`, and `best_match`
  fills the best score even when it *rejects* the match, which is why a `?` face still shows how
  close it was. Showing it instead of the detection confidence costs nothing: measured 0.05 ms for
  all labels at 8 faces, against 5.9 ms to embed one face (3.1 ms with MobileFaceNet).
- The legend is not decoration. The identity score is a **max over the whole gallery**, so 0.60 in a
  3-person gallery and 0.60 in a 610-person gallery are not the same statement (the same 0.20 threshold
  means 99.7% false accepts at N=610 and ~1.3% at N=3). Written out next to the number is cheaper than
  pretending it is a probability.
- Carried (predicted) boxes keep the last *measured* label and score for at most `tracker.max_lost`
  frames and are never re-embedded — predicted landmarks are fine to draw and garbage to embed.
- Numbers are only comparable **within one path**: for a file source the window decodes through
  `cv::VideoCapture` (FFmpeg) while `identify`/`compare` use `cv::imread`. On the docs' `meir.jpg`
  those decoders differ by mean 1.23 / max 97 per channel over 88% of pixels, and the same photo
  self-matches 1.000000 through `imread`, and the number the window composes for that same face is
  0.9990 (its embedding against the enrolled record: 0.998992; with MobileFaceNet 0.998847). Not a bug
  in either —
  do not chase a demo score that disagrees with `identify`.
 Model/data paths are relative to the working directory, so by default run the
binary from `build/`; set `paths.root` (in a config file or with `--set`) to anchor them
elsewhere (see [Configuration](configuration.md#configuration)).

Headless sanity check (no camera attached):

```sh
./facer 1
# Loaded 2 person(s) from ./data/
# ...
# Cannot open source: 1        (exit status != 0)
```

`Loaded N person(s)` confirms the models and the registration set loaded. Everything
OpenCV prints between those two lines (FFmpeg "Camera index out of range", GStreamer
video-position warnings) is backend noise from probing devices, not a bug in this
program.

---
