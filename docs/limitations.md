# Limitations, in full

The complete list, including a defect in the pinned detector export and how it is contained.

Deep dive split out of [README.md](../README.md), which keeps the short version.
Related: [evaluation.md](evaluation.md), [models.md](models.md), [architecture.md](architecture.md)

---

## Limitations

- Frames from any source are letterboxed onto a fixed 960×720 canvas, so **aspect ratio is
  preserved**; non-4:3 sources get black bars in the window. The price of that simplicity:
  the detector still runs on the whole padded frame at 160×120, so on an extreme aspect
  (portrait phone frame) the face occupies fewer detector pixels than a crop-aware
  pipeline would give it.
- `identify` / `serve` / `mcp` are headless, but there is no batch mode that writes
  annotated images: the only visual output is the `demo` window, which needs a display.
- **Liveness (spoofing) is opt-in and its threshold is not yet calibrated on physical replay.**
  `spoof.thresh`'s default `0.0` is exactly upstream's argmax==Real; the replay half of the
  calibration needs a camera pointed at a phone screen / a printed photo — a hand-run session, not
  a ctest. And on the shipped historical-portrait corpus **48 of 66 enrolled photos score below 0**
  at that threshold: MiniFASNet was trained on modern photography, and century-old printed
  reproductions have print-like grain by construction, so the model flags them. Enabling the
  feature against this `data/` therefore rejects most enrolled historical faces until a calibrated
  threshold exists — see [spoofing.md](spoofing.md) for the measured distribution and the
  calibration command.
- YuNet's landmarks are coarse: fit residuals are 3–5 px and detection boxes jitter by
  ~5 px frame to frame. Identity assignment is robust to this; box edges are not perfectly
  still.
- Detection runs at a fixed 160×120, so **very small or very distant faces** are missed;
  there is no image pyramid / tiling pass.
- Recognition scales linearly with the enrolled population (`O(N)` scan per face — a few
  microseconds per person at 512-d, so 10k people is still only tens of ms). The real ceiling
  at large N is **accuracy, not compute**: at the default threshold the 1:N false-accept rate
  is 1.3% at 610 people and 3.0% at 1680 (those two are LFW-with-MobileFaceNet numbers — the
  shipped threshold was calibrated on them), and the threshold that FAR=1e-3 would require (≈0.71)
  already rejects 29% of genuine faces at that gallery size
  ([Choosing the recognition threshold](evaluation.md#choosing-the-recognition-threshold-measured-not-chosen)).
  A gallery of thousands needs a stronger embedder and/or a two-stage search (ANN candidate set,
  then re-verify at a per-candidate threshold), not just an index.
- The example gallery the docs and the screenshot use holds 2 identities with 1 photo each (the
  public-domain NASA portraits, enrolled as `alice` and `bob`) — useful as a regression signal,
  **not** an accuracy benchmark. Nothing in the repo is a labeled face dataset; the accuracy numbers
  come from LFW via `./facer evaluate`, which needs the corpus downloaded separately and is run by hand
  (`http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz` — that hostname does not resolve from the
  machine this project is developed on, so the LFW numbers were measured once and are labelled as
  such; any public corpus with ≥3 photos per person works, see
  [Comparing embedders](evaluation.md#comparing-embedders-matched-far-not-a-fixed-threshold)).
- The pinned **fused** YuNet export computes its last level unreliably under OpenCV 4.13:
  6 of its 1076 anchors (stride 64) come out buffer-state dependent — per Net instance, and
  stable for that instance — which is how `nan` scores and ghost boxes once reached clients.
  `PriorBox::decode` filters those candidates out (finite score + a box that could be a face
  in this frame), so they never surface in an API. The per-level export
  (`face_detection_yunet_2023mar.onnx`) showed 0/44 forwards affected, but has never been run
  through the augmentation harness, so it is not the default. Measured against an onnxruntime
  reference on OpenCV 5.1.0, those 6 anchors agree within 2e-8 (4.13 deviates by 8.2e-2), so this is
  a property of 4.13's classic engine rather than of the graph — and the gates are kept because they
  filter garbage scores on **either** version.
- **OpenCV major versions are supported, but they are not numerically interchangeable.** The code
  builds and runs on 4.13.0 and 5.1.0; CI only ever compiles the distro 4.x, so the 5.x path is
  verified by hand. Measured across the two: `compare` alice↔bob **−0.028715** vs **−0.027679** — a
  1e-3 shift in numbers that are published elsewhere in these docs. Switching versions also rebuilds
  the enrollment index, since the version is part of its digest. The what/why, including the
  decoder-vs-network attribution: [Which OpenCV version](models.md#which-opencv-version).
- **GPU backends are refused, never faked — and accepted ones are announced.** `dnn.backend` accepts
    `cpu | cuda | openvino | npu | opencl | opencl_fp16 | vulkan`, and "does this build offer it" is
    asked of `cv::dnn::getAvailableTargets()` rather than hardcoded: this project's OpenCV has no CUDA /
    OpenVINO plugin, so `cuda`, `openvino` and `npu` stop the run naming the CMake flag a rebuild would
    need. Vulkan *is* compiled in (OpenCV 5.1.0 rebuilt 2026-12-03 with `-DWITH_VULKAN=ON`), so `vulkan`
    is accepted — and then the 5.x graph engine ignores the target and the run is bit-identical to CPU
    (same box, same conf, `cos = 1.0000000`, same per-face cost), which the pipeline prints as a
    `warning:` instead of letting you benchmark a CPU run. The `VULKAN` entry there is the core Vulkan
    HAL, not a dnn execution path: 5.1's `libopencv_dnn` exports no VKCOM layer code, while a 4.13 build
    does (`cv::dnn::Layer::initVkCom`) — an OpenCV **4.x** build with `-DWITH_VULKAN=ON` is the one that
    would use it. CPU remains the tested default; that `warning:` line appears whenever the pipeline
    accepts a token whose target the engine will ignore.
- Seven `ctest` targets cover the decode gates, the tracker harness, admission accounting, the
  evaluation report, the embedder preprocessing contract (`preprocess`), the backend token table and
  its capability gate (`backend_tokens`), and the source layout itself (`layers`: include direction
  plus "every `.cpp` is listed in `CMakeLists.txt`") — all without model weights, in ~0.9 s. CI
  (`.github/workflows/ci.yml`: ubuntu-24.04 + distro `libopencv-dev`, i.e. OpenCV **4.x**) runs exactly
  those seven on every
  push, plus two guards a human used to eyeball — `./facer --dump-config` byte-equals
  `config.example.yml`, and `./facer compaer` is refused as an unknown subcommand. It fetches no weights
  and no photos, so there is still no CI for accuracy, latency or serving behaviour, and no lint config;
  the accuracy path is exercised only by `./facer evaluate`, which needs a real dataset and is therefore
  run by hand.

---
