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
 "model":{"detector_model":"models/yunet_120x160.onnx","embedder_model":"models/mobilefacenet.onnx","gallery_size":2},
 "faces":[{"index":0,"bbox":[432.3328,201.9943,147.1088,165.7957],"det_score":0.9999,"aligned":true,
           "matched":{"person_id":"alice","score":1.0000},
           "top_k":[{"person_id":"alice","score":1.0000}]}]}
```

That run is `./facer identify --image data/alice/meir.jpg --top-k 2` in a directory whose `data/` holds
**exactly** those two people — the same public-domain NASA portraits the README screenshot enrolls, one
photo each (a scratch directory with `data/alice`, `data/bob` and a `models/` symlink works; extra
gallery entries change `gallery_size` and the ranking). The self-match is therefore exactly 1.0000 and
the numbers above are reproducible. `top_k` omits entries scoring
below the request's `min_score` (default `0`), which is why the other gallery entry — `-0.029` here,
an unrelated face — does not appear; timings are per-run and will differ on your machine.

`bbox` and `landmarks` are in **original-image pixels**, not in the detector's 160×120
space — the letterbox mapping is inverted for you.

### compare / verify — the same check without a server

```sh
./facer compare data/alice/meir.jpg data/bob/nelson.jpg   # {"cosine":-0.028715,...}
./facer verify  data/alice/meir.jpg --name alice           # {"verified":true,...}, exit 0
```

Both use the same `Pipeline::embed_image` + cosine as MCP `compare_faces` and HTTP
`/v1/compare`, so the interfaces cannot disagree about a face: measured `-0.028715` for the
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
./facer demo <source> [cpu|cuda|openvino] [batch|nobatch]
             [--config <path>] [--set key=value] [--dump-config]
```

`<source>` is either a **camera index** (any integer) or anything `cv::VideoCapture`
accepts — an image file, a video file, a camera device path, a URL/stream. A still image
is processed as its single frame; for non-camera sources the window stays open on the last
frame until you press `Esc`, instead of exiting immediately.

```sh
./facer 0                          # camera 0, CPU backend (legacy form of `demo`)
./facer demo 1 cuda                # CUDA backend (needs OpenCV built with CUDA)
./facer demo 0 openvino            # Inference Engine backend
./facer demo 0 nobatch             # force per-face forward passes
./facer photo.jpg                  # single image
./facer clip.mp4                   # video file
./facer "rtsp://host/stream"       # stream
./facer 0 --config config.yml      # load a config file (see Configuration)
./facer 0 --set recognize.thresh=0.35 --set tracker.detect_every=3
./facer --dump-config              # print the effective config and exit
```

A display is required (`cv::imshow`); on a headless machine use `xvfb-run` or an `Xvfb`
display. Model/data paths are relative to the working directory, so by default run the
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
