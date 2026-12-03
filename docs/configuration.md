# Configuration, registration and the knobs worth knowing

One table declares every tunable; the file parser, `--set`, range checks and `--dump-config` are all generated from it.

Deep dive split out of [README.md](../README.md), which keeps the short version.
Related: [evaluation.md](evaluation.md) for `recognize.thresh`, [models.md](models.md) for the model knobs

---

## Configuration

Every tunable is one entry in a single table (`knobs()` in `src/app/config.cpp`) with a dotted key.
The **same key** is used in the config file, in `--set`, and in `--dump-config` output —
there is one list, generated from that table, so it cannot drift out of sync.

Precedence: **built-in defaults < `--config` file < command line** (a later flag wins).

```sh
./facer --dump-config > config.example.yml    # the shipped example is generated, never hand-written
./facer 0 --config config.example.yml
./facer 0 --set recognize.thresh=0.35 --set tracker.detect_every=3
./facer 0 cuda batch                          # shorthand for --set dnn.backend=cuda --set dnn.batch_mode=1
```

The file format is flat `key: value` lines with `#` comments — no YAML parser, no nesting:

```yaml
paths.data_dir: ./data/        # one subfolder per enrolled person
recognize.thresh: 0.20
detector.conf_thresh: 0.60
tracker.detect_every: 1
```

Run `./facer --dump-config` for the complete list of keys, their defaults and what each one
does; it is generated from the table, so it is always current and self-documenting.

How bad input is handled, deliberately:

| input | result |
|---|---|
| unknown key in a file | warning naming the nearest valid key (`recogn_thresh` → “did you mean `recognize.thresh`”), then ignored |
| wrong type / out-of-range value | hard stop naming `file:line`, the key and the allowed range |
| unknown key after `--set` | hard stop — you typed it, you should hear about it |
| missing data dir | warning (`no one will be recognized`) |
| bad backend or missing model file | readable `Fatal: …`, non-zero exit — not a core dump |

**Backends.** `dnn.backend` takes `cpu | cuda | openvino | npu | opencl | opencl_fp16 | vulkan` —
each token is one `(backend, target)` pair, so `openvino` and `npu` are the same engine on different
devices — and which of those this OpenCV offers is checked against `cv::dnn::getAvailableTargets()` at
startup: a token the build does not offer stops the run with the reason (and the CMake flag that would
provide it) instead of running on CPU behind your back. "Offered" and "used" are two different
questions, and this machine shows both: CUDA / OpenVINO are not compiled in, so `cuda`, `openvino` and
`npu` are refused; Vulkan *is* compiled in (rebuilt 2026-12-03 with `-DWITH_VULKAN=ON`), so `vulkan` is
accepted — and OpenCV 5.x's graph engine then ignores the target and runs on CPU, which the pipeline
says out loud (measured: bit-identical features, same per-face cost). Detail and the measurements:
[Interfaces → demo](interfaces.md#demo--the-interactive-window).

**Paths.** Relative `paths.*` values are resolved against `paths.root`, which defaults to
the **working directory** — so a config file that only changes thresholds never moves your
assets. Anchoring is explicit; say so in the file:

```yaml
paths.root: .            # relative to this file's directory
paths.data_dir: ./data/
```

With that line `./build/facer 0 --config build/config.yml` works from the repo root, and
`--set paths.root=<dir>` does the same from the command line (relative to your shell's cwd).
Absolute values are used as given.

## Registration

`build/data/<name>/` containing that person's photos. At startup every photo is
detected, aligned and embedded; the per-person feature is the mean of the
**L2-normalized** embeddings, re-normalized. Photos with no detectable face are skipped.

Add people from the command line — validation happens before anything is written:

```sh
./facer enroll --name alice --dry-run a.jpg b.jpg   # validate, write nothing (default)
./facer enroll --name alice --yes a.jpg b.jpg        # copy into data/alice/
```

`--yes` copies only the photos that contain a usable face, never clobbers an existing file
(`_1` suffix) and restricts `--name` to one safe path component (`../evil`, `a/b` are
rejected). A **running** server keeps its in-memory gallery: restart it to pick up new photos.

More photos per person ⇒ more stable fused feature. Accuracy is dominated by how close
the recognition environment (distance, lighting, camera) is to the registration photos.

The built features are cached in `paths.gallery_index` (default `./gallery.idx`; an empty
value disables the cache). The index carries a fingerprint of the model files, the embedder
pre-processing contract, the OpenCV version (`CV_VERSION`) and of every
registration photo (path, size, mtime) — any change rebuilds it from the photos, so a change
in the preprocessing convention needs no migration step, and a corrupt index just rebuilds.

---

## Tuning

Tunables are config keys (defaults in `src/app/config.hpp`, full list via `--dump-config`); the
ones worth knowing:

| key | default | effect |
|---|---|---|
| `recognize.thresh` | `0.45` | cosine above which a match is reported. **Not a per-pair number** — see [Choosing the recognition threshold](evaluation.md#choosing-the-recognition-threshold-measured-not-chosen) below: `identify` takes a max over the whole gallery, so the same value means something different at every gallery size. The old default `0.2` admitted essentially every stranger to a 610-person gallery. |
| `display.rfactor` | `6` | display frame = `detector input × rfactor` = 960×720; the letterbox canvas and the coord scale for `draw()`/`putText()`. |
| `display.label` | `identity` | which number is drawn on the box: `identity` (the match cosine; for a rejected match the **closest** gallery cosine, so a non-match explains itself) or `detector` (YuNet's detection confidence). Costs no extra forward — both numbers already exist every frame. The identity number is a max over the whole gallery, so it is gallery-size dependent and not a probability; the demo draws `recognize.thresh` and the gallery size next to it. See [demo](interfaces.md#demo--the-interactive-window). |
| `detector.conf_thresh` / `detector.nms_thresh` / `detector.keep_top_k` | `0.6` / `0.3` / `750` | detection sensitivity and box suppression. |
| `tracker.iou` / `tracker.dist_ratio` | `0.30` / `0.60` | association gates: a detection is the same track if box IoU ≥ `iou` **or** its centre moved less than `dist_ratio` × box size. Two gates, not one: a face at the frame edge alternates between the whole-face box and the visible-part-only box (measured adjacent-frame IoU **0.37**), so IoU alone splits one face into two tracks that are both drawn forever. |
| `tracker.detect_every` / `tracker.max_lost` / `tracker.min_hits` | `1` / `5` / `2` | `detect_every` below; a confirmed track is carried — box *and* its last real label — for at most `max_lost` frames of pure prediction; a track needs `min_hits` detections before it is shown, so a detection that exists for one frame never reaches the screen. |
| `align.border` | `constant` | how to fill the part of the alignment window that falls outside the frame for edge-clipped faces: `constant` (black) / `reflect` / `replicate`. Does not move the warp; see the measurement above. |
| `embedder.mean_r/g/b` / `embedder.std_r/g/b` / `embedder.swap_rb` | `127.5` ×3 / `127.5` ×3 / `1` | the embedder's input contract: `y[c] = (p[c] − mean_c) / std_c`, **per channel**, over 0–255 aligned-face pixels, written in the order the model sees its channels. **This is a model contract, and the only knob family whose wrong value is completely invisible**: self-match stays `1.0000` while every stranger scores 0.8–0.9. Measured on the same three faces, `opencv_zoo`'s SFace under five conventions (cross-person cosine, alice↔bob): `mean 0, std 255` **+0.909**, `mean 127.5, std 127.5` **+0.903**, `mean 0, std 127.5` **+0.804**, `mean 127.5, std 1` **+0.783**, `mean 0, std 1` **+0.010** — only the last one is a working embedder, and all five report self-match `1.000000`. SFace bakes its normalisation into the graph (leading `_minusscalar0` / `scalar_op*` nodes), so it wants raw pixels; the default is `(p−127.5)/127.5`, what MobileFaceNet/ArcFace exports want. Two guards: `std_*` must be > 0, and a `mean_*` triple inside 0..1 with `std_*` below 8 is refused outright — that shape is a torchvision-style triple copied without multiplying by 255, and this pipeline feeds `u8` pixels. See [Swapping the embedder](models.md#swapping-the-embedder). |

Every knob in that list is in the gallery fingerprint, so changing one rebuilds the enrollment
index instead of silently reusing features built under a different pre-processing. That matters
most for this last row: an index built under one convention and queried under another produces
scores that look entirely plausible and are entirely meaningless.
