#!/bin/sh
# Fetch model weights into build/models/ (gitignored).
#
#   ./scripts/get_models.sh [models_dir] [--with-yunet-320] [--check]
#
# By default: the 160x120 YuNet detector export, the default embedder
# (edgeface_xs_gamma_06.onnx) and the liveness model (MiniFASNetV2.onnx, only used when
# spoof.enabled=1 — fetched anyway, it is 1.7 MB).
# --with-yunet-320 additionally fetches opencv_zoo's 320x320 export (per-level head; the
# code recognizes it from the model's own layer names). It is not the default because it
# is not a free upgrade — see README.md, "Swapping models".
#
# Both fetched files are public downloads pinned to a checksum: nothing is redistributed
# by this repository, the script only ever pulls the pinned asset and verifies its digest.
# The registration photos (data/) are never fetched — see README.md, "Assets you must supply".
set -eu

# Pinned to the upstream commit that shipped this file. The path no longer exists on
# master (the repo was restructured), so a branch-name URL 404s; a commit SHA does not.
YUNET_160_URL="https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/1688402dbd9b9fc4a3a6793810f558b7407ff384/tasks/task1/onnx/yunet_120x160.onnx"
YUNET_160_SHA256="50ef07f702a31741ca46a4c0d947773b64143b9362780237bf0d427d6c79bab7"
YUNET_160_BYTES=345478

# Default embedder. Public release asset of yakhyo/edgeface-onnx (MIT; the export of
# "EdgeFace: Efficient Face Recognition Model for Edge Devices", TBIOM 2024). Pinned to the
# release tag rather than a branch, and checked by digest: an asset can be re-uploaded under
# the same name, and a silently different embedder means every enrolled feature and every
# published threshold is wrong while every command still succeeds.
# 112x112 in, 512-d out, ArcFace input contract (mean/std 127.5, swap_rb=1) — the default
# contract, so switching to it needs no preprocessing knobs.
EMBEDDER_URL="https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_xs_gamma_06.onnx"
EMBEDDER_SHA256="9206e2eb13a2761d7b5b76e13016d4b9acd3fa3535a9a09939f3adacd139a5ff"
EMBEDDER_BYTES=7277264

# Liveness (spoofing) model, used when spoof.enabled=1 (PLAN.md §14). Public release asset
# of yakhyo/face-anti-spoofing (tag 'weights'). Same pinning discipline as the embedder:
# an asset re-uploaded under the same name would silently change every verdict.
# Fixed 80x80 input, 3 logits (class 1 = Real), raw BGR 0..255 input.
SPOOF_URL="https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx"
SPOOF_SHA256="b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907"
SPOOF_BYTES=1743581

# Also pinned to the commit that shipped it ("update yunet to v2", 2023-06-06).
# Git-LFS hosted upstream: go through github.com/<repo>/raw/<commit>/<path>, which serves
# the LFS content. raw.githubusercontent.com would hand back the 131-byte pointer file.
YUNET_320_URL="https://github.com/opencv/opencv_zoo/raw/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_320_SHA256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_320_BYTES=232589

usage() {
    echo "usage: $0 [models_dir] [--with-yunet-320] [--check]"
    echo "  models_dir        where to write (default: build/models)"
    echo "  --with-yunet-320  also fetch the 320x320 per-level YuNet export"
    echo "  --check           verify what is already on disk against the pinned digests;"
    echo "                    touches no network, creates no directory, exit 1 on any"
    echo "                    missing file or digest mismatch"
}

MODELS_DIR=build/models
WITH_320=0
CHECK_ONLY=0
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
        --with-yunet-320) WITH_320=1 ;;
        --check) CHECK_ONLY=1 ;;
        *) MODELS_DIR=$arg ;;
    esac
done

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

fetch() {
    dest="$MODELS_DIR/$1"
    url=$2
    want=$3
    bytes=$4

    if [ -f "$dest" ] && [ "$(sha256 "$dest")" = "$want" ]; then
        echo "already present and verified: $dest"
        return 0
    fi

    echo "downloading $1 ($bytes bytes)..."
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 -o "$dest.part" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$dest.part" "$url"
    else
        echo "error: need curl or wget" >&2
        exit 1
    fi

    if [ "$(sha256 "$dest.part")" != "$want" ]; then
        rm -f "$dest.part"
        echo "error: checksum mismatch for $1 (expected $want)" >&2
        exit 1
    fi

    mv "$dest.part" "$dest"
    echo "ok: $dest"
}

# Digest check only (--check): the point is to answer "are these the bytes the project was
# measured against?" without a network round trip — the same question CI and a docs refresh ask.
verify() {
    dest="$MODELS_DIR/$1"
    want=$2
    if [ ! -f "$dest" ]; then
        echo "missing: $dest" >&2
        BAD=1
        return 0
    fi
    got=$(sha256 "$dest")
    if [ "$got" != "$want" ]; then
        echo "checksum mismatch: $dest" >&2
        echo "  got  $got" >&2
        echo "  want $want" >&2
        BAD=1
        return 0
    fi
    echo "verified: $dest ($(wc -c <"$dest") bytes)"
}

if [ "$CHECK_ONLY" = "1" ]; then
    BAD=0
    verify yunet_120x160.onnx "$YUNET_160_SHA256"
    verify edgeface_xs_gamma_06.onnx "$EMBEDDER_SHA256"
    verify MiniFASNetV2.onnx "$SPOOF_SHA256"
    if [ "$WITH_320" = "1" ]; then
        verify face_detection_yunet_2023mar.onnx "$YUNET_320_SHA256"
    fi
    if [ "$BAD" = "1" ]; then
        echo "--check: not all pinned files are present and verified" >&2
        exit 1
    fi
    echo "--check: all pinned files verified (no network used)"
    exit 0
fi

mkdir -p "$MODELS_DIR"

fetch yunet_120x160.onnx "$YUNET_160_URL" "$YUNET_160_SHA256" "$YUNET_160_BYTES"
fetch edgeface_xs_gamma_06.onnx "$EMBEDDER_URL" "$EMBEDDER_SHA256" "$EMBEDDER_BYTES"
fetch MiniFASNetV2.onnx "$SPOOF_URL" "$SPOOF_SHA256" "$SPOOF_BYTES"

if [ "$WITH_320" = 1 ]; then
    fetch face_detection_yunet_2023mar.onnx "$YUNET_320_URL" "$YUNET_320_SHA256" "$YUNET_320_BYTES"
    cat <<'EOF'
to use it, put this in your config file (see README.md, "Swapping models"):
  paths.detector_model: ./models/face_detection_yunet_2023mar.onnx
  detector.input_w: 320
  detector.input_h: 320
  display.rfactor: 3
EOF
fi
