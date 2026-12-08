#!/usr/bin/env bash
# Download the GigaAM v4 RNNT release assets and verify their checksums.
#
# Usage:
#   scripts/download_models.sh [release-tag] [destination]
#
# The default release tag is models-v1 and the default destination is the
# models directory next to this repository. Set GIGAAM_GATEWAY_REPO to point at
# a fork, for example GIGAAM_GATEWAY_REPO=owner/repository.
set -euo pipefail

REPO="${GIGAAM_GATEWAY_REPO:-Ravino/gigaam-voice-gateway}"
TAG="${1:-models-v1}"
DEST="${2:-models}"
BASE="https://github.com/${REPO}/releases/download/${TAG}"

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required" >&2
    exit 1
fi

if ! command -v sha256sum >/dev/null 2>&1; then
    echo "sha256sum is required" >&2
    exit 1
fi

mkdir -p "${DEST}/gigaam-v4-rnnt" "${DEST}/gigaam-v4-rnnt-onnx"

fetch() {
    local asset="$1"
    local target="$2"
    if [[ -s "${target}" ]]; then
        printf 'exists: %s\n' "${target}"
        return
    fi
    printf 'download: %s\n' "${asset}"
    curl --fail --location --retry 5 --retry-delay 2 \
        --continue-at - --output "${target}.part" \
        "${BASE}/${asset}"
    mv "${target}.part" "${target}"
}

for asset in \
    v4_rnnt.ckpt \
    v4_rnnt_e2e_tokenizer.model \
    v4_rnnt_raw_tokenizer.model
do
    fetch "${asset}" "${DEST}/gigaam-v4-rnnt/${asset}"
done

for asset in \
    v4_rnnt_dynamic.streaming.json \
    v4_rnnt_dynamic.yaml \
    v4_rnnt_dynamic_e2e_decoder.onnx \
    v4_rnnt_dynamic_e2e_joint.onnx \
    v4_rnnt_dynamic_e2e_tokenizer.model \
    v4_rnnt_dynamic_stream_frontend.onnx \
    v4_rnnt_dynamic_stream_step_int8w.bin \
    v4_rnnt_dynamic_stream_step_int8w.xml
do
    fetch "${asset}" "${DEST}/gigaam-v4-rnnt-onnx/${asset}"
done

fetch "SHA256SUMS" "${DEST}/SHA256SUMS"

echo "verifying checksums"
(
    cd "${DEST}"
    sha256sum --check SHA256SUMS
)

echo "models are ready in ${DEST}"
