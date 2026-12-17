#!/usr/bin/env bash
# FaceFusion 3.0.0 Serverless GPU Worker Builder (private, non-commercial testing by default).
set -Eeuo pipefail
trap 'printf "Build stopped at line %s; no new image is guaranteed.\n" "$LINENO" >&2' ERR

private_eval=0
prepare_only=0
do_push=0

for arg in "$@"; do
  case "$arg" in
    --private-eval) private_eval=1 ;;
    --prepare-only) prepare_only=1 ;;
    --push) do_push=1 ;;
    *)
      echo "Usage: bash build.sh --private-eval [--prepare-only] [--push]" >&2
      exit 2
      ;;
  esac
done

if [[ "$private_eval" -ne 1 ]]; then
  echo "Usage: bash build.sh --private-eval [--prepare-only] [--push]" >&2
  echo "Confirm upstream model terms allow your usage before running." >&2
  exit 2
fi

if [[ "$prepare_only" -eq 1 && "$do_push" -eq 1 ]]; then
  echo "Cannot combine --prepare-only and --push." >&2
  exit 2
fi

for tool in curl python3 sha256sum; do
  command -v "$tool" >/dev/null || { echo "Missing required command: $tool" >&2; exit 2; }
done
if [[ "$prepare_only" -eq 0 ]]; then
  command -v docker >/dev/null || { echo "Missing required command: docker" >&2; exit 2; }
  docker version --format '{{.Server.Version}}' >/dev/null
fi

IMAGE_REPO="${IMAGE_REPO:-facefusion-720p30-worker}"
IMAGE_TAG="${IMAGE_TAG:-3.0.0-v5}"
FULL_IMAGE="${IMAGE_REPO}:${IMAGE_TAG}"

BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04}"
APT_MIRROR="${APT_MIRROR:-mirrors.aliyun.com}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
GITHUB_PROXY="${GITHUB_PROXY:-}"
if [[ -n "$GITHUB_PROXY" && "$GITHUB_PROXY" != */ ]]; then
  GITHUB_PROXY="${GITHUB_PROXY}/"
fi
MODEL_BASE_URL="${MODEL_BASE_URL:-https://hf-mirror.com/facefusion/models-3.0.0/resolve/main}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"
mkdir -p -- models

echo "Downloading or reusing 10 verified FaceFusion 3.0.0 models from: ${MODEL_BASE_URL}"
MODEL_BASE_URL="$MODEL_BASE_URL" python3 - <<'PYMODELS'
import concurrent.futures
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import zlib

BASE = os.environ["MODEL_BASE_URL"].rstrip("/")
ROOT = Path("models")
PINS = {
    '2dfan4': (97904803, 'a948738e'),
    'arcface_w600k_r50': (174388474, '1f5fefb8'),
    'bisenet_resnet_34': (93632546, '35d17a50'),
    'dfl_xseg': (70343569, '9eefe55c'),
    'fairface': (85170772, '10d79769'),
    'fan_68_5': (944321, '95c4a198'),
    'inswapper_128_fp16': (277680829, '32500ff1'),
    'kim_vocal_2': (66766794, 'c965a055'),
    'open_nsfw': (23598282, '657acb5a'),
    'yoloface_8n': (12659761, 'f9a0382f'),
}

def sums(path):
    crc = 0
    sha = hashlib.sha256()
    count = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 * 1024 * 1024), b""):
            crc = zlib.crc32(chunk, crc)
            sha.update(chunk)
            count += len(chunk)
    return count, f"{crc & 0xffffffff:08x}", sha.hexdigest()

def fetch(url, final, verify, limit):
    if final.is_file() and not final.is_symlink():
        result = verify(final)
        if result is not None:
            return result
    fd, tmp = tempfile.mkstemp(prefix=".part-", dir=ROOT)
    os.close(fd)
    path = Path(tmp)
    try:
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--proto-redir", "=https",
            "--connect-timeout", "20", "--max-time", "1200",
            "--retry", "4", "--retry-delay", "3", "--retry-max-time", "1200",
            "--max-filesize", str(limit), "--output", str(path), url,
        ], check=True)
        result = verify(path)
        if result is None:
            raise RuntimeError(f"Size or checksum mismatch: {final.name}")
        path.replace(final)
        final.chmod(0o644)
        return result
    finally:
        path.unlink(missing_ok=True)

def model(item):
    name, (size, expected_crc) = item
    data, checksum = ROOT / f"{name}.onnx", ROOT / f"{name}.hash"

    def verify_model(p):
        if p.stat().st_size != size:
            return None
        count, crc, sha = sums(p)
        return sha if count == size and crc == expected_crc else None

    print(f"Checking {name} ({size // 1048576} MiB)", flush=True)
    checksum.write_bytes(expected_crc.encode())
    checksum.chmod(0o644)
    h = hashlib.sha256(expected_crc.encode()).hexdigest()
    m = fetch(f"{BASE}/{data.name}", data, verify_model, size)
    return [(checksum.name, h), (data.name, m)]

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    files = [entry for pair in pool.map(model, PINS.items()) for entry in pair]
manifest = ROOT / "SHA256SUMS"
fd, tmp = tempfile.mkstemp(prefix=".manifest-", dir=ROOT)
tmp_path = Path(tmp)
try:
    with os.fdopen(fd, "w", encoding="ascii") as out:
        out.writelines(f"{sha}  {name}\n" for name, sha in sorted(files))
    tmp_path.chmod(0o644)
    tmp_path.replace(manifest)
finally:
    tmp_path.unlink(missing_ok=True)
PYMODELS

(cd models && sha256sum --strict -c SHA256SUMS)
if [[ "$prepare_only" -eq 1 ]]; then
  echo "Verified model files in ${SCRIPT_DIR}/models. Docker build skipped."
  exit 0
fi

build_args=(
  --platform linux/amd64
  --build-arg "BASE_IMAGE=${BASE_IMAGE}"
  --build-arg "APT_MIRROR=${APT_MIRROR}"
  --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}"
  --build-arg "GITHUB_PROXY=${GITHUB_PROXY}"
  -t "${FULL_IMAGE}"
)
for proxy_var in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY; do
  if [[ -n "${!proxy_var:-}" ]]; then
    build_args+=(--build-arg "${proxy_var}=${!proxy_var}")
  fi
done

echo "Building image: ${FULL_IMAGE}"
docker build "${build_args[@]}" .
docker image inspect "${FULL_IMAGE}" --format 'Image ready: {{.Id}} ({{.Os}}/{{.Architecture}})'

if [[ "$do_push" -eq 1 ]]; then
  echo "Pushing image: ${FULL_IMAGE}"
  docker push "${FULL_IMAGE}"
fi
