ARG BASE_IMAGE=nvcr.io/nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
FROM ${BASE_IMAGE}

ARG APT_MIRROR=mirrors.aliyun.com
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG GITHUB_PROXY=""

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    WORK_ROOT=/work \
    HOME=/home/worker

RUN set -eux; \
    if [ -n "$APT_MIRROR" ] && [ -f /etc/apt/sources.list ]; then \
      sed -i "s|http://archive.ubuntu.com|http://${APT_MIRROR}|g; s|http://security.ubuntu.com|http://${APT_MIRROR}|g" /etc/apt/sources.list; \
    fi; \
    apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl ffmpeg git libgl1 libglib2.0-0 zlib1g python3 python3-pip; \
    rm -rf /var/lib/apt/lists/*; \
    groupadd --gid 10001 worker; \
    useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin worker; \
    install -d -m 0700 -o worker -g worker /work

WORKDIR /app

RUN set -eux; \
    PIP_ARGS=""; \
    if [ -n "$PIP_INDEX_URL" ]; then PIP_ARGS="-i $PIP_INDEX_URL"; fi; \
    python3 -m pip install --upgrade pip $PIP_ARGS; \
    git clone --depth 1 --branch 3.0.0 "${GITHUB_PROXY}https://github.com/facefusion/facefusion.git" /app/facefusion; \
    test "$(git -C /app/facefusion rev-parse HEAD)" = e24133cbb1c77c2aeb938fc17d4b42528119e380; \
    rm -rf /app/facefusion/.git; \
    sed 's/^onnxruntime==1\.19\.2$/onnxruntime-gpu==1.19.2/' /app/facefusion/requirements.txt > /tmp/worker-req.txt; \
    grep -qx 'onnxruntime-gpu==1.19.2' /tmp/worker-req.txt; \
    python3 -m pip install $PIP_ARGS -r /tmp/worker-req.txt; \
    python3 -m pip install $PIP_ARGS "fastapi>=0.110,<1" "uvicorn>=0.29,<1" "pydantic>=2,<3"; \
    python3 -m pip check; \
    rm /tmp/worker-req.txt

COPY models/ /app/facefusion/.assets/models/
RUN cd /app/facefusion && python3 facefusion.py headless-run --help >/dev/null
RUN cd /app/facefusion/.assets/models \
    && test -s SHA256SUMS \
    && test -s inswapper_128_fp16.onnx \
    && test -s dfl_xseg.onnx \
    && sha256sum --strict --check SHA256SUMS

COPY app.py /app/app.py
USER 10001:10001
EXPOSE 9000
CMD ["python3","-m","uvicorn","app:app","--host","0.0.0.0","--port","9000","--workers","1","--limit-concurrency","8"]
