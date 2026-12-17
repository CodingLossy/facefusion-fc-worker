# FaceFusion 3.0.0 Serverless GPU Worker

一个轻量化、无状态、支持流式二进制直出的 **FaceFusion 3.0.0 GPU HTTP 服务封装**，专为按量计费的云端 Serverless GPU（如阿里云函数计算 FC 3.0）或单机 GPU Docker 服务器设计。

## 特性

- **视频换脸（固定 720p 30fps）**：不限制输入视频容器格式、分辨率与时长，自动识别横竖屏旋转信息并标准化为 `1280x720` 或 `720x1280` 恒定 30 帧，支持输出 `mp4` / `mov` / `mkv` / `webm`。
- **图片换脸**：支持任意常见输入图片格式（自动转 RGB 并校正 EXIF 旋转），支持输出 `jpg` / `png` / `webp`。
- **双输入通道**：同时支持 `multipart/form-data` 二进制文件流直传与公网 HTTP/HTTPS URL 输入。
- **零云盘依赖、低内存流式回传**：1 MB 分块读写，处理完直接流式返回二进制结果并自动清理 `/work` 临时目录。
- **内置单页 HTML Demo**：打开 `demo/index.html` 即可拖拽上传图片和视频、实时预览成片并点击下载。
- **国内构建友好**：默认使用 NVIDIA 官方 `nvcr.io` 基础镜像、阿里云 APT/PyPI 源与 `hf-mirror.com` 模型镜像源，并对所有模型做字节数、CRC32 与 SHA256 严格校验。

---

## 许可证与合规声明

- 本仓库中的封装代码（`app.py`、`Dockerfile`、`build.sh`、`demo/index.html`）采用 MIT 协议开源，**不包含任何 AI 模型权重文件**。
- 构建脚本下载的 FaceFusion 3.0.0 源码及各预训练模型权重（如 InsightFace `inswapper_128_fp16` / `arcface_w600k_r50`、Ultralytics `yoloface_8n` 等）均遵循各自上游许可证。其中 InsightFace 预训练权重限定为**仅限非商业研究使用**，Ultralytics YOLO 采用 **AGPL-3.0** 协议。
- **默认配置仅限私有非商业学习与测试使用**。如需商业使用，必须自行联系上游获取商业授权或替换为具备明确商业许可的模型权重，并遵守当地深度合成与个人信息保护相关法律法规。

---

## 目录结构

```text
facefusion-fc-worker/
├── app.py            # FastAPI 无状态流式换脸服务（视频 720p30 + 图片 + 可选输出格式）
├── Dockerfile        # CUDA 12.4 + cuDNN + ONNXRuntime-GPU 1.19.2 + FaceFusion 3.0.0
├── build.sh          # 模型下载校验 + Docker 构建推送脚本
├── demo/
│   └── index.html    # 单文件本地网页 Demo（支持拖拽上传、格式选择、在线预览与保存）
├── .env.example      # 环境变量示例
├── .dockerignore
└── .gitignore
```

---

## 一、构建镜像

在安装了 `docker`、`python3`、`curl`、`sha256sum` 的 Linux 机器上（无需 GPU 即可构建）：

```bash
# 仅下载并校验 10 个模型（约 0.91 GB）
bash build.sh --private-eval --prepare-only

# 构建本地镜像（默认标签 facefusion-720p30-worker:3.0.0-v5）
bash build.sh --private-eval

# 构建并推送到你的私有镜像仓库（例如阿里云 ACR）
docker login <你的镜像仓库域名>
IMAGE_REPO=<你的镜像仓库地址> \
IMAGE_TAG=3.0.0-v5 \
bash build.sh --private-eval --push
```

海外服务器可将源切回官方默认：

```bash
APT_MIRROR="" \
PIP_INDEX_URL="" \
MODEL_BASE_URL="https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0" \
bash build.sh --private-eval
```

---

## 二、推荐部署方式对比

### 方式 1：阿里云函数计算 FC 3.0 GPU（推荐：个人 / 低频 / 中小规模）

- **适用场景**：日请求量在几百次以内，追求**闲置 0 费用**、按实际秒数付费。
- **推荐配置**：
  - 运行环境：自定义镜像（选择你的 ACR 镜像标签，后续更新务必用新标签，不要覆盖正在使用的旧标签）
  - 启动命令：默认模式
  - 监听端口：`9000`
  - 执行超时：`600` 秒（长视频可调至 `1800` 秒）
  - 实例规格：GPU Tesla 16 GB 显存 / 4 vCPU / 16 GB 内存 / 10 GB 临时磁盘
  - **单实例并发度**：`1`（避免并发请求冲突）
  - **最小实例数**：`0`（避免 24 小时保活扣费）
  - **延时释放弹性实例**：关闭（避免闲置期产生浅休眠费用）
  - HTTP 触发器：认证方式选“无需认证”（由容器内 `X-Internal-Token` 鉴权），勾选 `GET` / `POST`
  - 环境变量：配置 `INTERNAL_API_TOKEN`；若使用浏览器 Demo，再加 `ENABLE_CORS=1`
- **注意**：FC HTTP 触发器对单次请求/响应体有体积上限，超长视频建议在后端改用对象存储转存。

### 方式 2：单机 GPU 服务器 Docker 部署（推荐：高频调用 / 超长视频）

- **适用场景**：需要处理几十 MB 以上超长视频、不受 Serverless 网关体积/超时限制，或已有包月 GPU 服务器。
- **启动命令**（需宿主机已安装 NVIDIA Container Toolkit）：

```bash
cp .env.example .env.local
# 编辑 .env.local，设置 INTERNAL_API_TOKEN 等参数

mkdir -p /data/ff-work && chown 10001:10001 /data/ff-work
docker run -d --name ff-worker --gpus all \
  --env-file .env.local \
  -v /data/ff-work:/work \
  -p 127.0.0.1:9000:9000 \
  facefusion-720p30-worker:3.0.0-v5
```

### 方式 3：增量更新（只改 `app.py`）

已有基础镜像在仓库中时，只需 2 行 `Dockerfile` 即可秒级更新（可配合阿里云 ACR 云端免费构建，不消耗本地或业务机流量）：

```dockerfile
FROM <你的镜像仓库地址>:3.0.0-v4
COPY app.py /app/app.py
```

---

## 三、HTTP 接口文档

所有推理接口均在设置了 `INTERNAL_API_TOKEN` 时校验请求头 `X-Internal-Token`。

### 1. 健康检查
- `GET /health` -> `{"status":"ok"}`

### 2. 视频换脸（URL 输入）
- `POST /internal/swap-url` (`application/json`)
- 参数：
  - `face_url`（必填）：人脸图片 URL
  - `video_url`（必填）：目标视频 URL
  - `output_format`（可选，默认 `mp4`）：`mp4` | `mov` | `mkv` | `webm`
  - `orientation`（可选，默认跟随 `FORCE_ORIENTATION`）：`auto` | `landscape` | `portrait`

```bash
curl -X POST http://127.0.0.1:9000/internal/swap-url \
  -H "Content-Type: application/json" \
  -H "X-Internal-Token: your-token" \
  -d '{"face_url":"https://example.com/face.jpg","video_url":"https://example.com/source.mp4","output_format":"mp4"}' \
  -o output.mp4
```

### 3. 视频换脸（二进制文件流上传）
- `POST /internal/swap-upload` (`multipart/form-data`)
- 表单字段：`face`（文件）、`video`（文件）、`output_format`（可选，默认 `mp4`）、`orientation`（可选）

```bash
curl -X POST http://127.0.0.1:9000/internal/swap-upload \
  -H "X-Internal-Token: your-token" \
  -F "face=@face.jpg" \
  -F "video=@source.mp4" \
  -F "output_format=mp4" \
  -o output.mp4
```

### 4. 图片换脸（URL / 二进制文件流上传）
- `POST /internal/swap-image-url` (`application/json`)：`face_url`、`target_url`、`output_format`（`jpg` | `png` | `webp`，默认 `jpg`）
- `POST /internal/swap-image-upload` (`multipart/form-data`)：`face`（文件）、`target`（文件）、`output_format`（默认 `jpg`）

```bash
curl -X POST http://127.0.0.1:9000/internal/swap-image-upload \
  -H "X-Internal-Token: your-token" \
  -F "face=@face.jpg" \
  -F "target=@target.png" \
  -F "output_format=png" \
  -o output.png
```

---

## 四、使用建议

- **视频模板避坑**：制作换脸模板时，镜头切换尽量使用硬切、黑场或空镜转场，避免两张人脸半透明重叠的叠化转场（Crossfade），可显著减少转场瞬间的面部闪烁。
- **单实例并发**：容器内部通过信号量限制单实例同一时间只跑 1 个 GPU 任务，忙时返回 HTTP `429`（`ERR_WORKER_BUSY`），由调用方排队或由 FC 按并发度 `1` 自动扩容。
