import os
import re
import hmac
import json
import math
import shutil
import signal
import logging
import tempfile
import threading
import subprocess
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ff-worker")

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
if os.getenv("ENABLE_CORS", "0") == "1":
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition", "X-Video-Width", "X-Video-Height", "X-Video-Fps"],
    )

SLOT = threading.BoundedSemaphore(1)
WORK_ROOT = Path(os.getenv("WORK_ROOT", "/work"))
FF_ROOT = Path("/app/facefusion")
ENCODER = os.getenv("VIDEO_ENCODER", "libx264")
DEFAULT_ORIENTATION = os.getenv("FORCE_ORIENTATION", "auto")  # auto | landscape | portrait
INTERNAL_API_TOKEN = os.environ.get("INTERNAL_API_TOKEN", "")
DEBUG_ERRORS = os.getenv("DEBUG_ERRORS", "0") == "1"

# 默认 0 表示不限制输入大小、时长、分辨率与超时
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", "0"))
MAX_VIDEO_BYTES = int(os.getenv("MAX_VIDEO_BYTES", "0"))
MAX_DURATION_SEC = float(os.getenv("MAX_DURATION_SEC", "0"))
MAX_DIMENSION = int(os.getenv("MAX_DIMENSION", "0"))
DOWNLOAD_TIMEOUT_SEC = int(os.getenv("DOWNLOAD_TIMEOUT_SEC", "180"))
NORMALIZE_TIMEOUT_SEC = int(os.getenv("NORMALIZE_TIMEOUT_SEC", "0"))
PROCESS_TIMEOUT_SEC = int(os.getenv("PROCESS_TIMEOUT_SEC", "0"))

CHUNK_SIZE = 1024 * 1024  # 1 MB 分块流式读写

VIDEO_FORMATS = {
    "mp4": "video/mp4",
    "mov": "video/quicktime",
    "mkv": "video/x-matroska",
    "webm": "video/webm",
}
IMAGE_FORMATS = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}


class SwapUrlRequest(BaseModel):
    model_config = {"extra": "forbid"}
    face_url: str = Field(..., min_length=8, max_length=2048)
    video_url: str = Field(..., min_length=8, max_length=2048)
    output_format: Literal["mp4", "mov", "mkv", "webm"] = "mp4"
    orientation: Optional[Literal["auto", "landscape", "portrait"]] = None


class SwapImageUrlRequest(BaseModel):
    model_config = {"extra": "forbid"}
    face_url: str = Field(..., min_length=8, max_length=2048)
    target_url: str = Field(..., min_length=8, max_length=2048)
    output_format: Literal["jpg", "jpeg", "png", "webp"] = "jpg"


def verify_token(x_internal_token: Optional[str]):
    if INTERNAL_API_TOKEN:
        if not x_internal_token:
            raise HTTPException(status_code=401, detail="ERR_UNAUTHORIZED")
        try:
            ok = hmac.compare_digest(x_internal_token.encode("utf-8"), INTERNAL_API_TOKEN.encode("utf-8"))
        except Exception:
            ok = False
        if not ok:
            raise HTTPException(status_code=401, detail="ERR_UNAUTHORIZED")


def validate_config():
    if ENCODER not in {"libx264", "h264_nvenc"} or DEFAULT_ORIENTATION not in {"auto", "landscape", "portrait"}:
        raise HTTPException(status_code=500, detail="ERR_SERVER_CONFIG")


def download_url_to_file(url: str, local_path: str, max_bytes: int):
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("ERR_INVALID_URL")
    req = urllib.request.Request(url.strip(), headers={"User-Agent": "FaceFusion-Worker/3.0"})
    timeout = DOWNLOAD_TIMEOUT_SEC if DOWNLOAD_TIMEOUT_SEC > 0 else None
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(local_path, "wb") as f:
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                downloaded += len(chunk)
                if max_bytes > 0 and downloaded > max_bytes:
                    raise ValueError("ERR_FILE_TOO_LARGE")
                f.write(chunk)
    except ValueError:
        raise
    except Exception as exc:
        logger.warning("Download failed for %s: %s", url, exc)
        raise ValueError("ERR_DOWNLOAD_FAILED")
    if downloaded == 0:
        raise ValueError("ERR_DOWNLOAD_EMPTY")


def save_upload_to_file(upload: UploadFile, local_path: str, max_bytes: int):
    written = 0
    with open(local_path, "wb") as f:
        while True:
            chunk = upload.file.read(CHUNK_SIZE)
            if not chunk:
                break
            written += len(chunk)
            if max_bytes > 0 and written > max_bytes:
                raise ValueError("ERR_FILE_TOO_LARGE")
            f.write(chunk)
    if written == 0:
        raise ValueError("ERR_EMPTY_UPLOAD")


def run_process(command, timeout=None, *, cwd=None, env=None):
    effective_timeout = timeout if (timeout is not None and timeout > 0) else None
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as process:
        try:
            out_bytes, _ = process.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
        if process.returncode:
            tail = (out_bytes or b"").decode("utf-8", errors="replace")[-1000:]
            logger.error("Command failed (code=%s): %s | output tail: %s", process.returncode, command[0], tail)
            raise subprocess.CalledProcessError(process.returncode, command, output=tail)


def normalize_image(src: str, dst: str):
    try:
        run_process([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file,pipe",
            "-i", src, "-frames:v", "1", "-pix_fmt", "yuvj420p", "-q:v", "2", dst,
        ], timeout=30)
    except subprocess.CalledProcessError:
        raise ValueError("ERR_INVALID_IMAGE")
    if not os.path.isfile(dst) or os.path.getsize(dst) == 0:
        raise ValueError("ERR_INVALID_IMAGE")


def probe_and_validate_video(video_path: str):
    cmd = [
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "v:0",
        "-show_streams", "-show_format", "-of", "json", video_path
    ]
    try:
        out = subprocess.check_output(cmd, timeout=30).decode("utf-8")
        data = json.loads(out)
        stream = data["streams"][0]
        width = int(stream["width"])
        height = int(stream["height"])
        duration = float(data.get("format", {}).get("duration", 0) or 0)

        rotation = 0
        for s in stream.get("side_data_list", []):
            if "rotation" in s:
                rotation = round(float(s["rotation"]))
                break
        if rotation == 0:
            tag_rot = stream.get("tags", {}).get("rotate")
            if tag_rot is not None:
                rotation = round(float(tag_rot))
        if abs(rotation) % 180 == 90:
            width, height = height, width
    except Exception as exc:
        logger.warning("ffprobe failed for %s: %s", video_path, exc)
        raise ValueError("ERR_INVALID_VIDEO")

    if width <= 0 or height <= 0:
        raise ValueError("ERR_INVALID_VIDEO")
    if MAX_DURATION_SEC > 0 and (not math.isfinite(duration) or duration <= 0 or duration > MAX_DURATION_SEC):
        raise ValueError("ERR_VIDEO_DURATION_EXCEEDED")
    if MAX_DIMENSION > 0 and max(width, height) > MAX_DIMENSION:
        raise ValueError("ERR_VIDEO_RESOLUTION_EXCEEDED")
    return width, height


def resolve_expected_size(w: int, h: int, orientation: Optional[str] = None) -> tuple:
    mode = orientation or DEFAULT_ORIENTATION
    if mode == "landscape":
        return (1280, 720)
    if mode == "portrait":
        return (720, 1280)
    return (1280, 720) if w >= h else (720, 1280)


def frame_filter(width: int, height: int) -> str:
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
        f"force_divisible_by=2,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30"
    )


def normalize_video(src: str, dst: str, width: int, height: int):
    run_process([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file,pipe",
        "-i", src, "-map", "0:v:0", "-map", "0:a:0?",
        "-map_metadata", "-1", "-vf", frame_filter(width, height),
        "-vsync", "cfr", "-r", "30",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", dst,
    ], timeout=NORMALIZE_TIMEOUT_SEC)


def validate_mp4_output(path: str, expected: tuple):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise ValueError("ERR_FACE_SWAP_EMPTY")
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,codec_name",
        "-of", "json", path
    ], timeout=30)
    try:
        stream = json.loads(raw)["streams"][0]
        actual = (int(stream["width"]), int(stream["height"]))
        avg_fps = float(Fraction(stream["avg_frame_rate"]))
        r_fps = float(Fraction(stream["r_frame_rate"]))
        valid = (
            actual == expected
            and stream["codec_name"] == "h264"
            and abs(avg_fps - 30.0) < 0.05
            and abs(r_fps - 30.0) < 0.05
        )
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        valid = False
    if not valid:
        raise ValueError("ERR_OUTPUT_SPEC")


def convert_video_container(src_mp4: str, dst_path: str, fmt: str):
    if fmt in {"mov", "mkv"}:
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file,pipe",
            "-i", src_mp4, "-c", "copy", dst_path,
        ]
    elif fmt == "webm":
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file,pipe",
            "-i", src_mp4, "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "32",
            "-c:a", "libopus", "-b:a", "96k", dst_path,
        ]
    else:
        raise ValueError("ERR_UNSUPPORTED_FORMAT")
    run_process(cmd, timeout=NORMALIZE_TIMEOUT_SEC)


def convert_image_format(src_jpg: str, dst_path: str, fmt: str):
    if fmt == "png":
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src_jpg, "-frames:v", "1", dst_path]
    elif fmt == "webp":
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src_jpg, "-frames:v", "1", "-quality", "90", dst_path]
    else:
        raise ValueError("ERR_UNSUPPORTED_FORMAT")
    run_process(cmd, timeout=30)


def _common_ff_args(work_dir: str, source_path: str, target_path: str, output_path: str):
    return [
        "python3", "/app/facefusion/facefusion.py", "headless-run",
        "--source-paths", source_path,
        "--target-path", target_path,
        "--output-path", output_path,
        "--jobs-path", os.path.join(work_dir, "ff_jobs"),
        "--processors", "face_swapper",
        "--face-detector-model", "yoloface",
        "--face-landmarker-model", "2dfan4",
        "--face-detector-size", "640x640",
        "--face-detector-score", "0.45",
        "--face-landmarker-score", "0.4",
        "--face-selector-mode", "one",
        "--face-selector-order", "large-small",
        "--face-mask-types", "box", "occlusion",
        "--face-mask-blur", "0.4",
        "--face-swapper-model", "inswapper_128_fp16",
        "--execution-providers", "cuda",
        "--execution-thread-count", "4",
        "--execution-queue-count", "1",
        "--video-memory-strategy", "tolerant",
        "--skip-download",
    ]


def _run_video_pipeline(work_dir: str, raw_face: str, raw_video: str, output_format: str = "mp4", orientation: Optional[str] = None):
    fmt = output_format.lower().strip()
    if fmt not in VIDEO_FORMATS:
        raise ValueError("ERR_UNSUPPORTED_FORMAT")

    temp_ff_dir = os.path.join(work_dir, "ff_temp")
    os.makedirs(temp_ff_dir, exist_ok=True)
    norm_face = os.path.join(work_dir, "face.jpg")
    norm_video = os.path.join(work_dir, "norm_720p30.mp4")
    out_mp4 = os.path.join(work_dir, "output.mp4")

    normalize_image(raw_face, norm_face)
    w, h = probe_and_validate_video(raw_video)
    expected = resolve_expected_size(w, h, orientation)
    normalize_video(raw_video, norm_video, *expected)

    ff_cmd = _common_ff_args(work_dir, norm_face, norm_video, out_mp4) + [
        "--temp-frame-format", "jpg",
        "--output-video-encoder", ENCODER,
        "--output-video-resolution", f"{expected[0]}x{expected[1]}",
        "--output-video-fps", "30",
        "--output-video-preset", "veryfast",
        "--output-video-quality", "65",
    ]
    run_process(ff_cmd, timeout=PROCESS_TIMEOUT_SEC, cwd=FF_ROOT, env={**os.environ, "TMPDIR": temp_ff_dir})
    validate_mp4_output(out_mp4, expected)

    final_path = out_mp4
    if fmt != "mp4":
        final_path = os.path.join(work_dir, f"output.{fmt}")
        convert_video_container(out_mp4, final_path, fmt)

    headers = {
        "Content-Disposition": f'attachment; filename="output.{fmt}"',
        "X-Video-Width": str(expected[0]),
        "X-Video-Height": str(expected[1]),
        "X-Video-Fps": "30",
    }
    return final_path, VIDEO_FORMATS[fmt], headers


def _run_image_pipeline(work_dir: str, raw_face: str, raw_target: str, output_format: str = "jpg"):
    fmt = output_format.lower().strip()
    if fmt not in IMAGE_FORMATS:
        raise ValueError("ERR_UNSUPPORTED_FORMAT")
    ext = "jpg" if fmt in {"jpg", "jpeg"} else fmt

    temp_ff_dir = os.path.join(work_dir, "ff_temp")
    os.makedirs(temp_ff_dir, exist_ok=True)
    norm_face = os.path.join(work_dir, "face.jpg")
    norm_target = os.path.join(work_dir, "target.jpg")
    out_jpg = os.path.join(work_dir, "output.jpg")

    normalize_image(raw_face, norm_face)
    normalize_image(raw_target, norm_target)

    ff_cmd = _common_ff_args(work_dir, norm_face, norm_target, out_jpg) + [
        "--output-image-quality", "90",
    ]
    run_process(ff_cmd, timeout=PROCESS_TIMEOUT_SEC, cwd=FF_ROOT, env={**os.environ, "TMPDIR": temp_ff_dir})
    if not os.path.isfile(out_jpg) or os.path.getsize(out_jpg) == 0:
        raise ValueError("ERR_FACE_SWAP_EMPTY")

    final_path = out_jpg
    if ext != "jpg":
        final_path = os.path.join(work_dir, f"output.{ext}")
        convert_image_format(out_jpg, final_path, ext)

    headers = {"Content-Disposition": f'attachment; filename="output.{ext}"'}
    return final_path, IMAGE_FORMATS[fmt], headers


def _stream_file_and_cleanup(path: str, cleanup_fn):
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(CHUNK_SIZE)
                if not chunk:
                    break
                yield chunk
    finally:
        cleanup_fn()


def _execute_streaming_job(prepare_inputs_fn, pipeline_fn):
    validate_config()
    if not SLOT.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="ERR_WORKER_BUSY", headers={"Retry-After": "3"})

    work_dir = tempfile.mkdtemp(dir=WORK_ROOT, prefix="job_")
    released = False

    def cleanup():
        nonlocal released
        if not released:
            released = True
            shutil.rmtree(work_dir, ignore_errors=True)
            SLOT.release()

    try:
        raw_src = os.path.join(work_dir, "src_raw")
        raw_tgt = os.path.join(work_dir, "tgt_raw")
        prepare_inputs_fn(raw_src, raw_tgt)
        out_path, media_type, extra_headers = pipeline_fn(work_dir, raw_src, raw_tgt)
        headers = {"Content-Length": str(os.path.getsize(out_path)), **extra_headers}
        return StreamingResponse(
            _stream_file_and_cleanup(out_path, cleanup),
            media_type=media_type,
            headers=headers,
        )
    except ValueError as ve:
        cleanup()
        err_code = str(ve) if re.fullmatch(r"ERR_[A-Z_]+", str(ve)) else "ERR_INVALID_INPUT"
        return JSONResponse(status_code=422, content={"status": "FAILED", "error_code": err_code})
    except subprocess.TimeoutExpired:
        cleanup()
        return JSONResponse(status_code=504, content={"status": "FAILED", "error_code": "ERR_PROCESS_TIMEOUT"})
    except Exception as exc:
        cleanup()
        logger.exception("Unhandled error during face swap: %s", exc)
        body = {"status": "FAILED", "error_code": "ERR_INTERNAL_PROCESSING"}
        if DEBUG_ERRORS:
            body["detail"] = str(getattr(exc, "output", None) or exc)[-1500:]
        return JSONResponse(status_code=500, content=body)


@app.post("/internal/swap-url")
def handle_swap_url(req: SwapUrlRequest, x_internal_token: Optional[str] = Header(default=None)):
    verify_token(x_internal_token)
    return _execute_streaming_job(
        lambda s, t: (
            download_url_to_file(req.face_url, s, MAX_IMAGE_BYTES),
            download_url_to_file(req.video_url, t, MAX_VIDEO_BYTES),
        ),
        lambda w, s, t: _run_video_pipeline(w, s, t, req.output_format, req.orientation),
    )


@app.post("/internal/swap-upload")
def handle_swap_upload(
    face: UploadFile = File(...),
    video: UploadFile = File(...),
    output_format: str = Form(default="mp4"),
    orientation: Optional[str] = Form(default=None),
    x_internal_token: Optional[str] = Header(default=None),
):
    verify_token(x_internal_token)
    return _execute_streaming_job(
        lambda s, t: (
            save_upload_to_file(face, s, MAX_IMAGE_BYTES),
            save_upload_to_file(video, t, MAX_VIDEO_BYTES),
        ),
        lambda w, s, t: _run_video_pipeline(w, s, t, output_format, orientation),
    )


@app.post("/internal/swap-image-url")
def handle_swap_image_url(req: SwapImageUrlRequest, x_internal_token: Optional[str] = Header(default=None)):
    verify_token(x_internal_token)
    return _execute_streaming_job(
        lambda s, t: (
            download_url_to_file(req.face_url, s, MAX_IMAGE_BYTES),
            download_url_to_file(req.target_url, t, MAX_IMAGE_BYTES),
        ),
        lambda w, s, t: _run_image_pipeline(w, s, t, req.output_format),
    )


@app.post("/internal/swap-image-upload")
def handle_swap_image_upload(
    face: UploadFile = File(...),
    target: UploadFile = File(...),
    output_format: str = Form(default="jpg"),
    x_internal_token: Optional[str] = Header(default=None),
):
    verify_token(x_internal_token)
    return _execute_streaming_job(
        lambda s, t: (
            save_upload_to_file(face, s, MAX_IMAGE_BYTES),
            save_upload_to_file(target, t, MAX_IMAGE_BYTES),
        ),
        lambda w, s, t: _run_image_pipeline(w, s, t, output_format),
    )


@app.get("/health")
def health():
    return {"status": "ok"}
