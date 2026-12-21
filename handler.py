"""InfiniteTalk 4스텝(LightX2V FP8) 720p + Real-ESRGAN 1080p 업스케일 — RunPod 서버리스 워커.

계약(클론스튜디오 `services/api/app/console/infinitetalk_gateway.py` 와 같은 모양)
  입력  cond_video_url | cond_video_b64 : 인물 사진 또는 모션 베이스 영상(mp4)
        audio_url | audio_b64           : 조각 음성(wav/mp3)
        duration_seconds (선택)          : 조각 길이(초) — 최대 프레임 계산에 쓴다
        prompt (선택)                    : 강의 상황 영문 프롬프트
        steps (기본 4), size ("720p"), upscale ("1080p" | "off"), seed (42),
        fps (25), motion_frame (9), audio_guide_scale (2.0), text_guide_scale (1.0),
        sample_shift (5.0), return_mode ("url" | "b64"), r2_key (url 반환 시)
  출력  COMPLETED일 때 output = {video_url | video_b64, width, height, fps, duration,
        frames, upscale, upscale_engine, model, steps, seed, processing_time, r2_key}
        실패는 output = {error: "..."} (게이트웨이는 성공으로 바꾸지 않는다)

실행 환경
  * GPU: 48GB급(L40S·A40·RTX A6000·RTX 6000 Ada) 1장. 24GB 카드에서는 FP8 720p + offload를
    켜도 OOM 위험이 커서 서버리스 템플릿은 48GB로 고정한다.
  * 가중치는 네트워크 볼륨(`/runpod-volume/weights`)에 두고 `INFINITETALK_*_DIR` 로 경로를 덮어쓴다.
  * 이 파일은 GPU·torch가 없는 로컬에서도 import 할 수 있다(무거운 라이브러리는 실행 시 import).
    `build_command`·`parse_input`·`upgrade_command` 같은 순수 로직은 단위 테스트로 검증한다.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WORKER_VERSION = "infinitetalk-4step-720p-esrgan-1080p-v1"
MODEL_NAME = "Wan2.1 InfiniteTalk 14B (LightX2V 4-step FP8) + Real-ESRGAN"

REPO_DIR = Path(os.environ.get("INFINITETALK_REPO_DIR", "/opt/InfiniteTalk"))
CKPT_DIR = Path(
    os.environ.get("INFINITETALK_CKPT_DIR", "/runpod-volume/weights/Wan2.1-I2V-14B-480P")
)
QUANT_DIR = Path(
    os.environ.get(
        "INFINITETALK_QUANT_DIR",
        "/runpod-volume/weights/InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors",
    )
)
WAV2VEC_DIR = Path(
    os.environ.get("INFINITETALK_WAV2VEC_DIR", "/runpod-volume/weights/chinese-wav2vec2-base")
)
INFINITETALK_DIR = Path(
    os.environ.get(
        "INFINITETALK_WEIGHTS",
        "/runpod-volume/weights/InfiniteTalk/single/infinitetalk.safetensors",
    )
)
LORA_DIR = Path(
    os.environ.get(
        "INFINITETALK_LORA",
        "/runpod-volume/weights/lightx2v/lightx2v_I2V_14B_720p_cfg_step_distill_rank64_bf16.safetensors",
    )
)
ESRGAN_WEIGHTS = Path(
    os.environ.get(
        "INFINITETALK_ESRGAN_WEIGHTS",
        "/runpod-volume/weights/realesrgan/realesr-general-x4v3.pth",
    )
)
WEIGHTS_DIR = Path(os.environ.get("INFINITETALK_WEIGHTS_DIR", "/runpod-volume/weights"))
DEFAULT_PROMPT = (
    "A Korean lecturer speaking calmly and naturally to the camera in a bright studio, "
    "natural head and shoulder movement, clear facial expression, steady eye contact, "
    "professional lecture setting, high detail skin texture, consistent identity"
)
DEFAULT_STEPS = 4
MIN_STEPS = 4
MAX_STEPS = 8
DEFAULT_SIZE = "720p"
SIZE_WH = {"720p": (1280, 720)}
DEFAULT_UPSCALE = "1080p"
UPSCALE_OPTIONS = ("1080p", "off")
UPSCALE_WH = {1920, 1080}
DEFAULT_FPS = 25
DEFAULT_MOTION_FRAME = 9
MAX_AUDIO_SECONDS = 30.0
MAX_DURATION_SECONDS = 25.0
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_B64_OUTPUT_BYTES = int(os.environ.get("INFINITETALK_B64_CAP_MB", "24")) * 1024 * 1024
GEN_TIMEOUT = float(os.environ.get("INFINITETALK_GEN_TIMEOUT", "1800"))
FFMPEG_TIMEOUT = float(os.environ.get("INFINITETALK_FFMPEG_TIMEOUT", "600"))
COMFY_STEPS = 4


class WorkerInputError(ValueError):
    """입력 검증 실패 — output = {error: code: detail}."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _ffmpeg(name: str) -> str:
    return shutil.which(name) or name


def _https_download(url: str, target: Path, *, timeout: float = 300.0) -> int:
    if not str(url).startswith("https://"):
        raise WorkerInputError("url_invalid", "https URL만 받습니다.")
    request = urllib.request.Request(url, method="GET")
    total = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https 고정
            declared = str(response.headers.get("Content-Length") or "").strip()
            if declared.isdigit() and int(declared) > MAX_INPUT_BYTES:
                raise WorkerInputError("input_too_large", "입력 파일이 허용 크기를 넘었습니다.")
            with target.open("wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_INPUT_BYTES:
                        break
                    handle.write(chunk)
    except WorkerInputError:
        target.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001 - 원격 실패는 사유만 남긴다
        target.unlink(missing_ok=True)
        raise WorkerInputError(
            "download_failed", f"입력 내려받기 실패({type(exc).__name__})"
        ) from exc
    if total > MAX_INPUT_BYTES:
        target.unlink(missing_ok=True)
        raise WorkerInputError("input_too_large", "입력 파일이 허용 크기를 넘었습니다.")
    if total <= 0:
        target.unlink(missing_ok=True)
        raise WorkerInputError("input_empty", "내려받은 파일이 비어 있습니다.")
    return total


def _decode_b64(value: str, target: Path) -> int:
    try:
        blob = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise WorkerInputError("b64_invalid", "base64를 풀지 못했습니다.") from exc
    if not blob or len(blob) > MAX_INPUT_BYTES:
        raise WorkerInputError("input_too_large", "입력 크기가 허용 범위를 벗어났습니다.")
    target.write_bytes(blob)
    return len(blob)


def _materialize(
    data: dict[str, Any],
    *,
    url_key: str,
    b64_key: str,
    target: Path,
) -> Path:
    url = data.get(url_key)
    encoded = data.get(b64_key)
    if isinstance(url, str) and url.strip():
        _https_download(url.strip(), target)
        return target
    if isinstance(encoded, str) and encoded.strip():
        _decode_b64(encoded.strip(), target)
        return target
    raise WorkerInputError("input_missing", f"{url_key} 또는 {b64_key} 가 필요합니다.")


@dataclass(frozen=True)
class JobInput:
    cond_path: Path
    audio_path: Path
    cond_kind: str
    prompt: str
    steps: int
    size: str
    upscale: str
    seed: int
    fps: int
    motion_frame: int
    audio_guide_scale: float
    text_guide_scale: float
    sample_shift: float
    duration_seconds: float
    return_mode: str
    r2_key: str
    allow_lanczos_fallback: bool


def _clamp_float(value: Any, fallback: float, *, low: float, high: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(low, min(high, parsed))


def _clamp_int(value: Any, fallback: int, *, low: int, high: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return max(low, min(high, parsed))


def parse_input(event: Any, workdir: Path) -> JobInput:
    """RunPod event → 검증된 작업 입력. 입력 파일은 workdir 에 내려받는다."""

    if not isinstance(event, dict):
        raise WorkerInputError("input_invalid", "event는 객체여야 합니다.")
    data = event.get("input") if isinstance(event.get("input"), dict) else event
    if not isinstance(data, dict):
        raise WorkerInputError("input_invalid", "input 이 없습니다.")
    workdir.mkdir(parents=True, exist_ok=True)

    cond_name = data.get("cond_filename") or "cond"
    cond_suffix = Path(str(cond_name)).suffix.lower() or ".png"
    if cond_suffix not in {".png", ".jpg", ".jpeg", ".mp4", ".mov", ".webm"}:
        cond_suffix = ".png"
    cond_target = workdir / f"cond{cond_suffix}"
    cond_path = _materialize(
        data, url_key="cond_video_url", b64_key="cond_video_b64", target=cond_target
    )
    audio_target = workdir / "audio.wav"
    audio_path = _materialize(data, url_key="audio_url", b64_key="audio_b64", target=audio_target)

    kind_raw = str(data.get("cond_kind") or "").strip().lower()
    if kind_raw in {"video", "image"}:
        cond_kind = kind_raw
    else:
        cond_kind = "video" if cond_suffix in {".mp4", ".mov", ".webm"} else "image"

    size = str(data.get("size") or DEFAULT_SIZE).strip().lower()
    if size not in SIZE_WH:
        raise WorkerInputError("size_invalid", "size는 720p만 지원합니다.")
    upscale = str(data.get("upscale") or DEFAULT_UPSCALE).strip().lower()
    if upscale not in UPSCALE_OPTIONS:
        raise WorkerInputError("upscale_invalid", "upscale 은 1080p 또는 off 입니다.")
    return_mode = str(data.get("return_mode") or "b64").strip().lower()
    if return_mode not in {"url", "b64"}:
        raise WorkerInputError("return_mode_invalid", "return_mode 는 url 또는 b64 입니다.")

    duration = _clamp_float(data.get("duration_seconds"), 0.0, low=0.0, high=MAX_AUDIO_SECONDS)
    if duration <= 0:
        duration = probe_duration(audio_path)
    if not 0 < duration <= MAX_DURATION_SECONDS:
        raise WorkerInputError(
            "duration_invalid", f"조각 길이는 {MAX_DURATION_SECONDS:.0f}초 이하여야 합니다."
        )
    return JobInput(
        cond_path=cond_path,
        audio_path=audio_path,
        cond_kind=cond_kind,
        prompt=str(data.get("prompt") or DEFAULT_PROMPT).strip() or DEFAULT_PROMPT,
        steps=_clamp_int(data.get("steps"), DEFAULT_STEPS, low=MIN_STEPS, high=MAX_STEPS),
        size=size,
        upscale=upscale,
        seed=_clamp_int(data.get("seed"), 42, low=0, high=2**31 - 1),
        fps=_clamp_int(data.get("fps"), DEFAULT_FPS, low=15, high=30),
        motion_frame=_clamp_int(
            data.get("motion_frame"), DEFAULT_MOTION_FRAME, low=5, high=25
        ),
        audio_guide_scale=_clamp_float(
            data.get("audio_guide_scale"), 2.0, low=1.0, high=5.0
        ),
        text_guide_scale=_clamp_float(data.get("text_guide_scale"), 1.0, low=1.0, high=7.0),
        sample_shift=_clamp_float(data.get("sample_shift"), 5.0, low=1.0, high=15.0),
        duration_seconds=round(duration, 3),
        return_mode=return_mode,
        r2_key=str(data.get("r2_key") or "").strip(),
        allow_lanczos_fallback=bool(data.get("allow_lanczos_fallback", False)),
    )


def probe_duration(path: Path) -> float:
    """ffprobe 로 미디어 길이(초)를 잰다."""

    completed = subprocess.run(  # noqa: S603
        [
            _ffmpeg("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        timeout=60,
    )
    if completed.returncode != 0:
        raise WorkerInputError("probe_failed", "미디어 길이를 읽지 못했습니다.")
    try:
        return float((completed.stdout or b"").decode().strip())
    except ValueError as exc:
        raise WorkerInputError("probe_failed", "미디어 길이를 읽지 못했습니다.") from exc


def probe_video(path: Path) -> dict[str, Any]:
    """ffprobe 로 결과 영상의 width·height·fps·duration·frames 를 잰다."""

    completed = subprocess.run(  # noqa: S603
        [
            _ffmpeg("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        timeout=60,
    )
    if completed.returncode != 0:
        return {}
    try:
        data = json.loads((completed.stdout or b"{}").decode("utf-8", "replace"))
    except ValueError:
        return {}
    stream = (data.get("streams") or [{}])[0]
    rate = str(stream.get("r_frame_rate") or "25/1")
    try:
        num, den = rate.split("/")
        fps = round(float(num) / float(den), 3) if float(den) else DEFAULT_FPS
    except (ValueError, ZeroDivisionError):
        fps = DEFAULT_FPS
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": fps,
        "frames": int(stream.get("nb_frames") or 0),
        "duration": round(float((data.get("format") or {}).get("duration") or 0.0), 3),
    }


def build_command(
    job: JobInput,
    *,
    input_json: Path,
    save_file: Path,
    ckpt_dir: Path = CKPT_DIR,
    quant_dir: Path = QUANT_DIR,
    wav2vec_dir: Path = WAV2VEC_DIR,
    infinitetalk_dir: Path = INFINITETALK_DIR,
    lora_dir: Path = LORA_DIR,
    quant: str = "fp8",
    python_bin: str = "python3",
) -> list[str]:
    """InfiniteTalk `generate_infinitetalk.py` 실행 명령(4스텝 LightX2V LoRA·FP8·720P)."""

    command = [
        python_bin,
        "generate_infinitetalk.py",
        "--task",
        "infinitetalk-14B",
        "--size",
        f"infinitetalk-{job.size.replace('p', '')}",
        "--ckpt_dir",
        str(ckpt_dir),
        "--wav2vec_dir",
        str(wav2vec_dir),
        "--infinitetalk_dir",
        str(infinitetalk_dir),
        "--input_json",
        str(input_json),
        "--sample_steps",
        str(job.steps),
        "--sample_text_guide_scale",
        f"{job.text_guide_scale:g}",
        "--sample_audio_guide_scale",
        f"{job.audio_guide_scale:g}",
        "--sample_shift",
        f"{job.sample_shift:g}",
        "--mode",
        "streaming",
        "--motion_frame",
        str(job.motion_frame),
        "--frame_num",
        "81",
        "--max_frame_num",
        str(max(81, int(round(job.duration_seconds * job.fps)) + 25)),
        "--base_seed",
        str(job.seed),
        "--num_persistent_param_in_dit",
        "0",
        "--save_file",
        str(save_file),
    ]
    if job.text_guide_scale <= 1.0 and job.steps <= 4:
        # LightX2V 4스텝 증류 LoRA — 공식 README: text guidance 1, audio guidance 2 권장.
        command += ["--lora_dir", str(lora_dir), "--lora_scale", "1.0"]
    if quant in {"fp8", "int8"} and quant_dir.exists():
        command += ["--quant", quant, "--quant_dir", str(quant_dir)]
    return command


def _read_output_video(save_file: Path, workdir: Path) -> Path:
    """`save_video_ffmpeg` 가 `.mp4` 를 붙여 저장하는 경우까지 찾아낸다."""

    candidates = [
        save_file,
        save_file.with_suffix(".mp4"),
        Path(f"{save_file}.mp4"),
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate
    for found in sorted(workdir.glob("*.mp4")):
        if found.is_file() and found.stat().st_size > 1024:
            return found
    raise RuntimeError("generate_infinitetalk.py 가 결과 영상을 만들지 못했습니다.")


def generate_video(job: JobInput, workdir: Path) -> Path:
    """InfiniteTalk 로 720p 조각을 생성한다(4스텝 · LightX2V LoRA · FP8)."""

    if not (REPO_DIR / "generate_infinitetalk.py").is_file():
        raise RuntimeError(f"InfiniteTalk 저장소가 없습니다: {REPO_DIR}")
    input_json = workdir / "input.json"
    payload = {
        "prompt": job.prompt,
        "cond_video": str(job.cond_path),
        "cond_audio": {"person1": str(job.audio_path)},
    }
    input_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    save_file = workdir / "infinitetalk_raw"
    command = build_command(job, input_json=input_json, save_file=save_file)
    started = time.time()
    completed = subprocess.run(  # noqa: S603
        command,
        cwd=str(REPO_DIR),
        capture_output=True,
        timeout=GEN_TIMEOUT,
    )
    if completed.returncode != 0:
        tail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
        raise RuntimeError("InfiniteTalk 생성 실패: " + " | ".join(line[:200] for line in tail))
    raw = _read_output_video(save_file, workdir)
    print(f"[infinitetalk] generated {raw.name} in {time.time() - started:.1f}s", flush=True)
    return raw


def upscale_video(
    source: Path, target: Path, *, upscale: str, allow_lanczos_fallback: bool
) -> dict[str, Any]:
    """720p 결과를 Real-ESRGAN 으로 1920×1080 으로 올린다.

    `upscale == "off"` 이면 원본을 그대로 복사한다. Real-ESRGAN 이 없을 때 조용히
    일반 리사이즈로 바꾸지 않고, `allow_lanczos_fallback=True` 인 경우에만 ffmpeg lanczos 로
    올리며 `upscale_engine: "ffmpeg_lanczos"` 로 정직하게 표시한다.
    """

    if upscale == "off":
        shutil.copyfile(source, target)
        return {"upscale": "off", "upscale_engine": "none"}
    engine = "realesrgan_x4v3"
    try:
        frames_dir = source.parent / "esrgan_frames"
        out_dir = source.parent / "esrgan_out"
        frames_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(  # noqa: S603
            [
                _ffmpeg("ffmpeg"),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                str(frames_dir / "f_%06d.png"),
            ],
            check=True,
            timeout=FFMPEG_TIMEOUT,
        )
        _run_realesrgan_frames(frames_dir, out_dir)
        _encode_frames_to_1080p(out_dir, source, target)
    except Exception as exc:  # noqa: BLE001 - AI 업스케일 실패를 조용히 속이지 않는다
        if not allow_lanczos_fallback:
            raise RuntimeError(f"Real-ESRGAN 업스케일 실패: {type(exc).__name__}: {exc}") from exc
        engine = "ffmpeg_lanczos"
        _ffmpeg_scale_1080p(source, target)
    return {
        "upscale": upscale,
        "upscale_engine": engine,
        "target_wh": sorted(UPSCALE_WH, reverse=True),
    }


def _run_realesrgan_frames(frames_dir: Path, out_dir: Path) -> None:
    """Real-ESRGAN(x4v3 compact)으로 프레임별 4배 업스케일 → PNG 저장. GPU 필요."""

    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415 - GPU 실행 시에만 import
    from PIL import Image  # noqa: PLC0415
    from realesrgan import RealESRGANer  # noqa: PLC0415
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact  # noqa: PLC0415

    if not ESRGAN_WEIGHTS.is_file():
        raise FileNotFoundError(f"Real-ESRGAN 가중치가 없습니다: {ESRGAN_WEIGHTS}")
    model = SRVGGNetCompact(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_conv=32,
        upscale=4,
        act_type="prelu",
    )
    upsampler = RealESRGANer(
        scale=4,
        model_path=str(ESRGAN_WEIGHTS),
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=torch.cuda.is_available(),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    for frame in sorted(frames_dir.glob("f_*.png")):
        image = Image.open(frame).convert("RGB")
        output, _ = upsampler.enhance(np.array(image), outscale=2)
        Image.fromarray(output).save(out_dir / frame.name, compress_level=1)
        image.close()


def _encode_frames_to_1080p(frames_dir: Path, source: Path, target: Path) -> None:
    """업스케일 프레임을 원본 fps 로 1920×1080 H.264/AAC 로 묶는다(소리는 원본 유지)."""

    _run_ffmpeg(
        [
            _ffmpeg("ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(_fps_of(source)),
            "-i",
            str(frames_dir / "f_%06d.png"),
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-vf",
            "scale=1920:1080:flags=lanczos,setsar=1",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(_fps_of(source)),
            "-fps_mode",
            "cfr",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )


def _ffmpeg_scale_1080p(source: Path, target: Path) -> None:
    _run_ffmpeg(
        [
            _ffmpeg("ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vf",
            "scale=1920:1080:flags=lanczos,setsar=1",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )


def _fps_of(source: Path) -> float:
    info = probe_video(source)
    return float(info.get("fps") or DEFAULT_FPS) or DEFAULT_FPS


def _run_ffmpeg(command: list[str]) -> None:
    completed = subprocess.run(command, capture_output=True, timeout=FFMPEG_TIMEOUT)  # noqa: S603
    if completed.returncode != 0:
        tail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-2:]
        raise RuntimeError("ffmpeg 실패: " + " | ".join(line[:200] for line in tail))


def _r2_status() -> dict[str, str] | None:
    endpoint = (os.environ.get("R2_ENDPOINT") or "").strip()
    bucket = (os.environ.get("R2_BUCKET") or "").strip()
    access = (os.environ.get("R2_ACCESS_KEY_ID") or "").strip()
    secret = (os.environ.get("R2_SECRET_ACCESS_KEY") or "").strip()
    if not (endpoint and bucket and access and secret):
        return None
    return {
        "endpoint": endpoint,
        "bucket": bucket,
        "access": access,
        "secret": secret,
        "public_base": (os.environ.get("R2_PUBLIC_BASE") or "").strip(),
    }


def upload_to_r2(path: Path, key: str) -> str:
    """결과 MP4를 R2에 올리고 presigned GET URL을 돌려준다(`return_mode=url`)."""

    cfg = _r2_status()
    if cfg is None:
        raise RuntimeError(
            "R2_ENDPOINT·R2_BUCKET·R2_ACCESS_KEY_ID·R2_SECRET_ACCESS_KEY 가 필요합니다."
        )
    if not key:
        raise RuntimeError("return_mode=url 에는 r2_key 가 필요합니다.")
    try:
        import boto3  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("boto3 가 설치되지 않았습니다.") from exc
    client = boto3.client(
        "s3",
        endpoint_url=cfg["endpoint"],
        aws_access_key_id=cfg["access"],
        aws_secret_access_key=cfg["secret"],
        region_name="auto",
    )
    client.upload_file(
        str(path), cfg["bucket"], key, ExtraArgs={"ContentType": "video/mp4"}
    )
    if cfg["public_base"]:
        return f"{cfg['public_base'].rstrip('/')}/{key}"
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": cfg["bucket"], "Key": key},
        ExpiresIn=7200,
    )


def run_job(event: Any) -> dict[str, Any]:
    """RunPod handler 본체 — 입력 검증 → 생성 → 업스케일 → 반환."""

    started = time.time()
    workdir = Path(os.environ.get("INFINITETALK_WORKDIR", "/tmp/infinitetalk")) / (
        f"job_{int(started * 1000)}"
    )
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        job = parse_input(event, workdir)
        raw = generate_video(job, workdir)
        output = workdir / "infinitetalk_1080p.mp4"
        upscale_info = upscale_video(
            raw,
            output,
            upscale=job.upscale,
            allow_lanczos_fallback=job.allow_lanczos_fallback,
        )
        meta = probe_video(output)
        size_bytes = output.stat().st_size
        result: dict[str, Any] = {
            "version": WORKER_VERSION,
            "model": MODEL_NAME,
            "steps": job.steps,
            "size": job.size,
            "seed": job.seed,
            "width": meta.get("width") or (1920 if job.upscale == "1080p" else 1280),
            "height": meta.get("height") or (1080 if job.upscale == "1080p" else 720),
            "fps": meta.get("fps") or job.fps,
            "duration": meta.get("duration") or job.duration_seconds,
            "frames": meta.get("frames") or 0,
            "bytes": size_bytes,
            "processing_time": round(time.time() - started, 2),
            **upscale_info,
        }
        if job.return_mode == "url":
            r2_key = job.r2_key or f"renders/infinitetalk/{int(started * 1000)}/out.mp4"
            result["video_url"] = upload_to_r2(output, r2_key)
            result["r2_key"] = r2_key
        else:
            if size_bytes > MAX_B64_OUTPUT_BYTES:
                raise RuntimeError(
                    f"출력이 base64 상한({MAX_B64_OUTPUT_BYTES // (1024 * 1024)}MB)을 넘었습니다. "
                    "return_mode=url 로 요청해 주세요."
                )
            result["video_b64"] = base64.b64encode(output.read_bytes()).decode()
        return result
    except WorkerInputError as exc:
        return {"error": f"{exc.code}: {exc.message}"}
    except Exception as exc:  # noqa: BLE001 - 실패는 error 문자열로 돌려준다
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def handler(event: Any) -> dict[str, Any]:
    """RunPod 서버리스 진입점."""

    if isinstance(event, dict) and event.get("input") is None:
        event = {"input": event}
    return run_job(event)


if __name__ == "__main__":
    import runpod  # noqa: PLC0415

    runpod.serverless.start({"handler": handler})
