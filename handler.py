"""InfiniteTalk 4스텝(LightX2V FP8) 480p/720p + Real-ESRGAN 1080p 업스케일 — RunPod 서버리스 워커.

v2 (2026-12-22): 이미지에 InfiniteTalk 호환 패치(patches/apply_infinitetalk_patches.py)와
flash_attn(prebuilt 휠)을 굽고, 파이프라인을 프로세스 메모리에 상주시켜(warm cache)
같은 워커의 다음 작업에서 60GB 가중치 재로드를 건너뛴다. Real-ESRGAN 업스케일 뒤
입·치아 하이라이트 과샤프닝을 완화하고, ffmpeg 4.4.2 호환 옵션(-vsync cfr)을 쓴다.

v3 (2026-12-22): ① 치아 보완 — 입 안쪽(치아) 마스크를 좁히고 마스크 가장자리를 페더링한 뒤
로컬 대비 압축 + 완만한 하이라이트 숄더 롤오프 + 미세한 아이보리 틴트로 '흰 덩어리' 느낌을
없앤다. 입술 윤곽·피부는 마스크 밖이므로 건드리지 않는다. ② `resolution`("480p" | "720p",
별칭 `generation_scale`·`size`) 옵션 — 480p 로 빠르게 생성한 뒤 Real-ESRGAN 으로
1920×1080 업스케일하는 고속 경로(480p 전용 LightX2V LoRA 가 볼륨에 있으면 자동 사용).

v4 (2026-12-22): ① 얼굴 가로 눌림 제거 — 480p 버킷(896×448, 2:1)을 1920×960 으로 키우다
세로만 1080 으로 스트레치해 11.1% 가로 눌림이 생기던 v3 를 고친다. 이제 업스케일 배율은
`max(1920/src_w, 1080/src_h)`(896×448 → 2.4108 → 2160×1080)로 '덮기(cover)'를 맞추고,
ffmpeg 인코딩에서 `force_original_aspect_ratio=increase,crop=1920:1080` 중앙 crop 만 한다
(종횡비 오차 0.0%, 생성 버킷의 2:1 중앙 crop 은 원본 16:9 구도를 그대로 되살린다).
② 코끝 네모 경계 제거 — 입 ROI 직사각형 경계에서 정확히 0 으로 떨어지는 타원형 2D 윈도우를
마스크에 곱해 ROI 상단(y 0.56, 코끝 부근)의 직사각형 자국을 없앤다. ③ 치아 페더를 넓히고
마스크 안에서만 약한 가우시안 엣지 소프트닝을 더해 0.52초 치아 경계의 각짐을 완화한다.

v5 (2026-12-22): ① `face_restore` 옵션("off" 기본 | "codeformer") — Real-ESRGAN 업스케일이 끝난
프레임의 얼굴 영역에만 CodeFormer(공식 sczhou/CodeFormer, `codeformer/` 에 vendored)를 가볍게 적용한다.
`face_restore_fidelity`(w, 기본 0.65, 별칭 `fidelity_weight`)로 원본 얼굴 충실도를, `face_restore_blend`
(기본 0.85)로 복원 결과를 원본 ESRGAN 프레임과 섞는 비율을 정한다. 얼굴 검출·정렬은 facexlib
RetinaFace(5점 랜드마크) → 512×512 → CodeFormer → 역변환 마스크 합성. `off` 이면 v4 와 100% 동일하다.
가중치 3종은 `/runpod-volume/weights/codeformer/` 에 없으면 1회 자동 다운로드한다(face_restore.py).

계약(클론스튜디오 `services/api/app/console/infinitetalk_gateway.py` 와 같은 모양)
  입력  cond_video_url | cond_video_b64 : 인물 사진 또는 모션 베이스 영상(mp4)
        audio_url | audio_b64           : 조각 음성(wav/mp3)
        duration_seconds (선택)          : 조각 길이(초) — 최대 프레임 계산에 쓴다
        prompt (선택)                    : 강의 상황 영문 프롬프트
        steps (기본 4), resolution ("480p"|"720p", 기본 720p; `generation_scale`·`size` 별칭),
        upscale ("1080p" | "off"), seed (42), fps (25), motion_frame (9),
        face_restore ("off" 기본 | "codeformer"), face_restore_fidelity (0.65, 별칭 fidelity_weight),
        face_restore_blend (0.85),
        audio_guide_scale (2.0), text_guide_scale (1.0), sample_shift (5.0),
        return_mode ("url" | "b64"), r2_key (url 반환 시)
  출력  COMPLETED일 때 output = {video_url | video_b64, width, height, fps, duration,
        frames, upscale, upscale_engine, model, steps, seed, processing_time, r2_key,
        timings, warm_cache}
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
import math
import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WORKER_VERSION = "infinitetalk-4step-480p-720p-esrgan-1080p-v5-codeformer"
MODEL_NAME = "Wan2.1 InfiniteTalk 14B (LightX2V 4-step FP8) + Real-ESRGAN"

_BAKED_REPO_DIR = Path("/opt/InfiniteTalk")
_BAKED_REPO_MARKER = _BAKED_REPO_DIR / ".clone_worker_v2"


def _resolve_repo_dir() -> Path:
    """v2 패치가 구워진 이미지 저장소를 우선 쓴다.

    엔드포인트 env `INFINITETALK_REPO_DIR` 는 v1 때 볼륨 복사본(/runpod-volume/InfiniteTalk_repo)을
    가리킬 수 있다. env 에는 R2 시크릿이 함께 있어 통째로 바꿀 수 없으므로, 이미지에 v2 패치
    저장소가 있으면 그쪽을 쓴다(없으면 env 경로 → /opt/InfiniteTalk).
    """

    if _BAKED_REPO_MARKER.is_file():
        return _BAKED_REPO_DIR
    return Path(os.environ.get("INFINITETALK_REPO_DIR", str(_BAKED_REPO_DIR)))


REPO_DIR = _resolve_repo_dir()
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
# 480p 생성 시 우선 쓰는 LightX2V 480p LoRA(같은 480P 베이스 가중치에 맞춘 것).
# 볼륨에 없으면 720p LoRA 로 그대로 진행한다(결과에 lora_used 로 어느 파일을 썼는지 남긴다).
LORA_DIR_480P = Path(
    os.environ.get(
        "INFINITETALK_LORA_480P",
        "/runpod-volume/weights/lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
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
    "relaxed natural mouth movement with softly parted lips and subtle natural teeth, "
    "no exaggerated smile and no prominent or protruding teeth, gentle head and shoulder movement, "
    "steady eye contact, professional lecture setting, high detail skin texture, consistent identity"
)
DEFAULT_STEPS = 4
MIN_STEPS = 4
MAX_STEPS = 8
DEFAULT_SIZE = "720p"
SIZE_WH = {"480p": (832, 480), "720p": (1280, 720)}
RESOLUTION_OPTIONS = ("480p", "720p")
SIZE_ALIASES = {
    "480": "480p",
    "480p": "480p",
    "infinitetalk-480": "480p",
    "720": "720p",
    "720p": "720p",
    "infinitetalk-720": "720p",
}
DEFAULT_UPSCALE = "1080p"
UPSCALE_OPTIONS = ("1080p", "off")
UPSCALE_WH = {1920, 1080}
# v4: 비등방 스트레치 금지 — 1920×1080 을 "덮게(cover)" 키운 뒤 중앙 crop 만 한다(종횡비 오차 0%).
ENCODE_FILTER_1080P = (
    "scale=1920:1080:flags=lanczos:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1"
)
DEFAULT_FPS = 25
DEFAULT_MOTION_FRAME = 9
MAX_AUDIO_SECONDS = 30.0
MAX_DURATION_SECONDS = 25.0
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_B64_OUTPUT_BYTES = int(os.environ.get("INFINITETALK_B64_CAP_MB", "24")) * 1024 * 1024
GEN_TIMEOUT = float(os.environ.get("INFINITETALK_GEN_TIMEOUT", "1800"))
FFMPEG_TIMEOUT = float(os.environ.get("INFINITETALK_FFMPEG_TIMEOUT", "600"))
COMFY_STEPS = 4

# v2 업스케일·치아 완화 설정 (2026-12-22)
# v1 은 outscale=2.0(2560×1408) 으로 줄인 뒤 ffmpeg 로 1920×1080 으로 한 번 더 줄였다.
# v2 는 1.5배(1920×1056)로 바로 뽑아 재표본을 한 단계 줄인다.
# v3: 기본은 원본 폭 기준 동적 outscale(1920/src_width, 720p≈1.5 · 480p≈2.31).
# v4: cover 기준 — max(1920/src_w, 1080/src_h) 로 둘 다 덮게 키워(896×448 → 2.4108 → 2160×1080)
#     ffmpeg 에서 중앙 crop 만 한다(비등방 스트레치 0). env 값이 있으면 그대로 고정.
_ESRGAN_OUTSCALE_ENV = (os.environ.get("INFINITETALK_ESRGAN_OUTSCALE") or "").strip()
ESRGAN_OUTSCALE = float(_ESRGAN_OUTSCALE_ENV) if _ESRGAN_OUTSCALE_ENV else None
ESRGAN_OUTSCALE_MIN = 1.0
ESRGAN_OUTSCALE_MAX = 2.6
# 전역 ESRGAN/원본 리사이즈 가중 블렌드 — 링잉·과샤프닝을 살짝 누른다(0.86 ESRGAN + 0.14 원본).
ESRGAN_GLOBAL_BLEND = float(os.environ.get("INFINITETALK_ESRGAN_GLOBAL_BLEND", "0.14"))
# ── v3 치아 보완 (입 안쪽 로컬 대비 압축 + 하이라이트 숄더 롤오프 + 아이보리 틴트) ──
# 입·치아 영역 최대 블렌드(원본 리사이즈 쪽으로). v2 0.65 → v3 0.82.
TEETH_BLEND_MAX = float(os.environ.get("INFINITETALK_TEETH_BLEND_MAX", "0.82"))
# 마스크 기준(0~1): 밝기 smoothstep(0.60→0.78) · 채도 상한 smoothstep(0.24→0.36)에서 배제.
# (이 영상의 치아는 따뜻한 흰색이라 채도가 0.22~0.30 사이 — 피부 0.33 보다 낮은 점을 쓴다.)
TEETH_BRIGHT_LOW = float(os.environ.get("INFINITETALK_TEETH_BRIGHT_LOW", "0.60"))
TEETH_BRIGHT_HIGH = float(os.environ.get("INFINITETALK_TEETH_BRIGHT_HIGH", "0.78"))
TEETH_SAT_LOW = float(os.environ.get("INFINITETALK_TEETH_SAT_LOW", "0.24"))
TEETH_SAT_HIGH = float(os.environ.get("INFINITETALK_TEETH_SAT_HIGH", "0.36"))
# 하이라이트 소프트 숄더: 이 밝기(0~1) 위의 초과분만 완만하게 눌러 상한을 아이보리 톤으로 낮춘다.
TEETH_KNEE = float(os.environ.get("INFINITETALK_TEETH_KNEE", "0.70"))
TEETH_HIGHLIGHT_ROLL = float(os.environ.get("INFINITETALK_TEETH_HIGHLIGHT_ROLL", "0.85"))
# 마스크 안에서만 쓰는 로컬 대비 압축 강도(0~1)·가우시안 반경(px at 1080p)·마스크 페더 반경
TEETH_LOCAL_CONTRAST = float(os.environ.get("INFINITETALK_TEETH_LOCAL_CONTRAST", "0.40"))
TEETH_LOCAL_SIGMA = float(os.environ.get("INFINITETALK_TEETH_LOCAL_SIGMA", "4.0"))
TEETH_MASK_FEATHER = float(os.environ.get("INFINITETALK_TEETH_MASK_FEATHER", "2.6"))  # v3 1.8→2.6
# 치아의 푸른 흰색을 줄이는 미세한 따뜻한 틴트(B 채널 감쇠 비율)
TEETH_WARM_TINT = float(os.environ.get("INFINITETALK_TEETH_WARM_TINT", "0.035"))
# 윗입술 그림자(위쪽)·입꼬리 음영(양옆)을 마스크 안에서만 살짝 준다 — 평평한 덩어리 대신 입체감.
TEETH_TOP_SHADE = float(os.environ.get("INFINITETALK_TEETH_TOP_SHADE", "0.08"))
TEETH_SIDE_SHADE = float(os.environ.get("INFINITETALK_TEETH_SIDE_SHADE", "0.06"))
# 입 안쪽 ROI(얼굴 상자 대비 비율) — v2(0.18~0.82 × 0.58~0.99)는 목·옷깃 흰 영역까지 걸렸다.
TEETH_ROI_X0 = 0.24
TEETH_ROI_X1 = 0.76
TEETH_ROI_Y0 = 0.56
TEETH_ROI_Y1 = 0.86
# ── v4: ROI 직사각형 경계 제거용 타원형 2D 윈도우 ──
# 입(치아)은 얼굴 상자 기준 x 0.42~0.58 · y 0.78~0.83, 코끝 하이라이트는 y 0.56~0.64 에 있다.
# 타원 지지영역(y 0.70~0.86)이 코끝을 완전히 비켜 가고, ROI 경계(위 y0=0.56·좌우·아래)에서는
# 정확히 0 으로 떨어진다 → 직사각형 경계 스텝이 1픽셀도 남지 않는다.
TEETH_WINDOW_ENABLE = os.environ.get("INFINITETALK_TEETH_WINDOW", "1") != "0"
TEETH_WINDOW_CX = float(os.environ.get("INFINITETALK_TEETH_WINDOW_CX", "0.50"))  # 얼굴 상자 기준
TEETH_WINDOW_CY = float(os.environ.get("INFINITETALK_TEETH_WINDOW_CY", "0.78"))
TEETH_WINDOW_RX = float(os.environ.get("INFINITETALK_TEETH_WINDOW_RX", "0.20"))  # 얼굴 폭 대비
TEETH_WINDOW_RY = float(os.environ.get("INFINITETALK_TEETH_WINDOW_RY", "0.08"))  # 얼굴높이 대비
TEETH_WINDOW_INNER = float(os.environ.get("INFINITETALK_TEETH_WINDOW_INNER", "0.60"))  # r≤inner→1
# ROI 테두리에서 0 으로 페더되는 폭(ROI 짧은 변 대비 비율) — 경계 링 픽셀은 정확히 0.
TEETH_WINDOW_EDGE_FRAC = float(os.environ.get("INFINITETALK_TEETH_WINDOW_EDGE_FRAC", "0.08"))
# v4: 치아 마스크 안에서만 쓰는 약한 엣지 소프트닝(각진 경계 완화) — 입술·피부는 마스크 밖이라 불변.
TEETH_EDGE_SOFTEN = float(os.environ.get("INFINITETALK_TEETH_EDGE_SOFTEN", "0.30"))
TEETH_EDGE_SIGMA = float(os.environ.get("INFINITETALK_TEETH_EDGE_SIGMA", "1.1"))
# ── v5: CodeFormer 얼굴 전용 복원(옵션) ──
# face_restore="off"(기본) 이면 v4 와 100% 동일(모듈 import·가중치 접근 없음).
FACE_RESTORE_OPTIONS = ("off", "codeformer")
FACE_RESTORE_ALIASES = {
    "": "off",
    "off": "off",
    "none": "off",
    "false": "off",
    "0": "off",
    "codeformer": "codeformer",
    "cf": "codeformer",
}
DEFAULT_FACE_RESTORE = "off"
DEFAULT_FACE_RESTORE_FIDELITY = 0.65  # CodeFormer w — 1 에 가까울수록 본인 얼굴에 충실
DEFAULT_FACE_RESTORE_BLEND = 0.85  # 복원 결과를 원본 ESRGAN 프레임과 섞는 비율(얼굴 마스크 안에서만)
CODEFORMER_DIR = Path(
    os.environ.get("INFINITETALK_CODEFORMER_DIR", "/runpod-volume/weights/codeformer")
)
FACE_RESTORE_AUTO_DOWNLOAD = os.environ.get("INFINITETALK_CODEFORMER_AUTO_DOWNLOAD", "1") != "0"


class FaceRestoreError(RuntimeError):
    """CodeFormer 얼굴 복원 실패 — ESRGAN 재시도·lanczos 폴백으로 숨기지 않는다."""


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
    face_restore: str = DEFAULT_FACE_RESTORE
    face_restore_fidelity: float = DEFAULT_FACE_RESTORE_FIDELITY
    face_restore_blend: float = DEFAULT_FACE_RESTORE_BLEND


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

    raw_size = data.get("resolution")
    if raw_size is None or str(raw_size).strip() == "":
        raw_size = data.get("generation_scale")
    if raw_size is None or str(raw_size).strip() == "":
        raw_size = data.get("size")
    if raw_size is None or str(raw_size).strip() == "":
        raw_size = DEFAULT_SIZE
    size = SIZE_ALIASES.get(str(raw_size).strip().lower(), "")
    if size not in SIZE_WH:
        raise WorkerInputError("size_invalid", "resolution 은 480p 또는 720p 입니다.")
    upscale = str(data.get("upscale") or DEFAULT_UPSCALE).strip().lower()
    if upscale not in UPSCALE_OPTIONS:
        raise WorkerInputError("upscale_invalid", "upscale 은 1080p 또는 off 입니다.")
    raw_face_restore = str(data.get("face_restore") or "").strip().lower()
    face_restore = FACE_RESTORE_ALIASES.get(raw_face_restore, "")
    if face_restore not in FACE_RESTORE_OPTIONS:
        raise WorkerInputError("face_restore_invalid", "face_restore 은 off 또는 codeformer 입니다.")
    if face_restore != "off" and upscale == "off":
        raise WorkerInputError(
            "face_restore_upscale_off", "face_restore=codeformer 는 upscale=1080p 와 함께만 쓸 수 있습니다."
        )
    fidelity_raw = data.get("face_restore_fidelity")
    if fidelity_raw is None:
        fidelity_raw = data.get("fidelity_weight")
    face_restore_fidelity = _clamp_float(
        fidelity_raw, DEFAULT_FACE_RESTORE_FIDELITY, low=0.0, high=1.0
    )
    face_restore_blend = _clamp_float(
        data.get("face_restore_blend"), DEFAULT_FACE_RESTORE_BLEND, low=0.0, high=1.0
    )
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
        face_restore=face_restore,
        face_restore_fidelity=face_restore_fidelity,
        face_restore_blend=face_restore_blend,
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


def generate_args(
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
) -> list[str]:
    """`generate_infinitetalk.py` 에 넘길 인자 목록(스크립트 이름 제외)."""

    command = [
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
        "--audio_save_dir",
        str(save_file.parent / "audio_save"),
        "--save_file",
        str(save_file),
    ]
    if job.text_guide_scale <= 1.0 and job.steps <= 4:
        # LightX2V 4스텝 증류 LoRA — 공식 README: text guidance 1, audio guidance 2 권장.
        # 480p 는 480p 전용 LoRA 가 볼륨에 있으면 그걸 우선 쓴다(없으면 720p LoRA 그대로).
        lora_to_use = lora_dir
        if job.size == "480p" and lora_dir == LORA_DIR and LORA_DIR_480P.is_file():
            lora_to_use = LORA_DIR_480P
        command += ["--lora_dir", str(lora_to_use), "--lora_scale", "1.0"]
    if quant in {"fp8", "int8"} and quant_dir.exists():
        command += ["--quant", quant, "--quant_dir", str(quant_dir)]
    return command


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
    """InfiniteTalk `generate_infinitetalk.py` 서브프로세스 명령(4스텝 LightX2V LoRA·720P)."""

    return [
        python_bin,
        "generate_infinitetalk.py",
        *generate_args(
            job,
            input_json=input_json,
            save_file=save_file,
            ckpt_dir=ckpt_dir,
            quant_dir=quant_dir,
            wav2vec_dir=wav2vec_dir,
            infinitetalk_dir=infinitetalk_dir,
            lora_dir=lora_dir,
            quant=quant,
        ),
    ]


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


def _generate_in_process(job: JobInput, input_json: Path, save_file: Path) -> dict[str, Any]:
    """같은 워커 프로세스 안에서 generate_infinitetalk.generate() 를 실행한다(warm cache).

    파이프라인·가중치는 generate_infinitetalk.py 의 모듈 캐시(_ENGINE_CACHE)에 남아
    같은 워커의 다음 작업은 60GB 가중치를 다시 읽지 않는다.
    """

    from it_runtime import run_generate_in_process  # noqa: PLC0415 - GPU 워커에서만 import

    flags = generate_args(job, input_json=input_json, save_file=save_file)
    stats = run_generate_in_process(flags, repo_dir=REPO_DIR)
    stats["mode"] = "inprocess"
    return stats


def _generate_subprocess(job: JobInput, input_json: Path, save_file: Path) -> dict[str, Any]:
    """디버그용 서브프로세스 경로(INFINITETALK_RUN_MODE=subprocess)."""

    command = build_command(job, input_json=input_json, save_file=save_file)
    completed = subprocess.run(  # noqa: S603
        command,
        cwd=str(REPO_DIR),
        capture_output=True,
        timeout=GEN_TIMEOUT,
    )
    if completed.returncode != 0:
        tail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
        raise RuntimeError("InfiniteTalk 생성 실패: " + " | ".join(line[:200] for line in tail))
    return {"mode": "subprocess"}


def generate_video(job: JobInput, workdir: Path) -> tuple[Path, dict[str, Any]]:
    """InfiniteTalk 로 720p 조각을 생성한다(4스텝 · LightX2V LoRA).

    v2 기본값은 in-process 실행(warm cache)이다. `INFINITETALK_RUN_MODE=subprocess` 로 켜면
    v1 처럼 서브프로세스로 돈다.
    """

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
    started = time.time()
    run_mode = (os.environ.get("INFINITETALK_RUN_MODE") or "inprocess").strip().lower()
    if run_mode == "subprocess":
        stats = _generate_subprocess(job, input_json, save_file)
    else:
        stats = _generate_in_process(job, input_json, save_file)
    stats["generate_video_s"] = round(time.time() - started, 2)
    raw = _read_output_video(save_file, workdir)
    print(
        f"[infinitetalk] generated {raw.name} in {time.time() - started:.1f}s stats={stats}",
        flush=True,
    )
    return raw, stats


def _cover_outscale(src_w: int, src_h: int) -> float:
    """1920×1080 을 덮는 업스케일 배율(v4).

    896×448 → max(1920/896, 1080/448)=2.4107… → 넷째 자리 올림 2.4108 → 2160×1080(cover).
    1280×720 → 1.5 → 1920×1080(딱 맞음, crop 0).
    """
    if src_w <= 0 or src_h <= 0:
        return 1.5
    cover = max(1920.0 / float(src_w), 1080.0 / float(src_h))
    return math.ceil(cover * 10000.0) / 10000.0


def upscale_video(
    source: Path,
    target: Path,
    *,
    upscale: str,
    allow_lanczos_fallback: bool,
    face_restore: str = DEFAULT_FACE_RESTORE,
    face_restore_fidelity: float = DEFAULT_FACE_RESTORE_FIDELITY,
    face_restore_blend: float = DEFAULT_FACE_RESTORE_BLEND,
) -> dict[str, Any]:
    """720p 결과를 Real-ESRGAN 으로 1920×1080 으로 올린다.

    `upscale == "off"` 이면 원본을 그대로 복사한다. Real-ESRGAN 이 없을 때 조용히
    일반 리사이즈로 바꾸지 않고, `allow_lanczos_fallback=True` 인 경우에만 ffmpeg lanczos 로
    올리며 `upscale_engine: "ffmpeg_lanczos"` 로 정직하게 표시한다.
    v2 부터 업스케일 후 입·치아 하이라이트 과샤프닝을 함께 완화한다.
    """

    if upscale == "off":
        shutil.copyfile(source, target)
        return {"upscale": "off", "upscale_engine": "none", "face_restore": "off"}
    engine = "realesrgan_x4v3"
    frame_stats: dict[str, Any] | None = None
    # v4: 1920 폭이 아니라 1920×1080 을 "덮는" 배율 — max(1920/src_w, 1080/src_h).
    #     896×448 → 2.4108 → 2160×1080 (가로 눌림 0%), 1280×720 → 1.5 → 1920×1080.
    #     RealESRGANer 가 int(w*outscale) 로 잘라 1px 모자라지 않도록 넷째 자리 올림한다.
    src_info = probe_video(source)
    src_w = int(src_info.get("width") or 0)
    src_h = int(src_info.get("height") or 0)
    outscale = ESRGAN_OUTSCALE
    if outscale is None:
        outscale = _cover_outscale(src_w, src_h)
    outscale = max(ESRGAN_OUTSCALE_MIN, min(ESRGAN_OUTSCALE_MAX, outscale))
    esrgan_wh = [int(src_w * outscale), int(src_h * outscale)] if src_w > 0 and src_h > 0 else None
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
        frame_stats = _run_realesrgan_frames(
            frames_dir,
            out_dir,
            outscale=outscale,
            face_restore=face_restore,
            face_restore_fidelity=face_restore_fidelity,
            face_restore_blend=face_restore_blend,
        )
        _encode_frames_to_1080p(out_dir, source, target)
    except FaceRestoreError:
        raise
    except Exception as exc:  # noqa: BLE001 - AI 업스케일 실패를 조용히 속이지 않는다
        if not allow_lanczos_fallback:
            raise RuntimeError(f"Real-ESRGAN 업스케일 실패: {type(exc).__name__}: {exc}") from exc
        engine = "ffmpeg_lanczos"
        _ffmpeg_scale_1080p(source, target)
    return {
        "upscale": upscale,
        "upscale_engine": engine,
        "face_restore": face_restore if engine != "ffmpeg_lanczos" else "off",
        "source_wh": [src_w, src_h],
        "target_wh": sorted(UPSCALE_WH, reverse=True),
        "esrgan_outscale": outscale,
        "esrgan_wh": esrgan_wh,
        "encode_filter": ENCODE_FILTER_1080P,
        "aspect_mode": "cover_crop_center",
        "teeth_soften": True,
        "teeth_soften_version": "v4",
        "teeth_window": {
            "ellipse": [TEETH_WINDOW_CX, TEETH_WINDOW_CY, TEETH_WINDOW_RX, TEETH_WINDOW_RY],
            "inner": TEETH_WINDOW_INNER,
            "edge_frac": TEETH_WINDOW_EDGE_FRAC,
            "mask_feather": TEETH_MASK_FEATHER,
            "edge_soften": TEETH_EDGE_SOFTEN,
            "edge_sigma": TEETH_EDGE_SIGMA,
        },
        **(frame_stats or {}),
    }


def _smoothstep(xp: Any, edge0: float, edge1: float, x: Any) -> Any:
    t = xp.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _detect_face_box(image: Any) -> tuple[int, int, int, int] | None:
    """OpenCV Haar 로 가장 큰 정면 얼굴 상자(px)를 찾는다. 못 찾으면 None."""

    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        arr = np.asarray(image.convert("RGB"))
        scale = 640.0 / max(1, arr.shape[1])
        small = cv2.resize(arr, (int(arr.shape[1] * scale), int(arr.shape[0] * scale)))
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        fx, fy, fw, fh = max(faces, key=lambda box: box[2] * box[3])
        return (int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale))
    except Exception:  # noqa: BLE001 - 얼굴 검출 실패 시 치아 보정만 건너뛴다
        return None


def _soften_teeth_highlights(
    out: Any, base: Any, face_box: tuple[int, int, int, int] | None
) -> Any:
    """ESRGAN 결과의 입 안쪽(치아) 영역만 보정한다(v4).

    v2 는 밝고 채도 낮은 픽셀을 하이라이트 니(0.80) 위에서 눌렀으나 0.36초 같은 순간에
    치아가 흰 덩어리로 남았다. v3 는 입 안쪽 ROI 를 좁히고 마스크 가장자리를 페더링한 뒤
      1) 원본 리사이즈(base) 쪽으로 더 섞고(최대 0.82)
      2) 마스크 안에서만 로컬 대비를 압축해(가우시안 4px 기준) 덩어리진 명암을 평탄화하고
      3) 하이라이트 소프트 숄더(니 0.70 · 롤 0.85)로 아이보리 톤 상한을 낮추고
      4) 푸른 흰색을 줄이는 미세한 따뜻한 틴트를 준다.
    v4 는 ① ROI 직사각형 경계에서 정확히 0 이 되는 타원형 2D 윈도우(코끝 하이라이트 구간은
    가중치 0)를 마스크에 곱해 '코끝 네모 경계' 자국을 없앤다. ② 마스크 페더를 1.8→2.6px 로
    넓히고 마스크 안에서만 약한 가우시안 엣지 소프트닝(σ 1.1px · 30%)을 더해 0.52초 치아
    경계의 각짐을 완화한다.
    마스크(밝고 중성인 입 안쪽) 밖 — 입술 윤곽·피부·배경 — 은 손대지 않는다.
    """

    if face_box is None or TEETH_BLEND_MAX <= 0.0:
        return out
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    h, w = out.shape[:2]
    fx, fy, fw, fh = face_box
    x0 = max(0, int(fx + TEETH_ROI_X0 * fw))
    x1 = min(w, int(fx + TEETH_ROI_X1 * fw))
    y0 = max(0, int(fy + TEETH_ROI_Y0 * fh))
    y1 = min(h, int(fy + TEETH_ROI_Y1 * fh))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return out
    roi = out[y0:y1, x0:x1].astype(np.float32) / 255.0
    base_roi = base[y0:y1, x0:x1].astype(np.float32) / 255.0
    hi = roi.max(axis=2)
    lo = roi.min(axis=2)
    lum = roi.mean(axis=2)
    sat = hi - lo
    # 밝고(>=0.60) 채도가 낮은(<=0.36, 피부·입술보다 덜 붉은) 픽셀 = 치아·입안 하이라이트.
    bright = _smoothstep(np, TEETH_BRIGHT_LOW, TEETH_BRIGHT_HIGH, lum)
    neutral = 1.0 - _smoothstep(np, TEETH_SAT_LOW, TEETH_SAT_HIGH, sat)
    mask = (bright * neutral).astype(np.float32)
    if float(mask.max()) <= 0.0:
        return out
    # 마스크 가장자리만 부드럽게 페더링 — 치아 경계가 잘린 블록처럼 보이지 않는다.
    if TEETH_MASK_FEATHER > 0.0:
        mask = cv2.GaussianBlur(mask, (0, 0), TEETH_MASK_FEATHER)
    mask = np.clip(mask, 0.0, 1.0)
    # v4: ROI 직사각형 경계 제거 — 타원형 2D 윈도우(경계에서 정확히 0, 코끝 구간은 0).
    if TEETH_WINDOW_ENABLE:
        rh, rw = mask.shape
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        xs = np.arange(x0, x1, dtype=np.float32)[None, :]
        ux = (xs - (fx + TEETH_WINDOW_CX * fw)) / max(1.0, TEETH_WINDOW_RX * fw)
        uy = (ys - (fy + TEETH_WINDOW_CY * fh)) / max(1.0, TEETH_WINDOW_RY * fh)
        rad = np.sqrt(ux * ux + uy * uy)
        win = 1.0 - _smoothstep(np, TEETH_WINDOW_INNER, 1.0, rad)
        di = np.minimum(np.arange(rh), rh - 1 - np.arange(rh)).astype(np.float32)[:, None]
        dj = np.minimum(np.arange(rw), rw - 1 - np.arange(rw)).astype(np.float32)[None, :]
        edge_px = max(1.0, TEETH_WINDOW_EDGE_FRAC * float(min(rh, rw)))
        win = win * _smoothstep(np, 0.0, edge_px, np.minimum(di, dj))
        mask = (mask * win).astype(np.float32)
    m3 = mask[..., None]
    # 1) ESRGAN 결과를 원본 리사이즈(base) 쪽으로 섞어 과샤프닝 완화
    blended = roi * (1.0 - m3 * TEETH_BLEND_MAX) + base_roi * (m3 * TEETH_BLEND_MAX)
    # 2) 입 안쪽 로컬 대비 압축 — 덩어리진 밝고 어두운 무늬를 평탄화(마스크 안에서만)
    if TEETH_LOCAL_CONTRAST > 0.0:
        local_mean = cv2.GaussianBlur(blended, (0, 0), TEETH_LOCAL_SIGMA)
        blended = blended - (blended - local_mean) * (m3 * TEETH_LOCAL_CONTRAST)
    # 3) 하이라이트 소프트 숄더 — 니 위 초과분만 완만하게 눌러 상한을 낮춘다.
    over = np.clip(blended - TEETH_KNEE, 0.0, None)
    blended = np.clip(blended - over * (m3 * TEETH_HIGHLIGHT_ROLL), 0.0, 1.0)
    # 4) 미세한 따뜻한 아이보리 틴트 — 푸른 흰색을 줄인다.
    if TEETH_WARM_TINT > 0.0:
        b_tint = 1.0 - mask * TEETH_WARM_TINT
        g_tint = 1.0 - mask * (TEETH_WARM_TINT * 0.3)
        blended[..., 2] *= b_tint
        blended[..., 1] *= g_tint
    # 5) 윗입술 그림자·입꼬리 음영 — 마스크 안에서만 위쪽과 양옆을 살짝 어둡게 해 입체감 부여.
    if TEETH_TOP_SHADE > 0.0 or TEETH_SIDE_SHADE > 0.0:
        rh, rw = mask.shape
        yn = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None]
        xn = np.linspace(-1.0, 1.0, rw, dtype=np.float32)[None, :]
        top_w = 1.0 - _smoothstep(np, 0.10, 0.55, yn)
        side_w = _smoothstep(np, 0.55, 1.0, np.abs(xn))
        shade = 1.0 - mask * (TEETH_TOP_SHADE * top_w + TEETH_SIDE_SHADE * side_w)
        blended *= shade[..., None]
    # 6) v4: 치아 마스크 안에서만 약한 가우시안 엣지 소프트닝 — 각진 치아 경계 완화
    if TEETH_EDGE_SOFTEN > 0.0 and TEETH_EDGE_SIGMA > 0.0:
        soft = cv2.GaussianBlur(blended, (0, 0), TEETH_EDGE_SIGMA)
        blended = blended * (1.0 - m3 * TEETH_EDGE_SOFTEN) + soft * (m3 * TEETH_EDGE_SOFTEN)
    result = out.copy()
    result[y0:y1, x0:x1] = np.round(np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8)
    return result


def _run_realesrgan_frames(
    frames_dir: Path,
    out_dir: Path,
    *,
    outscale: float | None = None,
    face_restore: str = DEFAULT_FACE_RESTORE,
    face_restore_fidelity: float = DEFAULT_FACE_RESTORE_FIDELITY,
    face_restore_blend: float = DEFAULT_FACE_RESTORE_BLEND,
) -> dict[str, Any]:
    """Real-ESRGAN(x4v3 compact)으로 프레임별 업스케일 → PNG 저장. GPU 필요.

    v2: outscale 1.5(1280×704 → 1920×1056)로 재표본을 한 단계 줄이고,
    전역 14% + 입·치아 하이라이트 최대 65%를 원본 리사이즈와 블렌드해 과샤프닝을 완화한다.
    v3: outscale 을 원본 폭에 맞춰 동적(720p≈1.5 · 480p≈2.31)으로 쓰고 치아 보정을 강화한다.
    v4: cover outscale(max(1920/w, 1080/h), 896×448 → 2160×1080)로 키운 뒤 ffmpeg 에서 중앙 crop.
    v5: face_restore="codeformer" 이면 프레임마다 얼굴만 CodeFormer 로 가볍게 복원한다(기본 off = v4).
    """
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415 - GPU 실행 시에만 import
    from PIL import Image  # noqa: PLC0415
    from realesrgan import RealESRGANer  # noqa: PLC0415
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact  # noqa: PLC0415

    if not ESRGAN_WEIGHTS.is_file():
        raise FileNotFoundError(f"Real-ESRGAN 가중치가 없습니다: {ESRGAN_WEIGHTS}")
    restorer = None
    if face_restore == "codeformer":
        try:
            import face_restore as face_restore_mod  # noqa: PLC0415

            restorer = face_restore_mod.load_face_restorer(
                CODEFORMER_DIR,
                fidelity=face_restore_fidelity,
                allow_download=FACE_RESTORE_AUTO_DOWNLOAD,
            )
        except Exception as exc:  # noqa: BLE001 - 얼굴 복원 실패는 ESRGAN 폴백으로 숨기지 않는다
            raise FaceRestoreError(
                f"CodeFormer 초기화 실패: {type(exc).__name__}: {exc}"
            ) from exc
    restored_frames = 0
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
    frames = 0
    faces = 0
    use_outscale = float(outscale) if outscale is not None else float(ESRGAN_OUTSCALE or 1.5)
    for frame in sorted(frames_dir.glob("f_*.png")):
        image = Image.open(frame).convert("RGB")
        esr, _ = upsampler.enhance(np.array(image), outscale=use_outscale)
        oh, ow = esr.shape[:2]
        base = image.resize((ow, oh), Image.LANCZOS)
        base_arr = np.asarray(base, dtype=np.uint8)
        if ESRGAN_GLOBAL_BLEND > 0.0:
            mixed = esr.astype(np.float32) * (1.0 - ESRGAN_GLOBAL_BLEND) + base_arr.astype(
                np.float32
            ) * ESRGAN_GLOBAL_BLEND
            esr = np.clip(np.round(mixed), 0, 255).astype(np.uint8)
        face_box = _detect_face_box(base)
        if face_box is not None:
            faces += 1
            esr = _soften_teeth_highlights(esr, base_arr, face_box)
        if restorer is not None:
            try:
                esr, applied = restorer.restore_frame(esr, blend=face_restore_blend)
            except Exception as exc:  # noqa: BLE001 - 얼굴 복원 실패는 그대로 드러낸다
                raise FaceRestoreError(
                    f"CodeFormer 얼굴 복원 실패({frame.name}): {type(exc).__name__}: {exc}"
                ) from exc
            if applied:
                restored_frames += 1
        Image.fromarray(esr).save(out_dir / frame.name, compress_level=1)
        image.close()
        base.close()
        frames += 1
    stats: dict[str, Any] = {"esrgan_frames": frames, "face_boxes": faces}
    if restorer is not None:
        stats.update(
            {
                "codeformer_frames": int(getattr(restorer, "frames_restored", restored_frames)),
                "codeformer_skipped": int(getattr(restorer, "frames_skipped", 0)),
                "codeformer_fidelity": face_restore_fidelity,
                "codeformer_blend": face_restore_blend,
            }
        )
        restorer.close()
    print(
        f"[esrgan] frames={frames} faces={faces} outscale={use_outscale} teeth=v4"
        + (
            f" face_restore=codeformer restored={restored_frames} w={face_restore_fidelity:g}"
            f" blend={face_restore_blend:g}"
            if restorer is not None
            else ""
        ),
        flush=True,
    )
    return stats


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
            ENCODE_FILTER_1080P,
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
            "-vsync",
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
            ENCODE_FILTER_1080P,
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
        gen_started = time.time()
        raw, gen_stats = generate_video(job, workdir)
        gen_total_s = time.time() - gen_started
        output = workdir / "infinitetalk_1080p.mp4"
        upscale_started = time.time()
        upscale_info = upscale_video(
            raw,
            output,
            upscale=job.upscale,
            allow_lanczos_fallback=job.allow_lanczos_fallback,
            face_restore=job.face_restore,
            face_restore_fidelity=job.face_restore_fidelity,
            face_restore_blend=job.face_restore_blend,
        )
        upscale_s = time.time() - upscale_started
        meta = probe_video(output)
        size_bytes = output.stat().st_size
        result: dict[str, Any] = {
            "version": WORKER_VERSION,
            "model": MODEL_NAME,
            "steps": job.steps,
            "size": job.size,
            "resolution": job.size,
            "seed": job.seed,
            "width": meta.get("width") or (1920 if job.upscale == "1080p" else 1280),
            "height": meta.get("height") or (1080 if job.upscale == "1080p" else 720),
            "fps": meta.get("fps") or job.fps,
            "duration": meta.get("duration") or job.duration_seconds,
            "frames": meta.get("frames") or 0,
            "bytes": size_bytes,
            "processing_time": round(time.time() - started, 2),
            "timings": {
                "generate_total_s": round(gen_total_s, 2),
                "engine_cache_hit": bool(gen_stats.get("cache_hit")),
                "engine_load_s": gen_stats.get("engine_load_s"),
                "diffusion_s": gen_stats.get("generate_s"),
                "save_720p_s": gen_stats.get("save_s"),
                "import_s": gen_stats.get("import_s"),
                "upscale_1080p_s": round(upscale_s, 2),
                "run_mode": gen_stats.get("mode"),
                "total_s": round(time.time() - started, 2),
            },
            "warm_cache": {
                "enabled": True,
                "inprocess": gen_stats.get("mode") == "inprocess",
                "engine_cache_hit": bool(gen_stats.get("cache_hit")),
            },
            **upscale_info,
        }
        if job.size == "480p" and LORA_DIR_480P.is_file():
            result["lora_used"] = LORA_DIR_480P.name
        elif job.steps <= 4:
            result["lora_used"] = LORA_DIR.name if LORA_DIR else None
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
