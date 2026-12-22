"""v5: CodeFormer 얼굴 전용 복원 — Real-ESRGAN 업스케일 프레임의 얼굴 영역에만 가볍게 적용.

설계
  * `face_restore="off"` (기본) 이면 handler 가 이 모듈을 호출하지 않으므로 v4 와 100% 동일하다.
  * `face_restore="codeformer"` 이면 공식 CodeFormer(sczhou/CodeFormer, `codeformer/` 에 vendored 한
    신경망 정의)를 facexlib `FaceRestoreHelper`(RetinaFace 검출 → 5점 랜드마크 정렬 → 512×512)로
    프레임마다 얼굴에만 적용하고, 역변환 마스크로 원래 위치에 되붙인다.
  * `fidelity=0.65` 는 CodeFormer 의 `w`(코드북 사전 대비 입력 충실도)다. 1 에 가까울수록 원본 얼굴에
    충실하고, 0 에 가까울수록 사전이 만든 '평균 얼굴' 쪽으로 간다 — 본인 얼굴 변형 방지를 위해 0.65~0.7 권장.
  * `blend=0.85` 는 복원 결과를 원본 ESRGAN 프레임과 섞는 비율이다. 얼굴 마스크 안에서만 차이가 나므로
    배경·옷·목은 그대로이고, 얼굴 안에서도 원본 프레임의 15% 를 남겨 과복원을 막는다.

가중치(공식 GitHub 릴리스 3종, 네트워크 볼륨 `/runpod-volume/weights/codeformer/`)
  - codeformer.pth                  376,637,898 B  (CodeFormer 복원 신경망)
  - detection_Resnet50_Final.pth    109,497,761 B  (facexlib RetinaFace 검출)
  - parsing_parsenet.pth             85,331,193 B  (FaceRestoreHelper 생성 시 로드하는 파싱 모델)
  없으면 1회 자동 다운로드(.part → 검증 → 원자적 교체). 크기·sha256 이 다르면 다시 받는다.
"""

from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np

DEFAULT_FIDELITY = 0.65
DEFAULT_BLEND = 0.85

CODEFORMER_FILE = "codeformer.pth"
DETECTION_FILE = "detection_Resnet50_Final.pth"
PARSING_FILE = "parsing_parsenet.pth"

CODE_WEIGHT_SPECS: dict[str, dict[str, Any]] = {
    CODEFORMER_FILE: {
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "bytes": 376637898,
        "sha256": "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
    },
    DETECTION_FILE: {
        "url": "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
        "bytes": 109497761,
        "sha256": "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d",
    },
    PARSING_FILE: {
        "url": "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
        "bytes": 85331193,
        "sha256": "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2",
    },
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weight_is_valid(path: Path, spec: dict[str, Any]) -> bool:
    """파일이 있고 크기·sha256 이 명세와 같은지."""
    path = Path(path)
    if not path.is_file():
        return False
    if "bytes" in spec and path.stat().st_size != int(spec["bytes"]):
        return False
    if "sha256" in spec and file_sha256(path) != str(spec["sha256"]):
        return False
    return True


def _download_verified(url: str, target: Path, spec: dict[str, Any], *, timeout: float = 120.0,
                       retries: int = 3) -> None:
    """공식 URL → `.part` 로 스트리밍 → 크기·sha256 검증 후 원자적 교체."""
    part = target.with_name(target.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            part.unlink(missing_ok=True)
            request = urllib.request.Request(url, headers={"User-Agent": "clone-infinitetalk-worker"})
            with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as out:  # noqa: S310 - https 고정 URL
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            if not weight_is_valid(part, spec):
                raise RuntimeError(
                    f"다운로드 검증 실패: {target.name} ({part.stat().st_size if part.exists() else 0}B)"
                )
            os.replace(part, target)
            return
        except Exception as exc:  # noqa: BLE001 - 재시도 후 마지막 오류를 그대로 올린다
            last_error = exc
            part.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"CodeFormer 가중치 다운로드 실패: {url} ({last_error})")


def ensure_codeformer_weights(
    weights_dir: Path | str,
    *,
    allow_download: bool = True,
    logger: Callable[[str], None] = print,
    specs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, str]:
    """네트워크 볼륨(weights_dir)에 CodeFormer 가중치 3종을 준비한다."""
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    active_specs = specs if specs is not None else CODE_WEIGHT_SPECS
    resolved: dict[str, str] = {}
    for name, spec in active_specs.items():
        target = weights_dir / name
        if not weight_is_valid(target, spec):
            if not allow_download:
                raise FileNotFoundError(f"CodeFormer 가중치가 없습니다: {target}")
            logger(f"[codeformer] 가중치 내려받기: {name} ← {spec['url']}")
            _download_verified(spec["url"], target, spec)
        resolved[name] = str(target)
    return resolved


def _tensor_to_bgr_uint8(tensor: Any, *, min_max: tuple[float, float] = (-1.0, 1.0)) -> np.ndarray:
    """CodeFormer 출력 텐서([-1,1], RGB, CHW)를 BGR uint8 HWC 로 (basicsr.utils.tensor2img 동일)."""
    import cv2  # noqa: PLC0415

    low, high = min_max
    out = ((tensor.squeeze(0).detach().float().clamp(low, high) - low) / (high - low) * 255.0)
    out = out.round().byte().cpu().numpy().transpose(1, 2, 0)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


class CodeFormerFaceRestorer:
    """CodeFormer + facexlib 정렬/역합성 파이프라인(프레임 1장 단위)."""

    def __init__(
        self,
        weights_dir: Path | str,
        *,
        fidelity: float = DEFAULT_FIDELITY,
        device: str | None = None,
        allow_download: bool = True,
        logger: Callable[[str], None] = print,
    ) -> None:
        import torch  # noqa: PLC0415

        weights_dir = Path(weights_dir)
        paths = ensure_codeformer_weights(weights_dir, allow_download=allow_download, logger=logger)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fidelity = float(fidelity)
        self.frames_restored = 0
        self.frames_skipped = 0

        from codeformer import CodeFormer  # noqa: PLC0415 - vendored (basicsr 의존 제거)

        self.net = CodeFormer(
            dim_embd=512,
            codebook_size=1024,
            n_head=8,
            n_layers=9,
            connect_list=["32", "64", "128", "256"],
        )
        checkpoint = torch.load(paths[CODEFORMER_FILE], map_location="cpu")
        state = checkpoint.get("params_ema", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        self.net.to(self.device)

        from facexlib.utils.face_restoration_helper import FaceRestoreHelper  # noqa: PLC0415

        # model_rootpath=weights_dir → facexlib 가 검출·파싱 가중치를 여기서 찾는다(자동 다운로드 없음).
        self.helper = FaceRestoreHelper(
            1,
            face_size=512,
            crop_ratio=(1, 1),
            det_model="retinaface_resnet50",
            save_ext="png",
            use_parse=False,
            device=self.device,
            model_rootpath=str(weights_dir),
        )
        self.has_face_parse = bool(getattr(self.helper, "use_parse", False) and
                                   getattr(self.helper, "face_parse", None) is not None)

    def restore_frame(self, frame_rgb: np.ndarray, *, blend: float = DEFAULT_BLEND) -> tuple[np.ndarray, bool]:
        """RGB uint8 프레임(H×W×3)의 얼굴만 CodeFormer 로 복원해 돌려준다. 얼굴을 못 찾으면 원본 그대로."""
        import cv2  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from facexlib.utils.misc import img2tensor  # noqa: PLC0415
        from torchvision.transforms.functional import normalize  # noqa: PLC0415

        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            return frame_rgb, False
        bgr = cv2.cvtColor(np.ascontiguousarray(frame_rgb), cv2.COLOR_RGB2BGR)
        helper = self.helper
        helper.clean_all()
        helper.read_image(bgr)
        found = helper.get_face_landmarks_5(only_center_face=True, resize=640, eye_dist_threshold=5)
        if not found:
            self.frames_skipped += 1
            return frame_rgb, False
        helper.align_warp_face()
        for cropped_face in helper.cropped_faces:
            tensor = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
            normalize(tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            tensor = tensor.unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.net(tensor, w=self.fidelity, adain=True)[0]
                restored_face = _tensor_to_bgr_uint8(output, min_max=(-1.0, 1.0))
            del output, tensor
            helper.add_restored_face(restored_face.astype(np.uint8))
        helper.get_inverse_affine(None)
        restored_bgr = helper.paste_faces_to_input_image(upsample_img=None)
        if restored_bgr.shape[:2] != frame_rgb.shape[:2]:
            self.frames_skipped += 1
            return frame_rgb, False
        restored_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        alpha = float(max(0.0, min(1.0, blend)))
        if alpha < 1.0:
            original = frame_rgb.astype(np.float32)
            mixed = original + (restored_rgb.astype(np.float32) - original) * alpha
            restored_rgb = np.clip(np.round(mixed), 0, 255).astype(np.uint8)
        self.frames_restored += 1
        return restored_rgb, True

    def close(self) -> None:
        """GPU 메모리 반환(다음 업스케일 작업 전에 호출)."""
        try:
            import torch  # noqa: PLC0415

            self.helper = None  # type: ignore[assignment]
            self.net = None  # type: ignore[assignment]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - 정리 실패는 삼킨다
            pass


def load_face_restorer(
    weights_dir: Path | str,
    *,
    fidelity: float = DEFAULT_FIDELITY,
    allow_download: bool = True,
    logger: Callable[[str], None] = print,
) -> CodeFormerFaceRestorer:
    """handler 가 쓰는 팩토리(테스트에서 가짜 복원기로 교체할 수 있는 지점)."""
    return CodeFormerFaceRestorer(
        weights_dir, fidelity=fidelity, allow_download=allow_download, logger=logger
    )
