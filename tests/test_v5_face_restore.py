"""InfiniteTalk 1080p 워커 v5(CodeFormer 얼굴 복원) 로컬 단위 테스트 — torch·GPU 없이 실행.

검증 항목
  1. parse_input: face_restore 기본 off, codeformer/ fidelity_weight 별칭·클램프, 잘못된 값·upscale off 조합 거부.
  2. 가중치 검증(weight_is_valid)과 자동 다운로드(.part → sha256 검증 → 원자적 교체, 불일치 시 실패).
  3. mock E2E(가짜 torch/realesrgan):
     - face_restore="off" → 복원기 팩토리를 부르지 않고 v4 와 동일한 프레임을 만든다.
     - face_restore="codeformer" → 프레임마다 복원기 호출, 메타데이터 기록, 복원기가 그대로 돌려주면
       원본(off) 프레임과 픽셀 단위로 동일하다.
     - 복원기가 얼굴 사각형만 바꾸면 그 사각형 밖은 바뀌지 않는다(얼굴 국소성).
     - 복원기 실패는 FaceRestoreError 로 드러나고 lanczos 폴백으로 숨지 않는다.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import face_restore  # noqa: E402
import handler  # noqa: E402

TMP = Path("/tmp/infinitetalk_v5_test")


# ── 공통 도우미 ──────────────────────────────────────────────────────────────────


def _wav_b64(seconds: float = 0.0) -> str:
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * max(seconds, 1 / 16000)))
    return base64.b64encode(buf.getvalue()).decode()


def _png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 100, 90)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _base_event(**extra: object) -> dict:
    data = {
        "cond_video_b64": _png_b64(),
        "cond_filename": "input_frame_1080.png",
        "cond_kind": "image",
        "audio_b64": _wav_b64(0.0),
        "duration_seconds": 0.5,
    }
    data.update(extra)
    return {"input": data}


def _local_ffmpeg(command: list[str]) -> None:
    """로컬 ffmpeg 9 호환: -vsync cfr → -fps_mode cfr."""
    cmd: list[str] = []
    i = 0
    while i < len(command):
        if command[i] == "-vsync":
            cmd += ["-fps_mode", command[i + 1]]
            i += 2
            continue
        cmd.append(command[i])
        i += 1
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-600:])


class _FakeTorch(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("torch")
        self.cuda = types.SimpleNamespace(is_available=lambda: False)


class _FakeUpsampler:
    """RealESRGANer 대역: cv2.LANCZOS4 로 int(w*outscale) 크기로 키운다."""

    def __init__(self, **kwargs: object) -> None:
        self.scale = kwargs.get("scale", 4)

    def enhance(self, img: np.ndarray, outscale: float | None = None) -> tuple[np.ndarray, str]:
        import cv2

        h, w = img.shape[:2]
        ow, oh = int(w * outscale), int(h * outscale)
        return cv2.resize(img, (ow, oh), interpolation=cv2.INTER_LANCZOS4), "RGB"


def _install_fake_gpu_modules() -> dict[str, object]:
    """handler 가 함수 안에서 import 하는 torch/realesrgan 를 가짜로 바꾼다."""
    saved = {k: sys.modules.get(k) for k in (
        "torch", "realesrgan", "realesrgan.archs", "realesrgan.archs.srvgg_arch"
    )}
    sys.modules["torch"] = _FakeTorch()
    realesrgan_mod = types.ModuleType("realesrgan")
    realesrgan_mod.RealESRGANer = _FakeUpsampler  # type: ignore[attr-defined]
    archs = types.ModuleType("realesrgan.archs")
    srvgg = types.ModuleType("realesrgan.archs.srvgg_arch")

    class _FakeModel:
        def __init__(self, **kwargs: object) -> None:
            pass

    srvgg.SRVGGNetCompact = _FakeModel  # type: ignore[attr-defined]
    archs.srvgg_arch = srvgg  # type: ignore[attr-defined]
    realesrgan_mod.archs = archs  # type: ignore[attr-defined]
    sys.modules["realesrgan"] = realesrgan_mod
    sys.modules["realesrgan.archs"] = archs
    sys.modules["realesrgan.archs.srvgg_arch"] = srvgg
    return saved


def _restore_fake_modules(saved: dict[str, object]) -> None:
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod  # type: ignore[assignment]


class _FakeRestorer:
    """GPU 없는 복원기 대역 — 호출 횟수 기록, 옵션에 따라 얼굴 사각형만 바꾼다."""

    def __init__(self, *, paint: bool = False, fail: bool = False) -> None:
        self.paint = paint
        self.fail = fail
        self.calls = 0
        self.frames_restored = 0
        self.frames_skipped = 0
        self.blends: list[float] = []
        self.closed = False

    def restore_frame(self, frame_rgb: np.ndarray, *, blend: float = 0.85) -> tuple[np.ndarray, bool]:
        self.calls += 1
        self.blends.append(float(blend))
        if self.fail:
            raise RuntimeError("boom")
        if not self.paint:
            self.frames_restored += 1
            return frame_rgb, True
        out = frame_rgb.copy()
        # 얼굴 자리(가운데 240×240)만 밝게 — 국소성 검증용.
        h, w = out.shape[:2]
        cy, cx = h // 2, w // 2
        box = out[cy - 120:cy + 120, cx - 120:cx + 120].astype(np.int16) + 25
        out[cy - 120:cy + 120, cx - 120:cx + 120] = np.clip(box, 0, 255).astype(np.uint8)
        self.frames_restored += 1
        return out, True

    def close(self) -> None:
        self.closed = True


def _make_src_mp4(path: Path, w: int = 896, h: int = 448, frames: int = 3, fps: int = 25) -> None:
    frame_png = path.with_name(path.stem + "_f.png")
    rng = np.random.default_rng(7)
    arr = rng.integers(60, 200, size=(h, w, 3), dtype=np.uint8)
    arr[:, : w // 2] = (120, 150, 180)
    Image.fromarray(arr).save(frame_png)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-i", str(frame_png),
         "-t", str(frames / fps), "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True, capture_output=True,
    )


# ── 1. parse_input ────────────────────────────────────────────────────────────────


def test_parse_face_restore_options() -> None:
    work = TMP / "parse"
    shutil.rmtree(work, ignore_errors=True)

    job = handler.parse_input(_base_event(), work / "default")
    assert job.face_restore == "off", job.face_restore
    assert job.face_restore_fidelity == 0.65, job.face_restore_fidelity
    assert job.face_restore_blend == 0.85, job.face_restore_blend

    job = handler.parse_input(
        _base_event(face_restore="CodeFormer", fidelity_weight=0.7, face_restore_blend=0.6),
        work / "cf",
    )
    assert job.face_restore == "codeformer", job.face_restore
    assert job.face_restore_fidelity == 0.7, job.face_restore_fidelity
    assert job.face_restore_blend == 0.6, job.face_restore_blend

    job = handler.parse_input(
        _base_event(face_restore="codeformer", face_restore_fidelity=9.0, face_restore_blend=-3.0),
        work / "clamp",
    )
    assert job.face_restore_fidelity == 1.0 and job.face_restore_blend == 0.0

    job = handler.parse_input(_base_event(face_restore="none"), work / "none")
    assert job.face_restore == "off"

    for kwargs, code in (
        ({"face_restore": "gfpgan"}, "face_restore_invalid"),
        ({"face_restore": "codeformer", "upscale": "off"}, "face_restore_upscale_off"),
    ):
        try:
            handler.parse_input(_base_event(**kwargs), work / code)
        except handler.WorkerInputError as exc:
            assert exc.code == code, (exc.code, code)
        else:
            raise AssertionError(f"{code} 가 나와야 합니다")


# ── 2. 가중치 검증·자동 다운로드 ───────────────────────────────────────────────────


def test_weight_validation_and_download() -> None:
    work = TMP / "weights"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    assert len(face_restore.CODE_WEIGHT_SPECS) == 3
    for spec in face_restore.CODE_WEIGHT_SPECS.values():
        assert spec["url"].startswith("https://github.com/")
        assert spec["bytes"] > 50_000_000 and len(spec["sha256"]) == 64

    payload = b"tiny-codeformer-weight-bytes" * 8
    digest = hashlib.sha256(payload).hexdigest()
    spec = {"url": "", "bytes": len(payload), "sha256": digest}

    # 검증 로직
    tiny = work / "tiny.pth"
    assert not face_restore.weight_is_valid(tiny, spec)
    tiny.write_bytes(payload)
    assert face_restore.weight_is_valid(tiny, spec)
    tiny.write_bytes(payload + b"x")
    assert not face_restore.weight_is_valid(tiny, spec)

    # 없고 다운로드 금지 → FileNotFoundError
    tiny.unlink()
    try:
        face_restore.ensure_codeformer_weights(
            work, allow_download=False, specs={"tiny.pth": spec}, logger=lambda _s: None
        )
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("가중치가 없는데 FileNotFoundError 가 나지 않았습니다")

    # file:// 원본 → .part 로 받아 sha256 검증 → 원자적 교체
    src = work / "source.bin"
    src.write_bytes(payload)
    spec_dl = {"url": src.as_uri(), "bytes": len(payload), "sha256": digest}
    out = face_restore.ensure_codeformer_weights(
        work, allow_download=True, specs={"tiny.pth": spec_dl}, logger=lambda _s: None
    )
    assert Path(out["tiny.pth"]).read_bytes() == payload
    assert not (work / "tiny.pth.part").exists()

    # 깨진 원본(sha 불일치) → RuntimeError, 대상 파일은 남지 않는다(재시도 지연은 건너뜀).
    bad_src = work / "bad.bin"
    bad_src.write_bytes(payload[:-1] + b"!")
    spec_bad = {"url": bad_src.as_uri(), "bytes": len(payload), "sha256": digest}
    target_bad = work / "bad.pth"
    orig_sleep = face_restore.time.sleep
    face_restore.time.sleep = lambda _s: None  # type: ignore[assignment]
    try:
        try:
            face_restore.ensure_codeformer_weights(
                work / "bad", allow_download=True, specs={"bad.pth": spec_bad}, logger=lambda _s: None
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("sha256 불일치인데 실패하지 않았습니다")
    finally:
        face_restore.time.sleep = orig_sleep  # type: ignore[assignment]
    assert not target_bad.exists()
    assert not (work / "bad" / "bad.pth.part").exists()


# ── 3. mock E2E ──────────────────────────────────────────────────────────────────


def _run_upscale(work: Path, *, face_restore_value: str, restorer: object | None,
                 allow_fallback: bool = False) -> tuple[dict, Path]:
    work.mkdir(parents=True, exist_ok=True)
    src = work / "src.mp4"
    _make_src_mp4(src)
    dst = work / "out.mp4"

    saved_mods = _install_fake_gpu_modules()
    orig_run_ffmpeg = handler._run_ffmpeg
    orig_load = face_restore.load_face_restorer
    orig_weights = handler.ESRGAN_WEIGHTS
    orig_cf_dir = handler.CODEFORMER_DIR

    fake_weights = work / "fake_esr.pth"
    fake_weights.write_bytes(b"fake")
    handler.ESRGAN_WEIGHTS = fake_weights
    handler.CODEFORMER_DIR = work / "codeformer_weights"
    handler._run_ffmpeg = _local_ffmpeg  # type: ignore[assignment]
    called = {"load": 0}

    def _loader(*args: object, **kwargs: object) -> object:
        called["load"] += 1
        if restorer is None:
            raise AssertionError("face_restore=off 인데 복원기 팩토리가 호출됐습니다")
        return restorer

    face_restore.load_face_restorer = _loader  # type: ignore[assignment]
    try:
        info = handler.upscale_video(
            src, dst, upscale="1080p", allow_lanczos_fallback=allow_fallback,
            face_restore=face_restore_value, face_restore_fidelity=0.65, face_restore_blend=0.85,
        )
    finally:
        handler._run_ffmpeg = orig_run_ffmpeg  # type: ignore[assignment]
        face_restore.load_face_restorer = orig_load  # type: ignore[assignment]
        handler.ESRGAN_WEIGHTS = orig_weights
        handler.CODEFORMER_DIR = orig_cf_dir
        _restore_fake_modules(saved_mods)
    info["_loader_calls"] = called["load"]
    return info, work / "esrgan_out"


def test_mock_e2e_off_matches_v4_and_codeformer_is_local() -> None:
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)

    info_off, out_off = _run_upscale(TMP / "off", face_restore_value="off", restorer=None)
    assert info_off["face_restore"] == "off"
    assert info_off["_loader_calls"] == 0
    assert "codeformer_frames" not in info_off
    assert info_off["esrgan_wh"] == [2160, 1080]
    off_frames = sorted(out_off.glob("f_*.png"))
    assert len(off_frames) == 3

    # 복원기가 프레임을 그대로 돌려주면 결과 PNG 는 off 와 픽셀 단위로 동일하다.
    passthrough = _FakeRestorer(paint=False)
    info_cf, out_cf = _run_upscale(TMP / "cf_passthrough", face_restore_value="codeformer",
                                    restorer=passthrough)
    assert info_cf["face_restore"] == "codeformer"
    assert info_cf["_loader_calls"] == 1
    assert info_cf["codeformer_frames"] == 3 and info_cf["codeformer_skipped"] == 0
    assert info_cf["codeformer_fidelity"] == 0.65 and info_cf["codeformer_blend"] == 0.85
    assert passthrough.calls == 3 and passthrough.blends == [0.85, 0.85, 0.85]
    assert passthrough.closed is True
    for a, b in zip(sorted(out_cf.glob("f_*.png")), off_frames):
        assert a.read_bytes() == b.read_bytes(), a.name

    # 얼굴 사각형만 바꾸는 복원기 → 그 사각형 밖은 그대로다.
    painter = _FakeRestorer(paint=True)
    _info_paint, out_paint = _run_upscale(TMP / "cf_paint", face_restore_value="codeformer",
                                          restorer=painter)
    off_arr = np.asarray(Image.open(off_frames[0]).convert("RGB")).astype(np.int16)
    paint_arr = np.asarray(Image.open(sorted(out_paint.glob("f_*.png"))[0]).convert("RGB")).astype(np.int16)
    diff = np.abs(paint_arr - off_arr).max(axis=2)
    assert diff.max() == 25, diff.max()
    h, w = diff.shape
    mask = np.zeros_like(diff, dtype=bool)
    cy, cx = h // 2, w // 2
    mask[cy - 120:cy + 120, cx - 120:cx + 120] = True
    assert diff[~mask].max() == 0, diff[~mask].max()
    assert (diff[mask] > 0).mean() > 0.99


def test_mock_e2e_restore_failure_is_not_hidden_by_fallback() -> None:
    shutil.rmtree(TMP / "fail", ignore_errors=True)
    failing = _FakeRestorer(fail=True)
    try:
        _run_upscale(TMP / "fail", face_restore_value="codeformer", restorer=failing,
                     allow_fallback=True)
    except handler.FaceRestoreError as exc:
        assert "CodeFormer 얼굴 복원 실패" in str(exc), str(exc)
    else:
        raise AssertionError("FaceRestoreError 가 나와야 합니다(lanczos 폴백으로 숨으면 안 됨)")
    assert failing.calls == 1


def main() -> None:
    test_parse_face_restore_options()
    test_weight_validation_and_download()
    test_mock_e2e_off_matches_v4_and_codeformer_is_local()
    test_mock_e2e_restore_failure_is_not_hidden_by_fallback()
    print("v5 handler tests PASS (4/4)")


if __name__ == "__main__":
    main()
