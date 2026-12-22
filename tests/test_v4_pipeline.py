"""InfiniteTalk 1080p 워커 v4 로컬 단위 테스트 (GPU·torch 없이 실행).

검증 항목
  1. cover 업스케일 배율: 896×448 → 2160×1080, 1280×720 → 1920×1080(crop 없음).
  2. ffmpeg 인코딩: 비등방 스트레치 없이 1920×1080 중앙 crop (종횡비 오차 0%).
  3. 치아 마스크 타원 윈도우: ROI 직사각형 경계(위 y 0.56 포함) 변화 0 — 경계 스텝 제거.
  4. 타원 윈도우가 코끝 하이라이트(ROI 상단)를 건드리지 않고 치아만 보정.
  5. 윈도우를 끄면(v3 동작) ROI 경계에 스텝이 생김 — 회귀 가드.

로컬 ffmpeg(9.x)에는 `-vsync` 가 없으므로 테스트에서만 `-fps_mode` 로 바꿔 실행한다.
워커 이미지(ffmpeg 4.4.2)는 `-vsync cfr` 을 그대로 쓴다.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import handler  # noqa: E402

TMP = Path("/tmp/infinitetalk_v4_test")


def _ffprobe_wh(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"])


def _local_ffmpeg(command: list[str]) -> None:
    """로컬 ffmpeg 9 호환: -vsync cfr → -fps_mode cfr."""
    cmd = []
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
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-800:])


def _make_source_mp4(path: Path, w: int, h: int, frames: int = 3, fps: int = 25) -> None:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=gray:s={w}x{h}:r={fps}:d={frames / fps}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True, capture_output=True,
    )


def test_cover_outscale_values() -> None:
    o480 = handler._cover_outscale(896, 448)
    assert o480 == 2.4108, o480
    assert [int(896 * o480), int(448 * o480)] == [2160, 1080]

    o720 = handler._cover_outscale(1280, 720)
    assert o720 == 1.5, o720
    assert [int(1280 * o720), int(720 * o720)] == [1920, 1080]

    # 720p 버킷 실측 소스(1280×704)도 세로를 1080 으로 덮는다.
    o704 = handler._cover_outscale(1280, 704)
    assert [int(1280 * o704), int(704 * o704)] == [1963, 1080]


def test_encode_2160x1080_center_crop_keeps_aspect() -> None:
    """2160×1080(2:1) → 1920×1080 중앙 crop — 원(정원)이 정원으로 남는지(가로 눌림 0)."""
    work = TMP / "crop2160"
    shutil.rmtree(work, ignore_errors=True)
    frames = work / "frames"
    frames.mkdir(parents=True)
    # 2160×1080 도형: 가운데 정원(지름 300) + 좌우 120px 가장자리 띠(빨강/파랑).
    # 가로로 눌리는 v3 방식이면 정원이 가로로 0.889 배 찌그러진다.
    W, H, R = 2160, 1080, 150
    base = Image.new("RGB", (W, H), (128, 128, 128))
    d = ImageDraw.Draw(base)
    cx, cy = W // 2, H // 2
    d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=(255, 255, 255))
    d.rectangle((0, 0, 119, H - 1), fill=(255, 0, 0))  # 왼쪽 120px 띠(중앙 crop 으로 사라짐)
    d.rectangle((W - 120, 0, W - 1, H - 1), fill=(0, 0, 255))  # 오른쪽 120px 띠
    for i in range(1, 4):
        base.save(frames / f"f_{i:06d}.png")
    src = work / "src.mp4"
    _make_source_mp4(src, 896, 448, frames=3)

    orig_run = handler._run_ffmpeg
    handler._run_ffmpeg = _local_ffmpeg  # type: ignore[assignment]
    try:
        out = work / "out_1080.mp4"
        handler._encode_frames_to_1080p(frames, src, out)
    finally:
        handler._run_ffmpeg = orig_run  # type: ignore[assignment]

    assert _ffprobe_wh(out) == (1920, 1080)

    # 첫 프레임을 꺼내 정원 지름(가로/세로)을 잰다.
    png = work / "first.png"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(out),
         "-frames:v", "1", str(png)],
        check=True,
    )
    arr = np.asarray(Image.open(png).convert("RGB")).astype(np.float32)
    white = arr.min(axis=2) > 200
    ys, xs = np.nonzero(white)
    w_diam = int(xs.max() - xs.min() + 1)
    h_diam = int(ys.max() - ys.min() + 1)
    # 원은 YUV420/인코딩 경계에서 ±4px 여유. 가로 눌림(v3: 0.889)이면 300→267 이 된다.
    assert abs(w_diam - h_diam) <= 6, (w_diam, h_diam)
    assert 290 <= w_diam <= 310, w_diam

    # 좌우 120px 띠는 중앙 crop 으로 잘려 나갔는지(가장자리 픽셀이 빨강/파랑이 아니어야 함).
    left = arr[:, :4, :].reshape(-1, 3).mean(axis=0)
    right = arr[:, -4:, :].reshape(-1, 3).mean(axis=0)
    assert left[0] < 200 and right[2] < 200, (left, right)


def test_encode_1920x1080_no_crop() -> None:
    """이미 1920×1080 인 프레임은 crop 없이 그대로(가장자리 띠 보존)."""
    work = TMP / "nocrop1920"
    shutil.rmtree(work, ignore_errors=True)
    frames = work / "frames"
    frames.mkdir(parents=True)
    base = Image.new("RGB", (1920, 1080), (128, 128, 128))
    d = ImageDraw.Draw(base)
    d.rectangle((0, 0, 9, 1079), fill=(255, 0, 0))
    d.rectangle((1910, 0, 1919, 1079), fill=(0, 0, 255))
    for i in range(1, 4):
        base.save(frames / f"f_{i:06d}.png")
    src = work / "src.mp4"
    _make_source_mp4(src, 1280, 720, frames=3)

    orig_run = handler._run_ffmpeg
    handler._run_ffmpeg = _local_ffmpeg  # type: ignore[assignment]
    try:
        out = work / "out_1080.mp4"
        handler._encode_frames_to_1080p(frames, src, out)
    finally:
        handler._run_ffmpeg = orig_run  # type: ignore[assignment]

    assert _ffprobe_wh(out) == (1920, 1080)
    png = work / "first.png"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(out),
         "-frames:v", "1", str(png)],
        check=True,
    )
    arr = np.asarray(Image.open(png).convert("RGB")).astype(np.float32)
    # crop 이 없었으므로 왼쪽 10px 는 여전히 빨강, 오른쪽 10px 는 파랑.
    assert arr[:, :6, 0].mean() > 180 and arr[:, :6, 2].mean() < 100
    assert arr[:, -6:, 2].mean() > 180 and arr[:, -6:, 0].mean() < 100


def _synthetic_face_frame() -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """v3 실측과 같은 얼굴 상자(372×372 @ 792,240)로 합성 프레임을 만든다.

    - 피부 바탕(밝은 살색) + 미세 그라디언트/노이즈
    - 코끝 하이라이트: rel-face x 0.40~0.55 · y 0.56~0.64 (밝고 채도 낮음 → 마스크가 세게 걸림)
    - 치아 패치: rel-face x 0.43~0.57 · y 0.78~0.83 (밝은 아이보리)
    `out` 은 날카로운 ESRGAN 프레임, `base` 는 살짝 뭉갠 480p 리사이즈 대역(다르게).
    """
    rng = np.random.default_rng(42)
    h, w = 1080, 1920
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    skin = np.stack(
        [
            205 + 10 * np.sin(xx / 37.0) * np.cos(yy / 41.0),
            160 + 8 * np.cos(xx / 29.0),
            140 + 6 * np.sin(yy / 33.0),
        ],
        axis=-1,
    )
    img = skin + rng.normal(0, 4.0, size=(h, w, 3)).astype(np.float32)
    fx, fy, fw, fh = 792, 240, 372, 372

    def box(x0: float, x1: float, y0: float, y1: float) -> tuple[int, int, int, int]:
        return (
            int(fx + x0 * fw), int(fx + x1 * fw),
            int(fy + y0 * fh), int(fy + y1 * fh),
        )

    nx0, nx1, ny0, ny1 = box(0.40, 0.55, 0.56, 0.64)
    img[ny0:ny1, nx0:nx1] = (246, 196, 178)  # 코끝 하이라이트 (v3 마스크가 걸리던 자리)
    # 입 안 어둠 위에 치아 패치
    mx0, mx1, my0, my1 = box(0.40, 0.60, 0.775, 0.835)
    img[my0:my1, mx0:mx1] = (78, 40, 38)
    tx0, tx1, ty0, ty1 = box(0.43, 0.57, 0.78, 0.83)
    img[ty0:ty1, tx0:tx1] = (232, 220, 205)  # 치아
    out = np.clip(np.round(img), 0, 255).astype(np.uint8)

    # base(원본 리사이즈) = 살짝 블러된 버전. float 로 변환해 반환.
    import cv2

    base = cv2.GaussianBlur(out, (0, 0), 1.0)
    return out, base, (fx, fy, fw, fh)


def test_teeth_window_removes_roi_boundary_step() -> None:
    out, base, face_box = _synthetic_face_frame()
    fx, fy, fw, fh = face_box
    x0 = int(fx + handler.TEETH_ROI_X0 * fw)
    x1 = int(fx + handler.TEETH_ROI_X1 * fw)
    y0 = int(fy + handler.TEETH_ROI_Y0 * fh)
    y1 = int(fy + handler.TEETH_ROI_Y1 * fh)

    res = handler._soften_teeth_highlights(out.copy(), base, face_box)
    diff = np.abs(res.astype(np.int16) - out.astype(np.int16)).astype(np.float32)

    # 1) ROI 직사각형 경계 링은 픽셀 하나도 바뀌지 않는다 → 경계 스텝 0.
    assert diff[y0, x0:x1].max() == 0.0, diff[y0, x0:x1].max()
    assert diff[y1 - 1, x0:x1].max() == 0.0, diff[y1 - 1, x0:x1].max()
    assert diff[y0:y1, x0].max() == 0.0, diff[y0:y1, x0].max()
    assert diff[y0:y1, x1 - 1].max() == 0.0, diff[y0:y1, x1 - 1].max()

    # 2) 경계를 가로지르는 행 스텝(안쪽 행 vs 바깥 행)이 v3 대비 늘지 않는다.
    step_out = np.abs(out[y0].astype(np.float32) - out[y0 - 1].astype(np.float32))[x0:x1].mean()
    step_res = np.abs(res[y0].astype(np.float32) - res[y0 - 1].astype(np.float32))[x0:x1].mean()
    assert abs(step_res - step_out) < 0.05, (step_out, step_res)

    # 3) 코끝 하이라이트 구간(rel-face y < 0.70)은 전혀 바뀌지 않는다.
    nose_end = int(fy + 0.70 * fh)
    assert diff[:nose_end, :].max() == 0.0, diff[:nose_end, :].max()

    # 4) 치아 패치는 실제로 보정됐다(중심부 평균 변화 > 3 레벨).
    tcx = int(fx + 0.50 * fw)
    tcy = int(fy + 0.805 * fh)
    core = diff[tcy - 6:tcy + 6, tcx - 12:tcx + 12]
    assert float(core.mean()) > 3.0, float(core.mean())


def test_teeth_window_disabled_shows_boundary_step() -> None:
    """윈도우를 끄면(v3 동작) ROI 상단에 코끝 하이라이트 경계 스텝이 생김을 확인."""
    out, base, face_box = _synthetic_face_frame()
    fx, fy, fw, fh = face_box
    x0 = int(fx + handler.TEETH_ROI_X0 * fw)
    x1 = int(fx + handler.TEETH_ROI_X1 * fw)
    y0 = int(fy + handler.TEETH_ROI_Y0 * fh)

    orig = handler.TEETH_WINDOW_ENABLE
    handler.TEETH_WINDOW_ENABLE = False
    try:
        res_v3 = handler._soften_teeth_highlights(out.copy(), base, face_box)
    finally:
        handler.TEETH_WINDOW_ENABLE = orig
    mod = np.abs(res_v3.astype(np.int16) - out.astype(np.int16)).astype(np.float32)
    # v3: ROI 첫 행(안)은 바뀌고 바로 위 행(밖)은 0 → 수정량 프로파일에 직사각형 스텝이 생긴다.
    inside = float(mod[y0, x0:x1].mean())
    outside = float(mod[y0 - 1, x0:x1].mean())
    assert inside > 1.0 and outside == 0.0, (inside, outside)
    assert inside - outside > 1.0


def main() -> None:
    test_cover_outscale_values()
    test_encode_2160x1080_center_crop_keeps_aspect()
    test_encode_1920x1080_no_crop()
    test_teeth_window_removes_roi_boundary_step()
    test_teeth_window_disabled_shows_boundary_step()
    print("v4 handler tests PASS (5/5)")


if __name__ == "__main__":
    main()
