# syntax=docker/dockerfile:1
# 클론스튜디오 InfiniteTalk 4스텝(LightX2V FP8) 720p + Real-ESRGAN 1080p 업스케일
# RunPod 서버리스 워커 이미지.
#
# 빌드·푸시는 이 공개 저장소의 .github/workflows/build.yml 이 맡는다(GHCR, 표준 러너 0원).
#   gh workflow run build.yml -R daehaninfo/clone-infinitetalk-worker --ref main
# 수동 빌드 예시
#   docker build -t ghcr.io/daehaninfo/infinitetalk-1080p:latest .
#   docker push ghcr.io/daehaninfo/infinitetalk-1080p:latest
#
# 가중치는 이미지에 굽지 않고 RunPod 네트워크 볼륨(/runpod-volume/weights)에 둔다.
# 받아야 할 파일 목록은 같은 폴더 README.md 의 "가중치 준비" 절 참고.
ARG BASE_IMAGE=runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    INFINITETALK_REPO_DIR=/opt/InfiniteTalk \
    INFINITETALK_WEIGHTS_DIR=/runpod-volume/weights \
    INFINITETALK_CKPT_DIR=/runpod-volume/weights/Wan2.1-I2V-14B-480P \
    INFINITETALK_QUANT_DIR=/runpod-volume/weights/InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors \
    INFINITETALK_WAV2VEC_DIR=/runpod-volume/weights/chinese-wav2vec2-base \
    INFINITETALK_WEIGHTS=/runpod-volume/weights/InfiniteTalk/single/infinitetalk.safetensors \
    INFINITETALK_LORA=/runpod-volume/weights/lightx2v/lightx2v_I2V_14B_720p_cfg_step_distill_rank64_bf16.safetensors \
    INFINITETALK_ESRGAN_WEIGHTS=/runpod-volume/weights/realesrgan/realesr-general-x4v3.pth \
    INFINITETALK_CODEFORMER_DIR=/runpod-volume/weights/codeformer

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg git libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# 공식 InfiniteTalk 저장소(MeiGen-AI/InfiniteTalk) — 커밋을 고정해 재현 가능하게 빌드한다.
ARG INFINITETALK_COMMIT=50aa0a94184315407a991ae804d9b58d6d311ba8
RUN git clone https://github.com/MeiGen-AI/InfiniteTalk.git /opt/InfiniteTalk \
    && cd /opt/InfiniteTalk \
    && git checkout "${INFINITETALK_COMMIT}"

# 공식 requirements.txt 는 하한만 적혀 있어 2026년 최신 pip 해석에서는 transformers 5·diffusers 0.43·
# accelerate 1.16 이 들어오면서 torch 를 2.16.0 으로 올려 버려, 베이스 이미지의 torch 2.4.1+cu124·
# torchvision 0.19.1+cu124 와 충돌한다(2026-12-22 첫 빌드 실측).
# InfiniteTalk·Wan2.1 이 나온 2025년 조합으로 버전을 고정하고, torch 3종은 베이스 이미지 버전에 묶는다.
# librosa·soundfile(generate_infinitetalk.py) 과 misaki[en](kokoro) 은 requirements.txt 에 없어 추가한다.
# xformers 는 베이스 이미지에 없다(2026-12-22 빌드 실측) — attention.py 가 import xformers.ops 를 무조건 하므로
# torch==2.4.1 용 휠(0.0.28.post1)을 여기서 설치한다.
RUN printf 'torch==2.4.1\ntorchvision==0.19.1\ntorchaudio==2.4.1\n' > /tmp/torch-constraints.txt \
    && cd /opt/InfiniteTalk \
    && pip install -c /tmp/torch-constraints.txt \
        "accelerate==1.10.1" \
        "diffusers==0.35.1" \
        "transformers==4.55.4" \
        "xfuser==0.4.2" \
        "xformers==0.0.28.post1" \
        "gradio==5.49.1" \
        "optimum-quanto==0.2.6" \
        "librosa==0.11.0" \
        soundfile \
        "misaki[en]" \
        -r requirements.txt

# RunPod SDK + R2 업로드(boto3) + Real-ESRGAN.
# basicsr 1.4.2 는 torchvision>=0.17 에서 없어진 functional_tensor 를 import 하므로 패치한다.
# (명령 이름대로 `import basicsr` 를 먼저 하면 degradations.py 를 읽다가 실패하므로 경로부터 찾는다.)
RUN pip install -c /tmp/torch-constraints.txt runpod boto3 "realesrgan==0.3.0" "basicsr==1.4.2" "facexlib==0.3.0" gfpgan pillow \
    && python - <<'PY'
from importlib.util import find_spec
from pathlib import Path

root = Path(find_spec("basicsr").origin).parent
patched = 0
for path in root.rglob("*.py"):
    text = path.read_text(encoding="utf-8")
    if "torchvision.transforms.functional_tensor" in text:
        path.write_text(
            text.replace(
                "torchvision.transforms.functional_tensor",
                "torchvision.transforms.functional",
            ),
            encoding="utf-8",
        )
        patched += 1
print(f"basicsr functional_tensor 패치: {patched}개 파일")
assert patched >= 1, "basicsr degradations.py 패치 대상을 찾지 못했습니다"
PY

# 빌드 시점 의존성 검증 — torch/torchvision 짝과 런타임 import 가 실제로 되는지 확인한다.
RUN python - <<'PY'
import importlib
from importlib.util import find_spec
from pathlib import Path

import torch
import torchvision

print("torch", torch.__version__, "/ torchvision", torchvision.__version__)
for name in [
    "torchaudio",
    "xformers.ops",
    "diffusers",
    "transformers",
    "accelerate",
    "optimum.quanto",
    "librosa",
    "soundfile",
    "misaki.en",
    "misaki.espeak",
    "realesrgan",
    "basicsr",
    "runpod",
    "cv2",
]:
    importlib.import_module(name)
    print("import ok:", name)

# xfuser 는 import 시점에 torch.cuda.get_device_name() 을 불러 GPU 드라이버가 없는 빌드 컨테이너에서는
# 실패한다(2026-12-22 빌드 실측). GPU 가 있는 RunPod 에서는 그대로 import 되므로 여기서는 패키지 파일만 확인한다.
xfuser_spec = find_spec("xfuser")
assert xfuser_spec is not None and xfuser_spec.origin, "xfuser 미설치"
assert (Path(xfuser_spec.origin).parent / "core" / "distributed" / "__init__.py").is_file(), "xfuser.core.distributed 없음"
print("package present: xfuser.core.distributed")
PY

# ── flash_attn 정식 설치 (2026-12-22 v2) ────────────────────────────────────────
# PyPI flash-attn 은 소스 빌드만 제공해(수 시간) 표준 러너 빌드에 못 쓴다.
# Dao-AILab 공식 릴리스의 prebuilt 휠(torch 2.4 / cu12 / cp311)을 torch 의 C++11 ABI 에 맞춰 고른다.
RUN python - <<'PY'
import torch

abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
major, minor = torch.__version__.split("+")[0].split(".")[:2]
name = f"flash_attn-2.8.3.post2+cu12torch{major}.{minor}cxx11abi{abi}-cp311-cp311-linux_x86_64.whl"
url = "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/" + name.replace("+", "%2B")
open("/tmp/fa_url.txt", "w").write(url)
print("torch", torch.__version__, "cuda", torch.version.cuda, "cxx11abi", torch._C._GLIBCXX_USE_CXX11_ABI)
print("flash_attn wheel:", url)
PY
RUN python - <<'PY'
import os
import subprocess
import time
import urllib.parse
import urllib.request

url = open("/tmp/fa_url.txt").read().strip()
# pip 은 PEP 427 휠 파일명을 검사하므로 휠 이름 그대로 저장해야 한다(flash_attn.whl 은 거절됨).
wheel = os.path.join("/tmp", urllib.parse.unquote(url.rsplit("/", 1)[-1]))
for attempt in range(5):
    try:
        urllib.request.urlretrieve(url, wheel)
        break
    except Exception as exc:  # noqa: BLE001
        print("flash_attn wheel download retry", attempt + 1, exc, flush=True)
        time.sleep(3)
else:
    raise SystemExit("flash_attn wheel download failed")
print("flash_attn wheel file:", wheel, os.path.getsize(wheel), flush=True)
subprocess.run(["pip", "install", "--no-deps", wheel], check=True)
import flash_attn
print("flash_attn import ok:", flash_attn.__version__)
assert hasattr(flash_attn, "flash_attn_varlen_func"), "flash_attn_varlen_func 없음"
os.remove(wheel)
PY

# ── InfiniteTalk 호환·속도 패치 (2026-12-22 v2) ──────────────────────────────
# ① multitalk.py ArgSpec 제거 ② wav2vec2 eager ③ flash_attn 없으면 SDPA 폴백
# ④ _parse_args(argv)·엔진 상주 캐시·단계 타이밍 ⑤ 1인 모드 불필요한 ref 어텐션 맵 생략
COPY patches/apply_infinitetalk_patches.py /opt/worker/patches/apply_infinitetalk_patches.py
RUN python3 /opt/worker/patches/apply_infinitetalk_patches.py /opt/InfiniteTalk \
    && test -f /opt/InfiniteTalk/.clone_worker_v2

# v5: CodeFormer 얼굴 복원 — vendored 신경망 정의(codeformer/) + facexlib 정렬 파이프라인(face_restore.py).
# 가중치(codeformer.pth·detection_Resnet50_Final.pth·parsing_parsenet.pth)는 이미지에 굽지 않고
# 네트워크 볼륨(/runpod-volume/weights/codeformer)에 둔다(없으면 face_restore.py 가 1회 자동 다운로드).
COPY codeformer /opt/worker/codeformer
COPY face_restore.py it_runtime.py handler.py /opt/worker/
WORKDIR /opt/worker

# 워커 모듈 자체도 import 되는지 확인한다(GPU 없이 import 가능하게 설계된 파일).
# CodeFormer vendored 신경망과 facexlib 정렬 헬퍼가 이미지의 torch 2.4.1 / torchvision 0.19.1 / facexlib 0.3.0 에서
# 실제로 import 되는지도 빌드 시점에 확인한다(CPU).
RUN python3 -c "import handler, it_runtime, face_restore; from codeformer import CodeFormer; from facexlib.utils.face_restoration_helper import FaceRestoreHelper; print('worker import ok', handler.WORKER_VERSION, handler.REPO_DIR)"

# RunPod 서버리스: 컨테이너가 handler.py 를 실행하면 runpod.serverless 가 큐를 받는다.
CMD ["python3", "/opt/worker/handler.py"]
