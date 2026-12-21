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
    INFINITETALK_REPO_DIR=/opt/InfiniteTalk \
    INFINITETALK_WEIGHTS_DIR=/runpod-volume/weights \
    INFINITETALK_CKPT_DIR=/runpod-volume/weights/Wan2.1-I2V-14B-480P \
    INFINITETALK_QUANT_DIR=/runpod-volume/weights/InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors \
    INFINITETALK_WAV2VEC_DIR=/runpod-volume/weights/chinese-wav2vec2-base \
    INFINITETALK_WEIGHTS=/runpod-volume/weights/InfiniteTalk/single/infinitetalk.safetensors \
    INFINITETALK_LORA=/runpod-volume/weights/lightx2v/lightx2v_I2V_14B_720p_cfg_step_distill_rank64_bf16.safetensors \
    INFINITETALK_ESRGAN_WEIGHTS=/runpod-volume/weights/realesrgan/realesr-general-x4v3.pth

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
RUN pip install -c /tmp/torch-constraints.txt runpod boto3 "realesrgan==0.3.0" "basicsr==1.4.2" facexlib gfpgan pillow \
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

# flash_attn 은 선택 사항(없으면 attention.py 가 torch SDPA 로 떨어짐)이라 컴파일이 오래 걸리는 flash_attn 은 굽지 않는다.

COPY handler.py /opt/worker/handler.py
WORKDIR /opt/worker

# 워커 모듈 자체도 import 되는지 확인한다(GPU 없이 import 가능하게 설계된 파일).
RUN python3 -c "import importlib.util; spec = importlib.util.spec_from_file_location('handler', '/opt/worker/handler.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); print('handler import ok', mod.WORKER_VERSION)"

# RunPod 서버리스: 컨테이너가 handler.py 를 실행하면 runpod.serverless 가 큐를 받는다.
CMD ["python3", "/opt/worker/handler.py"]
