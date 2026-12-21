# InfiniteTalk 4스텝(720p) + Real-ESRGAN 1080p 업스케일 RunPod 워커

공개 저장소 `daehaninfo/clone-infinitetalk-worker` — GHCR 이미지 `ghcr.io/daehaninfo/infinitetalk-1080p` 를
GitHub Actions 표준 러너(0원)로 빌드·푸시한다.

클론스튜디오 자체 립싱크 엔진의 GPU 워커다. 2026-12-21 대표님 확정 지시
("#43746: 2번 자체엔진", "InfiniteTalk 4스텝 720p + 1080p 업스케일 자체 엔진")로 만들었다.
LatentSync 1.6(512px)이 입만 따로 놀던 한계를 넘어, 입·턱·볼·고개가 말에 맞춰 함께
움직이는 InfiniteTalk(Wan2.1-I2V-14B 기반)로 720p 조각을 만들고 Real-ESRGAN으로 1080p로 올린다.

## 구성

| 파일 | 역할 |
|---|---|
| `handler.py` | RunPod 서버리스 핸들러 — 입력 검증 → InfiniteTalk 4스텝 생성 → Real-ESRGAN 1080p 업스케일 → R2/b64 반환 |
| `Dockerfile` | 공식 InfiniteTalk 저장소 + ffmpeg + runpod SDK + Real-ESRGAN 설치 이미지 |

클론스튜디오 쪽 게이트웨이는 `services/api/app/console/infinitetalk_gateway.py` 다.
게이트웨이가 음성을 15~20초 조각으로 나눠 병렬 제출하고, 이 워커가 조각마다 1080p MP4를
돌려주면 게이트웨이가 이어 붙여 원본 음성을 다시 먹인다.

## 요청·응답 계약

요청 (`event["input"]`)

| 필드 | 필수 | 기본 | 설명 |
|---|---|---|---|
| `cond_video_url` 또는 `cond_video_b64` | 예 | — | 인물 사진(png/jpg) 또는 모션 베이스 영상(mp4/mov) |
| `audio_url` 또는 `audio_b64` | 예 | — | 조각 음성(wav/mp3) |
| `cond_kind` | 아니오 | 확장자로 추정 | `image` 또는 `video` |
| `duration_seconds` | 아니오 | ffprobe 실측 | 조각 길이(최대 25초) |
| `prompt` | 아니오 | 차분한 강의 상황 영문 프롬프트 | Wan 텍스트 프롬프트 |
| `steps` | 아니오 | `4` | 4~8 (LightX2V 4스텝 LoRA 사용) |
| `size` | 아니오 | `720p` | 720p(1280×720) 고정 |
| `upscale` | 아니오 | `1080p` | `1080p`(1920×1080) 또는 `off` |
| `seed` | 아니오 | `42` | 재현용 시드 |
| `fps` | 아니오 | `25` | 15~30 |
| `motion_frame` | 아니오 | `9` | InfiniteTalk 스트리밍 모션 프레임 |
| `audio_guide_scale` | 아니오 | `2.0` | LoRA 사용 시 공식 권장 2 |
| `text_guide_scale` | 아니오 | `1.0` | LoRA 사용 시 공식 권장 1 |
| `sample_shift` | 아니오 | `5.0` | LightX2V 권장 shift |
| `return_mode` | 아니오 | `b64` | `url`(R2 업로드) 또는 `b64` |
| `r2_key` | url 시 예 | — | 결과를 올릴 R2 키 |
| `allow_lanczos_fallback` | 아니오 | `false` | Real-ESRGAN 실패 시 ffmpeg lanczos로 대체할지(대체하면 `upscale_engine: ffmpeg_lanczos`로 표시) |

`return_mode=url` 은 워커 환경변수 `R2_ENDPOINT`·`R2_BUCKET`·`R2_ACCESS_KEY_ID`·
`R2_SECRET_ACCESS_KEY` 가 있어야 동작한다(`R2_PUBLIC_BASE`가 있으면 공개 URL, 없으면 presigned GET).

성공 응답 (`output`)

```json
{"version": "infinitetalk-4step-720p-esrgan-1080p-v1",
 "model": "Wan2.1 InfiniteTalk 14B (LightX2V 4-step FP8) + Real-ESRGAN",
 "steps": 4, "size": "720p", "seed": 42,
 "width": 1920, "height": 1080, "fps": 25, "duration": 18.0, "frames": 450, "bytes": 8123456,
 "processing_time": 143.2, "upscale": "1080p", "upscale_engine": "realesrgan_x4v3",
 "video_url": "https://…", "r2_key": "renders/infinitetalk/…/out.mp4"}
```

실패는 `{"error": "코드: 사유"}` 로 돌아오고 게이트웨이는 성공으로 바꾸지 않는다.

## 가중치 준비 (네트워크 볼륨 `/runpod-volume/weights`)

공식 `MeiGen-AI/InfiniteTalk` README의 다운로드 경로를 그대로 쓴다.

```bash
huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir /runpod-volume/weights/Wan2.1-I2V-14B-480P
huggingface-cli download TencentGameMate/chinese-wav2vec2-base --local-dir /runpod-volume/weights/chinese-wav2vec2-base
huggingface-cli download TencentGameMate/chinese-wav2vec2-base model.safetensors --revision refs/pr/1 --local-dir /runpod-volume/weights/chinese-wav2vec2-base
huggingface-cli download MeiGen-AI/InfiniteTalk --local-dir /runpod-volume/weights/InfiniteTalk

# 4스텝 증류 LoRA (LightX2V I2V 720p rank64)
huggingface-cli download Kijai/WanVideo_comfy \
  Lightx2v/lightx2v_I2V_14B_720p_cfg_step_distill_rank64_bf16.safetensors \
  --local-dir /runpod-volume/weights/lightx2v

# Real-ESRGAN compact (x4v3) — 1080p 업스케일
huggingface-cli download ai-forever/Real-ESRGAN realesr-general-x4v3.pth \
  --local-dir /runpod-volume/weights/realesrgan
```

FP8 양자화 모델은 공식 README "Run with the quantization model" 그대로
`/runpod-volume/weights/InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors` 에 두면
`handler.py` 가 `--quant fp8 --quant_dir …` 로 넘긴다(파일이 없으면 BF16으로 돈다).

## 배포 절차 (남은 외부 작업)

이미지 빌드·푸시는 이 공개 저장소(`daehaninfo/clone-infinitetalk-worker`)의 GitHub Actions
워크플로 `.github/workflows/build.yml` 이 맡는다 — `workflow_dispatch` 또는 `Dockerfile`·
`handler.py` 변경 푸시로 `ghcr.io/daehaninfo/infinitetalk-1080p:latest` 와 `sha-<commit>`
태그를 빌드·푸시한다(레지스트리 로그인은 기본 `GITHUB_TOKEN` + `permissions: packages: write`).
공개 저장소의 표준 러너 Actions 사용료는 0원이다.

1. GitHub Actions에서 `build-infinitetalk-worker` 실행 → 성공 시 GHCR 패키지
   `ghcr.io/daehaninfo/infinitetalk-1080p:latest` 확인
   ```bash
   gh workflow run build.yml -R daehaninfo/clone-infinitetalk-worker --ref main
   gh run list -R daehaninfo/clone-infinitetalk-worker --workflow build.yml --limit 3
   ```
   2026-12-22 첫 성공 빌드(run 50849661020): `latest` → `sha256:48cf5ea80ca2e0ef80e4204875dbd4d20b28da10c53c343667f9cbbfdf7044a7`
   (linux/amd64), 같이 푸시된 `sha-d930f887b9be5b004c5c20e6cfc6839f1a1a34f3` 태그.
2. RunPod 콘솔에서 Serverless Endpoint 생성 — 이미지 `ghcr.io/daehaninfo/infinitetalk-1080p:latest`
   (공개 패키지라 GHCR 자격증명 없이 익명 pull 가능 — 2026-12-22 익명 manifests HTTP 200 확인),
   GPU 48GB급(L40S/A40/RTX A6000),
   컨테이너 디스크 20GB, 네트워크 볼륨 `/runpod-volume`(가중치), Active Workers 0(유휴 과금 없음),
   환경변수 `R2_ENDPOINT`·`R2_BUCKET=cloneedu-videos`·`R2_ACCESS_KEY_ID`·`R2_SECRET_ACCESS_KEY`·
   `R2_PUBLIC_BASE`.
3. HF Space `LeeWonJoo/clone-studio-api` Variable에
   `CLONE_STUDIO_RUNPOD_ENDPOINT_INFINITETALK=<엔드포인트 ID>` 를 넣으면
   `/api/live-studio/infinitetalk/capabilities` 의 `state.mode` 가 `ready` 가 된다.
4. 첫 실행(15~20초 1조각)으로 `est_gpu_seconds_per_video_second`(현재 30 GPU·초/초 추정)와
   실제 단가를 재보정한다.

전제 비용: 48GB GPU $0.79/h 기준 추정 30 GPU·초/영상1초 → 8초 약 $0.05(약 75원),
1분 약 $0.40(약 580원). 첫 실사 실행 전에는 승인된 예산 안에서 1조각만 시험한다.

## 로컬 검증

```bash
cd /workspace/projects/clone-studio
python3 -m ruff check workers/infinitetalk-1080p/handler.py
cd services/api && CLONE_STUDIO_STYLE_DB=/tmp/styles.db python3 -m pytest tests/test_infinitetalk_gateway.py -q
```

`handler.py` 는 GPU·torch 없이도 import 되어 `parse_input`·`build_command`·`probe_video` 같은
순수 로직을 시험할 수 있다. 실제 GPU 추론은 엔드포인트를 만든 뒤 1조각으로 검증한다.
