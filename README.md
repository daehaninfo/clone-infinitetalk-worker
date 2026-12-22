# InfiniteTalk 4스텝(720p) + Real-ESRGAN 1080p 업스케일 RunPod 워커

공개 저장소 `daehaninfo/clone-infinitetalk-worker` — GHCR 이미지 `ghcr.io/daehaninfo/infinitetalk-1080p` 를
GitHub Actions 표준 러너(0원)로 빌드·푸시한다.

## v5 (2026-12-22) — CodeFormer 얼굴 전용 복원(`face_restore`)

- **`face_restore` 옵션** — `"off"`(기본, v4 와 100% 동일) 또는 `"codeformer"`. Real-ESRGAN 업스케일 프레임의
  얼굴 영역에만 공식 CodeFormer(sczhou/CodeFormer, 신경망 정의를 `codeformer/` 에 vendored — basicsr 레지스트리 의존 제거)를
  가볍게 적용한다. 얼굴 검출·5점 랜드마크 정렬·역합성은 facexlib 0.3.0 `FaceRestoreHelper`(RetinaFace resnet50,
  512×512, `use_parse=False`)를 그대로 쓴다. 프레임마다 `only_center_face=True` 로 얼굴 1개만 복원한다.
- **`face_restore_fidelity`** (별칭 `fidelity_weight`, 기본 **0.65**) — CodeFormer `w`. 1 에 가까울수록 원본 입력에
  충실하고 0 에 가까울수록 코드북 사전 쪽으로 간다. 본인 얼굴 변형을 막으려면 0.65~0.7.
- **`face_restore_blend`** (기본 **0.85**) — 복원 결과를 원본 ESRGAN 프레임과 섞는 비율. 얼굴 마스크 안에서만
  차이가 나므로 배경·옷·목은 변하지 않는다(원본 15% 를 남겨 과복원 방지).
- **가중치 3종 자동 준비** — `face_restore.py` 가 `/runpod-volume/weights/codeformer/` 에
  `codeformer.pth`(376,637,898B) · `detection_Resnet50_Final.pth`(109,497,761B) · `parsing_parsenet.pth`(85,331,193B)이
  없거나 크기·sha256 이 다르면 공식 GitHub 릴리스에서 1회 내려받아 `.part` → 검증 → 원자적 교체한다.
- `face_restore != "off"` 는 `upscale="1080p"` 와 함께만 쓸 수 있다(`face_restore_upscale_off` 오류).
- 응답에 `face_restore`, `codeformer_frames`, `codeformer_skipped`, `codeformer_fidelity`, `codeformer_blend` 추가
  (`off` 이면 `face_restore: "off"` 만 추가되고 v4 필드는 그대로다).
- 로컬 단위 테스트: `python3 tests/test_v5_face_restore.py` (4/4 — 입력 검증·가중치 자동 다운로드·mock E2E off
  픽셀 동일·복원 국소성·실패 시 lanczos 폴백 금지). `tests/test_v4_pipeline.py` 5/5 회귀 없음.
- **v5 빌드·배포** — GitHub Actions run **50976735478** 성공(04:58:46Z → 05:06:16Z, 7m30s), commit `967a64e`
  → `latest` = `sha-967a64ebe944948c759ae60d3bd29d57f5634716`, index digest
  `sha256:f79b8ef92b8efb1f1a8405e3932b653b37332394940e9adba7ca143c9d79782e`. 엔드포인트 `qn8nlp65xbf95k` **version 6**
  (2026-12-22T05:19:06Z PATCH). 롤백: `ghcr.io/daehaninfo/infinitetalk-1080p:sha-44241e3c080a80d892151826fcab5c635b2ca6cc`(v4).
  CodeFormer 가중치 3종은 네트워크 볼륨 `/runpod-volume/weights/codeformer/` 에 sha256 검증 후 적재(임시 CPU Pod 삭제, Pod 0).
- **① v4 hq(720p) 실측** (version 5 · 같은 입력·seed 42 · `resolution=720p`): job `8b609027-775e-4c22-b613-e069d7039894-u2`
  COMPLETED — delay 31.7초 · execution **1,499.7초(25.0분)** · diffusion 947.0 / engine_load 424.4 / upscale 97.0초 ·
  source 1280×704 → outscale 1.5341 → 1963×1080 → 1920×1080 crop · 141프레임 5.696초 · 4,882,080B · 6.86Mbps ·
  비용 **$0.764**(임시 CPU Pod 포함).
- **② v5 CodeFormer(480p) 실측** (`resolution=480p` · `face_restore=codeformer` · `fidelity=0.65` · `blend=0.85`):
  job `fb99ce56-74ee-474f-a459-c94cf9d07813-u1` COMPLETED — delay 111.3초 · execution **923.2초(15.4분)** ·
  diffusion 352.5 / engine_load 445.7 / **upscale 98.7초**(v4 64.4초 + CodeFormer 34.3초 ≈ 0.24초/프레임) ·
  `codeformer_frames` 141/141 · skipped 0 · 1920×1080 141프레임 5.696초 · 4,797,732B · 6.74Mbps · 오디오 정합 0.9999@0.0ms · 비용 **$0.538**.
  잔액 11.3457 → 10.0443 (**총 $1.301**), 임시 Pod 0, 유휴 과금 0.
- **3종 육안 평가**(0.36·0.52·0.84초, `downloads/infinitetalk-v4-vs-hq-vs-v5-compare.jpg` · `…-mouth-zoom.jpg`):
  v5 는 0.52초 치아 각진 흰 덩어리가 자연스러운 앞니 2개로 정리되고(치아 밝은 픽셀 >170: 0.36/0.52/0.84초 1,582/1,201/794 →
  2,558/1,709/1,569, 215 초과 비율 1.7~6.3% → 0%), 코끝·얼굴 마스크 경계 자국 없음(육안), 안경테·눈매 윤곽이 또렷해졌다. 본인 얼굴 닮음 유지
  (영상 밖 얼굴 상관 0.9994, 얼굴 안 변경만). 피부는 CodeFormer 가 노이즈를 정리해 얼굴 전체 라플라시안 분산은 낮아질 수 있음
  (v4 136.6/172.2/205.7 → v5 118.7/151.3/125.1; 눈띠 기준 0.36초 215→260 · 0.52초 313→346).
  v4 hq 720p 는 선명도가 가장 높지만(388~395) 0.36초 치아 경계 각짐이 남고 v5 대비 비용 1.42배·시간 1.62배.

## v4 (2026-12-22) — 비율고정(가로 눌림 제거) · 코끝 네모 경계 제거 · 치아 페더

- **얼굴 가로 눌림 11.1% 제거** — v3 는 480p 버킷 프레임(896×448, 2:1)을 `outscale = 1920/896 = 2.1429` 로 1920×960 으로 키운 뒤
  ffmpeg 에서 세로만 1080 으로 늘려 얼굴이 가로로 11.1% 눌렸다. v4 는 업스케일 배율을 **cover** `max(1920/src_w, 1080/src_h)`
  (896×448 → 2.4108 → 2160×1080)로 잡고, 인코딩 필터를 `scale=1920:1080:flags=lanczos:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1`
  로 바꿔 **비등방 스트레치 없이 중앙 crop 만** 한다(종횡비 오차 0%). 720p 버킷(1280×720)은 1.5 → 1920×1080 crop 0.
  생성 버킷이 원본 16:9 사진을 2:1 로 중앙 crop 한 것이므로, 2160×1080 → 1920×1080 중앙 crop 은 좌우 5.55% 안쪽만 보는 원본 구도가 된다.
- **코끝 네모 경계 제거** — v3 마스크는 ROI 상단(y 0.56)이 코끝 하이라이트(밝고 덜 붉은 살색)에 걸려 그 부분만 부드럽게 만든
  직사각형 자국이 남았다. v4 는 얼굴 상자 기준 타원형 2D 윈도우(중심 x 0.50 · y 0.78, 반지름 x 0.20 · y 0.08, r≤0.60 은 1,
  r≥1 은 0)를 마스크에 곱하고 ROI 테두리 여백(짧은 변 8%)에서도 0 으로 떨어뜨린다 — 코끝(y 0.56~0.64)은 가중치 0, ROI 경계 변화 0.
- **치아 페더·엣지 완화** — 가우시안 페더 1.8 → 2.6px, 마스크 안에서만 약한 가우시안 엣지 소프트닝(σ 1.1px · 30%)을 더해
  0.52초 치아 윗경계의 각짐을 완화한다(입술·피부는 마스크 밖이라 불변).
- 응답에 `esrgan_wh`·`encode_filter`·`aspect_mode`·`teeth_window` 추가, `teeth_soften_version: "v4"`.
- **v4 실측**(v3 와 같은 입력·seed 42·480p→1080p, 콜드 1회): job `d4f6601e-857a-4b9a-ae06-0a70244392f9-u2` COMPLETED —
  delay 113.7초 · execution **958.0초(15.97분)** · 비용 **$0.5221** · engine_load 489.8 / diffusion 376.4 / save 3.9 / upscale 64.4초.
  1920×1080 25fps 141프레임 5.696초 · 4,137,910B · sha256 `9d6ad842…` · 오디오 정합 0.9999 @ 0.0ms.
  빌드 run **50967023110** 성공(6m40s), commit `44241e3` → `latest` = `sha-44241e3c080a80d892151826fcab5c635b2ca6cc`,
  index digest `sha256:00afd078ddc89fc4c3668ccdcff3e2f858222aa2b7e2f3681796f14240c8fe43`. 엔드포인트 `qn8nlp65xbf95k` version 5.
  롤백: `sha-8d662c9b8272fd38aee3574122947ca9604355ca`(v3).
- 로컬 단위 테스트: `python3 tests/test_v4_pipeline.py` (5/5 — cover 배율·중앙 crop 원형 유지·crop 없음·ROI 경계 변화 0·윈도우 끄면 v3 스텝 재현).

## v3 (2026-12-22) — 치아 보완 · 480p→1080p 고속 프리셋

- **치아 보완 v3** — 입 안쪽 ROI(얼굴 상자 대비 x 0.24~0.76 · y 0.56~0.86)로 좁힌 마스크(밝기 0.60→0.78 · 채도 0.24→0.36,
  가우시안 페더 1.8px) 안에서만 ① 원본 리사이즈 블렌드 최대 0.82 ② 로컬 대비 압축 40%(가우시안 σ 4px)
  ③ 하이라이트 소프트 숄더(니 0.70 · 롤 0.85) ④ 웜 틴트 0.035 ⑤ 윗입술·입꼬리 음영(0.08/0.06)을 준다.
  마스크 밖(입술 윤곽·피부·배경)은 건드리지 않는다. v2 0.36초 치아 상자 max lum 190.3→181.3.
- **`resolution`("480p" | "720p")** — 별칭 `generation_scale`·`size`. 480p 는 `--size infinitetalk-480` 뒤
  Real-ESRGAN 업스케일(동적 outscale `1920/src_w`; 480p 실측 소스 896×448 → 2.1429). 480p 전용 LightX2V LoRA
  (`INFINITETALK_LORA_480P`, 기본 `/runpod-volume/weights/lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors`)가
  있으면 자동 사용하고 응답 `lora_used` 에 남긴다.
- v3 실측(5.696초, 콜드): execution **892.8초** · $0.4874 · diffusion 427.45초 · engine_load 381.63초 · upscale 57.74초
  (v2 720p→1080p: 1,464.5초 · $0.7678 · diffusion 928.13초). 빌드 run 50957465757, commit `8d662c9`
  → `latest` = `sha-8d662c9b8272fd38aee3574122947ca9604355ca`, index digest `sha256:4817e5d358cd862080a166911476fdeff7e492fad3e3b1f96114b1a84cd89ff0`.
  엔드포인트 `qn8nlp65xbf95k` version 4. 롤백: `sha-d3eb2b235deca9abf099e6f6b51d78967dd3da48`(v2).


## v2 (2026-12-22) — 속도·치아 완화·실연결

- **호환 패치를 이미지 본체에 반영** — `patches/apply_infinitetalk_patches.py` 가 빌드 때 `/opt/InfiniteTalk` 에 적용:
  ① `wan/multitalk.py` 의 `from inspect import ArgSpec` 제거 ② wav2vec2 `attn_implementation="eager"`+가드
  ③ `multitalk_model.py`·`clip.py`·`model.py` flash_attn 없으면 SDPA 폴백 ④ `_parse_args(argv)`·`_ENGINE_CACHE`(warm cache·단계 타이밍)
  ⑤ 1인 모드(`human_num==1`)에서 쓰지 않는 `get_attn_map_with_target` 계산 생략.
- **flash_attn 2.8.3.post2 prebuilt 휠** — 빌드 중 torch 의 `_GLIBCXX_USE_CXX11_ABI` 를 읽어
  `cu12torch2.4cxx11abiTRUE/FALSE-cp311` 휠을 설치하고 import 로 검증한다(소스 빌드 없음).
- **in-process warm cache** — v1 은 작업마다 `generate_infinitetalk.py` 서브프로세스를 띄워 60GB 가중치를
  다시 읽었다. v2 는 `it_runtime.py` 로 같은 워커 프로세스에서 `generate_infinitetalk.generate()` 를 부르고,
  `_ENGINE_CACHE` 가 파이프라인·wav2vec2 를 유지한다. **같은 컨테이너가 연달아 처리하는 작업(큐에 미리 들어온
  다음 조각)에서 로드를 건너뛴다.** RunPod 은 작업이 끝나고 `idleTimeout`(5초)이 지나면 컨테이너를 stop/remove 하므로,
  한가한 뒤 새로 들어온 단발 작업은 콜드 로드다.
- **치아 과샤프닝 완화** — 기본 프롬프트에 절제된 입·치아 표현 추가, Real-ESRGAN `outscale` 2.0→1.5,
  전역 14% + Haar 얼굴 검출 기반 입·치아 하이라이트 최대 65% 원본 블리드 및 하이라이트 롤오프.
- **ffmpeg 4.4.2 호환** — 핸들러가 `-vsync cfr` 를 쓰므로 볼륨의 ffmpeg 래퍼가 필요 없다.
- 응답에 `timings`(engine_load_s·diffusion_s·save_720p_s·upscale_1080p_s)와 `warm_cache` 추가.
- v2 빌드(run 50935658387, commit `d3eb2b2`): `latest` = `sha-d3eb2b235deca9abf099e6f6b51d78967dd3da48`
  → index digest `sha256:450f594fda5de44e9a0596436673e19ad1600cc315f8c43137a569643410b0ec`.
  엔드포인트 `qn8nlp65xbf95k` 를 이 `sha-…` 태그로 PATCH(version 2)했고, HF Space `LeeWonJoo/clone-studio-api`
  변수 `CLONE_STUDIO_RUNPOD_ENDPOINT_INFINITETALK=qn8nlp65xbf95k` 로 연결·capabilities `ready` 확인.
  롤백: 같은 PATCH 로 `ghcr.io/daehaninfo/infinitetalk-1080p:sha-d930f887b9be5b004c5c20e6cfc6839f1a1a34f3`(v1).

참고: `INFINITETALK_REPO_DIR` env 가 v1 볼륨 복사본을 가리켜도, 이미지에 `.clone_worker_v2` 마커가 있으면
`handler.py` 가 `/opt/InfiniteTalk`(구워진 v2 패치 저장소)를 우선 사용한다(엔드포인트 env 에 R2 시크릿이 함께 있어
통째로 바꾸지 않았다).


클론스튜디오 자체 립싱크 엔진의 GPU 워커다. 2026-12-21 대표님 확정 지시
("#43746: 2번 자체엔진", "InfiniteTalk 4스텝 720p + 1080p 업스케일 자체 엔진")로 만들었다.
LatentSync 1.6(512px)이 입만 따로 놀던 한계를 넘어, 입·턱·볼·고개가 말에 맞춰 함께
움직이는 InfiniteTalk(Wan2.1-I2V-14B 기반)로 720p 조각을 만들고 Real-ESRGAN으로 1080p로 올린다.

## 구성

| 파일 | 역할 |
|---|---|
| `handler.py` | RunPod 서버리스 핸들러 — 입력 검증 → InfiniteTalk 4스텝 생성 → Real-ESRGAN 1080p 업스케일(+옵션 CodeFormer) → R2/b64 반환 |
| `face_restore.py` | v5 CodeFormer 얼굴 복원 — 가중치 검증·자동 다운로드, facexlib 정렬/역합성, blend |
| `codeformer/` | 공식 sczhou/CodeFormer 신경망 정의 vendored (`codeformer_arch.py`·`vqgan_arch.py`, basicsr 의존 제거) |
| `it_runtime.py` | in-process 실행기 — 워커 프로세스에 파이프라인을 상주시킨다(warm cache) |
| `patches/apply_infinitetalk_patches.py` | 빌드 때 InfiniteTalk 소스에 적용하는 호환·속도 패치(멱등) |
| `Dockerfile` | 공식 InfiniteTalk 저장소 + ffmpeg + runpod SDK + Real-ESRGAN + flash_attn(prebuilt 휠) + 패치 이미지 |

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
| `resolution` (별칭 `generation_scale`·`size`) | 아니오 | `720p` | `720p`(1280×720) 또는 `480p`(896×448 버킷→업스케일) |
| `upscale` | 아니오 | `1080p` | `1080p`(1920×1080) 또는 `off` |
| `face_restore` | 아니오 | `off` | `codeformer` 면 업스케일 프레임의 얼굴만 CodeFormer 로 복원(v5, `upscale=1080p` 전용) |
| `face_restore_fidelity` (별칭 `fidelity_weight`) | 아니오 | `0.65` | CodeFormer `w` 0~1 — 높을수록 원본 얼굴에 충실 |
| `face_restore_blend` | 아니오 | `0.85` | 복원 결과를 원본 ESRGAN 프레임과 섞는 비율 0~1(얼굴 마스크 안에서만) |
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
{"version": "infinitetalk-4step-720p-esrgan-1080p-v2",
 "model": "Wan2.1 InfiniteTalk 14B (LightX2V 4-step FP8) + Real-ESRGAN",
 "steps": 4, "size": "720p", "seed": 42,
 "width": 1920, "height": 1080, "fps": 25, "duration": 18.0, "frames": 450, "bytes": 8123456,
 "processing_time": 143.2, "upscale": "1080p", "upscale_engine": "realesrgan_x4v3",
 "esrgan_outscale": 1.5, "teeth_soften": true, "esrgan_frames": 450, "face_boxes": 450,
 "timings": {"engine_cache_hit": false, "engine_load_s": 412.4, "diffusion_s": 928.1, "save_720p_s": 5.9, "upscale_1080p_s": 93.9},
 "warm_cache": {"enabled": true, "inprocess": true, "engine_cache_hit": false},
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

# v5 CodeFormer 얼굴 복원(옵션) — 공식 GitHub 릴리스 3종. 없으면 워커가 첫 사용 때 자동으로 받는다.
mkdir -p /runpod-volume/weights/codeformer && cd /runpod-volume/weights/codeformer
curl -L -o codeformer.pth https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth
curl -L -o detection_Resnet50_Final.pth https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth
curl -L -o parsing_parsenet.pth https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth
# sha256: codeformer 1009e537…a5684b7 · detection 6d1de9c2…a5a16d · parsing 3d558d8d…920de2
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
# 워커 단독(v4: cover 배율·중앙 crop·치아 타원 윈도우 / v5: CodeFormer 입력·가중치·mock E2E) — GPU·torch 불필요
python3 tests/test_v4_pipeline.py
python3 tests/test_v5_face_restore.py

cd /workspace/projects/clone-studio
python3 -m ruff check workers/infinitetalk-1080p/handler.py
cd services/api && CLONE_STUDIO_STYLE_DB=/tmp/styles.db python3 -m pytest tests/test_infinitetalk_gateway.py -q
```

`handler.py` 는 GPU·torch 없이도 import 되어 `parse_input`·`build_command`·`probe_video` 같은
순수 로직을 시험할 수 있다. 실제 GPU 추론은 엔드포인트를 만든 뒤 1조각으로 검증한다.
