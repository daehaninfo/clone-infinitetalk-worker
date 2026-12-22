#!/usr/bin/env python3
"""InfiniteTalk 소스 트리(커밋 50aa0a9)에 클론스튜디오 RunPod 워커 v2 패치를 적용한다.

빌드 시 Dockerfile 이 `python3 patches/apply_infinitetalk_patches.py /opt/InfiniteTalk` 로 실행한다.
여러 번 실행해도 안전하도록(멱등) 이미 적용된 패치는 건너뛴다.

패치 목록
  1. wan/multitalk.py
       - `from inspect import ArgSpec` 제거 (파이썬 3.11 에서 없어진 이름, 미사용 import)
  2. generate_infinitetalk.py
       - wav2vec2 를 `attn_implementation="eager"` 로 로드 (transformers 4.55 SDPA 에서
         `output_attentions=True` 가 예외를 내지 않게)
       - `_parse_args(argv=None)` 로 인자 목록을 직접 받게 (핸들러가 프로세스 안에서 호출)
       - `_ENGINE_CACHE` 도입: 파이프라인·wav2vec2 인코더를 프로세스 메모리에 상주시켜
         같은 워커의 다음 작업에서 60GB 가중치 재로드를 건너뛴다(warm cache)
       - 단계별 소요 시간(engine_load_s · generate_s · save_s)을 `_ENGINE_CACHE["last_run"]` 에 기록
  3. src/audio_analysis/wav2vec2.py
       - `self.config.output_attentions = True` 대입을 eager 어텐션일 때만 수행
  4. wan/modules/multitalk_model.py · clip.py · model.py
       - `flash_attn` 이 설치돼 있으면 원래 flash_attention(official varlen)을 쓰고,
         없으면 attention.py 의 torch SDPA 폴백(`attention`)으로 넘긴다
  5. wan/modules/multitalk_model.py
       - 1인 모드(human_num == 1)에서는 SingleStreamMutiAttention 이 x_ref_attn_map 을 쓰지 않으므로
         블록마다 (L x N_h*N_w) 어텐션 맵을 다시 계산하던 `get_attn_map_with_target` 을 건너뛴다
         (40블록 x 매 전방 패스에서 10GB급 텐서·torch.compile 호출이 사라진다 — 수치 동일).
"""

from __future__ import annotations

import sys
from pathlib import Path

MARKER_V2 = ".clone_worker_v2"

# ── 1. wan/multitalk.py ──────────────────────────────────────────────
MULTITALK_ARGSPEC_OLD = "from inspect import ArgSpec\n"


def patch_multitalk(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if MULTITALK_ARGSPEC_OLD not in text:
        return False
    path.write_text(text.replace(MULTITALK_ARGSPEC_OLD, "", 1), encoding="utf-8")
    return True


# ── 2. generate_infinitetalk.py ─────────────────────────────────────
GEN_TIME_OLD = "import warnings\nfrom datetime import datetime"
GEN_TIME_NEW = "import time\nimport warnings\nfrom datetime import datetime"

GEN_CACHE_DECL_OLD = "def _validate_args(args):\n    # Basic check"
GEN_CACHE_DECL_NEW = (
    "# 클론스튜디오 RunPod 워커 v2: 파이프라인·가중치를 프로세스 메모리에 상주시키는 캐시.\n"
    "_ENGINE_CACHE = {}\n"
    "\n"
    "\n"
    "def _validate_args(args):\n"
    "    # Basic check"
)

GEN_PARSE_DEF_OLD = "def _parse_args():\n"
GEN_PARSE_DEF_NEW = "def _parse_args(argv=None):\n"

GEN_PARSE_CALL_OLD = "    args = parser.parse_args()\n\n    _validate_args(args)\n"
GEN_PARSE_CALL_NEW = "    args = parser.parse_args(argv)\n\n    _validate_args(args)\n"

GEN_WAV2VEC_OLD = (
    "    audio_encoder = Wav2Vec2Model.from_pretrained(wav2vec, local_files_only=True).to(device)"
)
GEN_WAV2VEC_NEW = (
    "    audio_encoder = Wav2Vec2Model.from_pretrained(\n"
    "        wav2vec, local_files_only=True, attn_implementation=\"eager\"\n"
    "    ).to(device)"
)

GEN_INIT_OLD = '''    logging.info("Creating infinitetalk pipeline.")
    wan_i2v = wan.InfiniteTalkPipeline(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        quant_dir=args.quant_dir,
        device_id=device,
        rank=rank,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp, 
        use_usp=(args.ulysses_size > 1 or args.ring_size > 1),  
        t5_cpu=args.t5_cpu,
        lora_dir=args.lora_dir,
        lora_scales=args.lora_scale,
        quant=args.quant,
        dit_path=args.dit_path,
        infinitetalk_dir=args.infinitetalk_dir
    )
    if args.num_persistent_param_in_dit is not None:
        wan_i2v.vram_management = True
        wan_i2v.enable_vram_management(
            num_persistent_param_in_dit=args.num_persistent_param_in_dit
        )
    
    generated_list = []
    with open(args.input_json, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
        
    wav2vec_feature_extractor, audio_encoder= custom_init('cpu', args.wav2vec_dir)
'''

GEN_INIT_NEW = '''    run_t0 = time.time()
    cache_key = (
        str(args.ckpt_dir),
        str(args.infinitetalk_dir),
        str(args.wav2vec_dir),
        str(args.lora_dir),
        str(args.lora_scale),
        str(args.quant),
        str(args.quant_dir),
        str(args.dit_path),
        str(args.num_persistent_param_in_dit),
    )
    if _ENGINE_CACHE.get("key") == cache_key:
        wan_i2v = _ENGINE_CACHE["pipeline"]
        wav2vec_feature_extractor, audio_encoder = _ENGINE_CACHE["wav2vec"]
        cache_hit = True
        logging.info("Reusing warm-cached InfiniteTalk pipeline (skip weight reload).")
    else:
        logging.info("Creating infinitetalk pipeline.")
        _ENGINE_CACHE.clear()
        torch.cuda.empty_cache()
        wan_i2v = wan.InfiniteTalkPipeline(
            config=cfg,
            checkpoint_dir=args.ckpt_dir,
            quant_dir=args.quant_dir,
            device_id=device,
            rank=rank,
            t5_fsdp=args.t5_fsdp,
            dit_fsdp=args.dit_fsdp,
            use_usp=(args.ulysses_size > 1 or args.ring_size > 1),
            t5_cpu=args.t5_cpu,
            lora_dir=args.lora_dir,
            lora_scales=args.lora_scale,
            quant=args.quant,
            dit_path=args.dit_path,
            infinitetalk_dir=args.infinitetalk_dir
        )
        if args.num_persistent_param_in_dit is not None:
            wan_i2v.vram_management = True
            wan_i2v.enable_vram_management(
                num_persistent_param_in_dit=args.num_persistent_param_in_dit
            )
        wav2vec_feature_extractor, audio_encoder = custom_init('cpu', args.wav2vec_dir)
        _ENGINE_CACHE["key"] = cache_key
        _ENGINE_CACHE["pipeline"] = wan_i2v
        _ENGINE_CACHE["wav2vec"] = (wav2vec_feature_extractor, audio_encoder)
        cache_hit = False
    engine_load_s = time.time() - run_t0

    generated_list = []
    with open(args.input_json, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
'''

GEN_LOOP_OLD = "    for idx, items in enumerate(zip(*conds_list)):\n"
GEN_LOOP_NEW = "    gen_t0 = time.time()\n    for idx, items in enumerate(zip(*conds_list)):\n"

GEN_APPEND_OLD = "        generated_list.append(video)\n\n    if rank == 0:\n"
GEN_APPEND_NEW = "        generated_list.append(video)\n\n    gen_s = time.time() - gen_t0\n\n    if rank == 0:\n"

GEN_END_OLD = (
    "    logging.info(f\"Saving generated video to {args.save_file}.mp4\")  \n"
    "    logging.info(\"Finished.\")"
)
GEN_END_NEW = (
    "    _ENGINE_CACHE[\"last_run\"] = {\n"
    "        \"cache_hit\": bool(cache_hit),\n"
    "        \"engine_load_s\": round(engine_load_s, 2),\n"
    "        \"generate_s\": round(gen_s, 2),\n"
    "        \"save_s\": round(time.time() - gen_t0 - gen_s, 2),\n"
    "        \"total_s\": round(time.time() - run_t0, 2),\n"
    "    }\n"
    "    logging.info(f\"Clone worker timing: {_ENGINE_CACHE['last_run']}\")\n"
    "    logging.info(f\"Saving generated video to {args.save_file}.mp4\")  \n"
    "    logging.info(\"Finished.\")"
)


def _replace(path: Path, old: str, new: str, label: str, applied_when: str | None = None) -> bool:
    text = path.read_text(encoding="utf-8")
    if applied_when is not None and applied_when in text:
        return False
    if old not in text:
        raise SystemExit(f"[patch] 앵커를 찾지 못했습니다: {path.name} :: {label}")
    if text.count(old) != 1:
        raise SystemExit(f"[patch] 앵커가 여러 곳과 일치합니다({text.count(old)}): {path.name} :: {label}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return True


def patch_generate(path: Path) -> list[str]:
    done: list[str] = []
    if _replace(path, GEN_TIME_OLD, GEN_TIME_NEW, "import time", applied_when="import time\n"):
        done.append("import time")
    if _replace(path, GEN_CACHE_DECL_OLD, GEN_CACHE_DECL_NEW, "_ENGINE_CACHE", applied_when="_ENGINE_CACHE = {}"):
        done.append("_ENGINE_CACHE")
    if _replace(path, GEN_PARSE_DEF_OLD, GEN_PARSE_DEF_NEW, "_parse_args(argv)", applied_when="def _parse_args(argv=None):"):
        done.append("_parse_args(argv)")
    if _replace(path, GEN_PARSE_CALL_OLD, GEN_PARSE_CALL_NEW, "parse_args(argv)", applied_when="parser.parse_args(argv)"):
        done.append("parse_args(argv)")
    if _replace(path, GEN_WAV2VEC_OLD, GEN_WAV2VEC_NEW, "wav2vec eager", applied_when='attn_implementation="eager"'):
        done.append("wav2vec-eager")
    if _replace(path, GEN_INIT_OLD, GEN_INIT_NEW, "pipeline cache", applied_when='_ENGINE_CACHE.get("key") == cache_key'):
        done.append("pipeline-cache")
    if _replace(path, GEN_LOOP_OLD, GEN_LOOP_NEW, "gen_t0", applied_when="    gen_t0 = time.time()\n"):
        done.append("gen_t0")
    if _replace(path, GEN_APPEND_OLD, GEN_APPEND_NEW, "gen_s", applied_when="    gen_s = time.time() - gen_t0\n"):
        done.append("gen_s")
    if _replace(path, GEN_END_OLD, GEN_END_NEW, "last_run", applied_when="_ENGINE_CACHE[\"last_run\"]"):
        done.append("last_run")
    return done


# ── 3. src/audio_analysis/wav2vec2.py ───────────────────────────────
WAV2VEC_ATTR_OLD = "        self.config.output_attentions = True\n"
WAV2VEC_ATTR_NEW = (
    "        if self.config._attn_implementation == \"eager\":\n"
    "            self.config.output_attentions = True\n"
)


def patch_wav2vec2(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    if "if self.config._attn_implementation" in text:
        return 0
    count = text.count(WAV2VEC_ATTR_OLD)
    if count == 0:
        raise SystemExit(f"[patch] output_attentions 대입을 찾지 못했습니다: {path}")
    path.write_text(text.replace(WAV2VEC_ATTR_OLD, WAV2VEC_ATTR_NEW), encoding="utf-8")
    return count


# ── 4. wan/modules/*.py : flash_attention 폴백 ──────────────────────
MULTITALK_IMPORT_OLD = "from .attention import flash_attention, SingleStreamMutiAttention\n"
MULTITALK_IMPORT_NEW = '''from .attention import (
    flash_attention as _flash_attention_impl,
    attention as _sdpa_attention,
    SingleStreamMutiAttention,
    FLASH_ATTN_2_AVAILABLE as _FA2_AVAILABLE,
    FLASH_ATTN_3_AVAILABLE as _FA3_AVAILABLE,
)


def flash_attention(*args, **kwargs):
    """flash_attn 이 설치돼 있으면 official flash_attention, 없으면 torch SDPA 폴백."""
    if _FA2_AVAILABLE or _FA3_AVAILABLE:
        return _flash_attention_impl(*args, **kwargs)
    return _sdpa_attention(*args, **kwargs)


'''

CLIP_IMPORT_OLD = "from .attention import flash_attention\n"
CLIP_IMPORT_NEW = '''from .attention import (
    flash_attention as _flash_attention_impl,
    attention as _sdpa_attention,
    FLASH_ATTN_2_AVAILABLE as _FA2_AVAILABLE,
    FLASH_ATTN_3_AVAILABLE as _FA3_AVAILABLE,
)


def flash_attention(q, k, v, dropout_p=0.0, causal=False, version=None, **kwargs):
    """flash_attn 이 설치돼 있으면 official flash_attention, 없으면 torch SDPA 폴백."""
    if _FA2_AVAILABLE or _FA3_AVAILABLE:
        return _flash_attention_impl(
            q, k, v, dropout_p=dropout_p, causal=causal, version=version, **kwargs
        )
    return _sdpa_attention(q, k, v, dropout_p=dropout_p, causal=causal)


'''


def patch_multitalk_model(path: Path) -> list[str]:
    done = []
    if _replace(path, MULTITALK_IMPORT_OLD, MULTITALK_IMPORT_NEW, "attention import", applied_when="def flash_attention(*args, **kwargs):"):
        done.append("flash_attention-fallback")

    # 1인 모드에서 쓰지 않는 ref 어텐션 맵 계산 생략
    attn_old = '''        # output
        x = x.flatten(2)
        x = self.o(x)
        with torch.no_grad():
            x_ref_attn_map = get_attn_map_with_target(q.type_as(x), k.type_as(x), grid_sizes[0], 
                                                    ref_target_masks=ref_target_masks)

        return x, x_ref_attn_map
'''
    attn_new = '''        # output
        x = x.flatten(2)
        x = self.o(x)
        if ref_target_masks is None:
            # 1인 모드(human_num==1)에서는 SingleStreamMutiAttention 이 x_ref_attn_map 을 쓰지 않는다.
            # 블록마다 (L x N_hN_w) 어텐션 맵을 계산하던 비용을 건너뛴다(클론스튜디오 워커 v2).
            x_ref_attn_map = None
        else:
            with torch.no_grad():
                x_ref_attn_map = get_attn_map_with_target(q.type_as(x), k.type_as(x), grid_sizes[0],
                                                        ref_target_masks=ref_target_masks)

        return x, x_ref_attn_map
'''
    if _replace(path, attn_old, attn_new, "skip ref attn map", applied_when="x_ref_attn_map = None\n        else:"):
        done.append("skip-ref-attn-map")

    block_old = '''        y, x_ref_attn_map = self.self_attn(
            (self.norm1(x).float() * (1 + e[1]) + e[0]).type_as(x), seq_lens, grid_sizes,
            freqs, ref_target_masks=ref_target_masks)
'''
    block_new = '''        y, x_ref_attn_map = self.self_attn(
            (self.norm1(x).float() * (1 + e[1]) + e[0]).type_as(x), seq_lens, grid_sizes,
            freqs, ref_target_masks=(None if human_num == 1 else ref_target_masks))
'''
    if _replace(path, block_old, block_new, "human_num==1 ref_target_masks=None", applied_when="None if human_num == 1 else ref_target_masks"):
        done.append("single-human-mask-skip")
    return done


def patch_attention_import_only(path: Path) -> bool:
    return _replace(path, CLIP_IMPORT_OLD, CLIP_IMPORT_NEW, "attention import", applied_when="def flash_attention(q, k, v, dropout_p=0.0")


def main() -> int:
    repo = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/InfiniteTalk")
    if not (repo / "generate_infinitetalk.py").is_file():
        raise SystemExit(f"[patch] InfiniteTalk 저장소가 아닙니다: {repo}")

    applied: list[str] = []
    if patch_multitalk(repo / "wan" / "multitalk.py"):
        applied.append("multitalk:ArgSpec 제거")
    applied += ["generate:" + x for x in patch_generate(repo / "generate_infinitetalk.py")]
    n = patch_wav2vec2(repo / "src" / "audio_analysis" / "wav2vec2.py")
    if n:
        applied.append(f"wav2vec2:eager 가드 x{n}")
    applied += ["multitalk_model:" + x for x in patch_multitalk_model(repo / "wan" / "modules" / "multitalk_model.py")]
    if patch_attention_import_only(repo / "wan" / "modules" / "clip.py"):
        applied.append("clip:flash_attention 폴백")
    if patch_attention_import_only(repo / "wan" / "modules" / "model.py"):
        applied.append("model:flash_attention 폴백")

    # 빌드 검증: 패치 결과가 실제로 들어갔는지 확인
    checks = {
        "wan/multitalk.py": ("ArgSpec" not in (repo / "wan" / "multitalk.py").read_text(encoding="utf-8")),
        "generate_infinitetalk.py": all(
            s in (repo / "generate_infinitetalk.py").read_text(encoding="utf-8")
            for s in ('_ENGINE_CACHE = {}', 'attn_implementation="eager"', "def _parse_args(argv=None):", '_ENGINE_CACHE["last_run"]')
        ),
        "src/audio_analysis/wav2vec2.py": (repo / "src" / "audio_analysis" / "wav2vec2.py").read_text(encoding="utf-8").count("if self.config._attn_implementation") == 2,
        "wan/modules/multitalk_model.py": all(
            s in (repo / "wan" / "modules" / "multitalk_model.py").read_text(encoding="utf-8")
            for s in ("def flash_attention(*args, **kwargs):", "ref_target_masks=(None if human_num == 1 else ref_target_masks)")
        ),
        "wan/modules/clip.py": "def flash_attention(q, k, v, dropout_p=0.0" in (repo / "wan" / "modules" / "clip.py").read_text(encoding="utf-8"),
        "wan/modules/model.py": "def flash_attention(q, k, v, dropout_p=0.0" in (repo / "wan" / "modules" / "model.py").read_text(encoding="utf-8"),
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f"[patch] 패치 검증 실패: {failed}")

    (repo / MARKER_V2).write_text("clone-infinitetalk-worker v2\n", encoding="utf-8")
    print("[patch] 적용:", ", ".join(applied) if applied else "(이미 적용됨)")
    print("[patch] 검증 통과:", ", ".join(checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
