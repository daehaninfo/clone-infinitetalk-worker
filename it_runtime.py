"""In-process InfiniteTalk 실행기 — RunPod 워커 프로세스에 엔진을 상주시킨다(warm cache).

v1 핸들러는 작업마다 `generate_infinitetalk.py` 를 서브프로세스로 띄워 60GB 가중치를
새로 읽었다(콜드 로드 약 6분). v2 는 이 모듈로 같은 프로세스에서
`generate_infinitetalk.generate()` 를 부르고, 패치된 generate_infinitetalk.py 의
모듈 전역 `_ENGINE_CACHE` 가 파이프라인과 wav2vec2 인코더를 워커 프로세스가 살아 있는 동안
유지한다. 같은 워커에 다음 작업이 들어오면 `_ENGINE_CACHE.get("key") == cache_key` 로
가중치 로드를 건너뛴다.

이 파일은 GPU·torch 없이도 import 된다(무거운 모듈은 함수 안에서만 import).
"""

from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any

_MODULE: Any = None


def _load_generate_module(repo_dir: Path) -> Any:
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    repo = str(repo_dir)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    # generate_infinitetalk.py 는 cwd 기준 상대 경로(weights/..., src/...)를 함께 쓴다.
    os.chdir(repo)
    _MODULE = importlib.import_module("generate_infinitetalk")
    return _MODULE


def run_generate_in_process(flags: list[str], *, repo_dir: Path) -> dict[str, Any]:
    """`generate_infinitetalk.py <flags>` 와 같은 작업을 현재 프로세스에서 실행한다.

    돌려주는 값은 generate_infinitetalk.py 가 남긴 `_ENGINE_CACHE["last_run"]`
    (cache_hit · engine_load_s · generate_s · save_s · total_s)과 import/wall 시간이다.
    """

    started = time.time()
    mod = _load_generate_module(repo_dir)
    import_s = time.time() - started
    argv_backup = sys.argv[:]
    try:
        sys.argv = ["generate_infinitetalk.py", *flags]
        args = mod._parse_args()
        mod.generate(args)
    finally:
        sys.argv = argv_backup
    stats = dict((getattr(mod, "_ENGINE_CACHE", None) or {}).get("last_run") or {})
    stats["import_s"] = round(import_s, 2)
    stats["wall_s"] = round(time.time() - started, 2)
    return stats
