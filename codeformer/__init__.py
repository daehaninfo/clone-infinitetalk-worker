"""CodeFormer 아키텍처(공식 sczhou/CodeFormer 에서 vendored).

basicsr 레지스트리 의존만 제거하고 신경망 정의는 그대로 둔다.
출처: https://github.com/sczhou/CodeFormer (basicsr/archs/codeformer_arch.py, vqgan_arch.py)
"""

from .codeformer_arch import CodeFormer

__all__ = ["CodeFormer"]
