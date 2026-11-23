"""TabR(pytabkit)이 쓰는 faiss의 평면 L2 검색을 torch로 대신한다 (Windows에는 GPU faiss 배포판이 없다).

pytabkit TabR은 `import faiss`, `import faiss.contrib.torch_utils` 뒤 GpuIndexFlatL2(또는 IndexFlatL2)의 reset · add · search만 쓴다.
install()이 이 모듈을 sys.modules의 faiss 자리에 넣는다. 검색은 정확한 L2(근사 아님)이고, 후보를 나눠 거리를 구한 뒤
조각마다 top-n을 이어 붙여 다시 top-n을 고른다. 반환은 faiss와 같은 (제곱 거리, 번호) torch 텐서다.
"""
import sys
import types

import torch

CHUNK = 32768  # 후보 조각 크기. 질의 4096 × 32768 float32 = 0.5GB


class IndexFlatL2:
    def __init__(self, d, *args, **kwargs):
        self.d, self.x, self.xx = d, None, None

    def reset(self):
        self.x, self.xx = None, None

    def add(self, x):
        x = x.detach()
        self.x = x if self.x is None else torch.cat([self.x, x])
        self.xx = (self.x * self.x).sum(1)

    @torch.no_grad()
    def search(self, q, n):
        q = q.detach()
        qq = (q * q).sum(1, keepdim=True)
        best_d = best_i = None
        for s in range(0, len(self.x), CHUNK):
            xs = self.x[s:s + CHUNK]
            d = qq - 2 * q @ xs.T + self.xx[s:s + CHUNK][None]
            dv, di = d.topk(min(n, len(xs)), dim=1, largest=False)
            di = di + s
            if best_d is None:
                best_d, best_i = dv, di
            else:
                cd, ci = torch.cat([best_d, dv], 1), torch.cat([best_i, di], 1)
                best_d, pos = cd.topk(n, dim=1, largest=False)
                best_i = ci.gather(1, pos)
        return best_d, best_i


class GpuIndexFlatL2(IndexFlatL2):
    def __init__(self, res, d, cfg=None):
        super().__init__(d)


class GpuIndexFlatConfig:
    device = 0


class StandardGpuResources:
    pass


def install():
    """sys.modules에 faiss·faiss.contrib·faiss.contrib.torch_utils를 이 구현으로 넣는다. 진짜 faiss가 있으면 건드리지 않는다."""
    try:
        import faiss  # noqa: F401
        return
    except ImportError:
        pass
    mod = types.ModuleType("faiss")
    for name in ("IndexFlatL2", "GpuIndexFlatL2", "GpuIndexFlatConfig", "StandardGpuResources"):
        setattr(mod, name, globals()[name])
    contrib = types.ModuleType("faiss.contrib")
    tu = types.ModuleType("faiss.contrib.torch_utils")
    mod.contrib, contrib.torch_utils = contrib, tu
    sys.modules.update({"faiss": mod, "faiss.contrib": contrib, "faiss.contrib.torch_utils": tu})
