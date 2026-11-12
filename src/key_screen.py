"""target encoding 키 후보 수만 개를 싸게 평가해, 기준 모델이 놓친 것을 설명하는 키만 fold마다 고른다.

점수: 기준 모델(base 실험)의 OOF 예측 p에 대해 행마다 잔차 g = y − p와 곡률 h = p(1 − p)를 구한다.
키의 수준 l마다 '다른 fold에서 구한 보정' δ_l = Σg / (Σh + λ)를 남은 fold에 적용했을 때 줄어드는 logloss의 2차 근사
Σ(g·δ − h·δ²/2)가 점수다. 부스팅 트리가 리프 값을 정하고 분할 이득을 재는 식과 같고, 그것을 fold 밖에서 잰다.
정보가 없는 키는 δ가 잡음이라 −h·δ²/2 항 때문에 점수가 음수로 나온다.

선별도 타깃을 쓰므로 바깥 fold k의 모델에 넣을 키는 fold k를 뺀 4개 fold 안에서만 평가한다
(4개 중 하나를 남기고 3개로 δ를 구하는 것을 네 번). 그래서 gain_out<k> 열이 fold마다 따로 있다.
기준 모델의 OOF 자체는 fold k 밖 행의 예측을 만들 때 fold k의 타깃을 본 모델에서 나온다. 같은 분할을 두 단계에 쓰는
스태킹과 같은 종류의 약한 누출이고, 따로 막지 않는다.

쌍·삼중 키는 구성 부품(단독, 그리고 삼중이면 안에 든 쌍)의 점수 중 최댓값을 뺀 값으로 고른다. 신호가 있는 부품에
무관한 부품을 곱한 키는 수준만 잘게 쪼개져 점수가 구성 부품보다 낮아지므로 빠진다.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import ROOT
from features import _Parts, screen_candidates, screen_part_names

NOISE_LEVELS = [10, 100, 1000, 10_000, 100_000]


def _score(code, L, g, h, fold, K, lam):
    """키 하나의 (전체 fold 교차 점수, 바깥 fold별 점수 K개)."""
    idx = code * K + fold
    G = np.bincount(idx, weights=g, minlength=L * K).reshape(L, K)
    H = np.bincount(idx, weights=h, minlength=L * K).reshape(L, K)
    Tg, Th = G.sum(1, keepdims=True), H.sum(1, keepdims=True)
    d = (Tg - G) / (Th - H + lam)                      # fold j를 뺀 나머지로 구한 보정을 fold j에 적용
    gain_all = float((G * d - 0.5 * H * d * d).sum())
    out = np.zeros(K)
    for k in range(K):
        Gk, Hk = Tg - G[:, [k]], Th - H[:, [k]]
        d = (Gk - G) / (Hk - H + lam)                  # fold k와 fold j를 모두 뺀 나머지 → fold j
        s = (G * d - 0.5 * H * d * d).sum(0)
        out[k] = s.sum() - s[k]
    return gain_all, out


class KeyScreen:
    def __init__(self, both, ids, y, fold, cfg, exp_dir):
        """cfg: {base: 기준 실험 exp_id, top: fold마다 고를 키 수, lam: 1.0, max_levels: 200000}"""
        self.n, self.K = len(y), int(fold.max()) + 1
        self.top = int(cfg.get("top", 300))
        p = _Parts(both, ids)
        self.parts = {name: p[name] for name in screen_part_names()}
        n_levels = {name: int(a.max()) + 1 for name, a in self.parts.items()}
        self.n_levels = n_levels
        path = exp_dir / "key_screen.csv"
        if path.exists():
            self.table = pd.read_csv(path)
        else:
            self.table = self._run(y, fold, cfg, n_levels)
            self.table.to_csv(path, index=False)
        self._select()

    def code(self, key):
        code = np.zeros(len(next(iter(self.parts.values()))), dtype=np.int64)
        for nm in key:
            code = code * self.n_levels[nm] + self.parts[nm]
        return code

    def _run(self, y, fold, cfg, n_levels):
        lam = float(cfg.get("lam", 1.0))
        base = np.clip(np.load(ROOT / "exp" / cfg["base"] / "oof.npy").astype(np.float64), 1e-6, 1 - 1e-6)
        g, h = y - base, base * (1 - base)
        fold = fold.astype(np.int64)
        n, K = self.n, self.K
        cands = screen_candidates(n_levels, int(cfg.get("max_levels", 200_000)))
        tr = {name: a[:n] for name, a in self.parts.items()}  # int32 뷰. code가 int64라 곱·합은 int64로 계산된다

        def one(key):
            code, L = np.zeros(n, dtype=np.int64), 1
            for nm in key:
                code = code * n_levels[nm] + tr[nm]
                L *= n_levels[nm]
            return (L, *_score(code, L, g, h, fold, K, lam))

        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(one, cands, chunksize=64))
        rng = np.random.default_rng(0)
        noise = [(L, *_score(rng.integers(0, L, n), L, g, h, fold, K, lam)) for L in NOISE_LEVELS for _ in range(4)]
        rows = [dict(key="|".join(k), n_parts=len(k), levels=L, gain_all=ga, **{f"gain_out{i}": v for i, v in enumerate(go)})
                for k, (L, ga, go) in zip(cands, res)]
        rows += [dict(key=f"noise{i}", n_parts=0, levels=L, gain_all=ga, **{f"gain_out{j}": v for j, v in enumerate(go)})
                 for i, (L, ga, go) in enumerate(noise)]
        return pd.DataFrame(rows)

    def _select(self):
        """fold마다: 구성 부품 대비 추가 점수가 난수 키의 최댓값(0 이상)을 넘는 키 중 상위 top개."""
        t = self.table
        real = t[t["n_parts"] > 0].reset_index(drop=True)
        keys = [tuple(k.split("|")) for k in real["key"]]
        pos = {frozenset(k): i for i, k in enumerate(keys)}
        self.selected, self.floor = [], []
        for k in range(self.K):
            score = real[f"gain_out{k}"].to_numpy()
            adj = score.copy()
            for i, key in enumerate(keys):
                if len(key) > 1:
                    subs = [pos[frozenset([a])] for a in key]
                    if len(key) == 3:
                        subs += [pos[q] for q in (frozenset([key[0], key[1]]), frozenset([key[0], key[2]]),
                                                  frozenset([key[1], key[2]])) if q in pos]
                    adj[i] = score[i] - max(0.0, score[subs].max())
            floor = max(0.0, float(t.loc[t["n_parts"] == 0, f"gain_out{k}"].max()))
            order = [i for i in np.argsort(-adj) if adj[i] > floor][: self.top]
            self.selected.append([keys[i] for i in order])
            self.floor.append(floor)
        self.columns = sorted({"ts_" + "__".join(k) for sel in self.selected for k in sel})
        used = {nm for sel in self.selected for k in sel for nm in k}
        self.parts = {nm: a for nm, a in self.parts.items() if nm in used}  # 고른 키에 안 쓰이는 부품은 메모리에서 내린다
