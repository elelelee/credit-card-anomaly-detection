"""fold 규칙을 지키는 클래스 조건부 이웃 거리 피처 (config `class_knn`).

행마다 '가장 가까운 사기 행들까지의 거리'와 '가장 가까운 아무 행들까지의 거리'를 재고 그 비를 준다. 비는 그 행 주변에서
사기 행의 밀도가 전체 밀도보다 얼마나 높은지의 근사다. 수준별 사기율(target encoding)이 축에 나란한 칸으로 공간을 자르는 것과 달리,
여러 수치 피처를 함께 본 거리로 주변을 정한다.

타깃을 쓰므로 `src/target_enc.py`와 같은 fold 규칙을 따른다. 바깥 fold k의 모델을 학습할 때:

- 학습 행(fold j ≠ k): fold k와 자기 fold j를 뺀 3개 fold의 사기 행까지의 거리
- 검증 행(fold k)과 test 행: 같은 3개 fold 조합 4가지(j ≠ k)로 잰 거리의 평균

검증 행에 4개 fold의 사기 행을 쓰면 기준 행이 4/3배라 k번째 이웃 거리가 구조적으로 짧아져 학습 행과 눈금이 달라진다.
그래서 3개 fold 조합의 평균을 쓴다. 기준 집합은 fold 쌍 {k, j}마다 하나라 10개면 된다.

배경 거리(아무 행까지의 거리)는 타깃을 쓰지 않는다. train+test에서 뽑은 서로 겹치지 않는 표본 둘을 두고, 표본 A에 든 행은 B로,
나머지는 A로 잰다(자기 자신까지의 거리 0을 피한다). 표본 크기는 사기 기준 집합과 같게 맞춘다.
"""
import numpy as np
import pandas as pd

from features import BOOL_COLS, CENT2, CONT

SPACES = {
    "all": CONT + ["txn_count_last_24h", "cvv_retry_count", "prior_disputes", "customer_age", "card_age_months"] + BOOL_COLS,
    "risk": ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "velocity_score", "merchant_risk_score",
             "txn_count_last_24h", "cvv_retry_count", "prior_disputes"],
    "cont": CONT,
}


def _topk_dist(Q, R, kmax, chunk=16384):
    """Q의 각 행에서 R의 가장 가까운 kmax개 행까지의 유클리드 거리 (오름차순). torch GPU."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Rt = torch.tensor(R, dtype=torch.float32, device=dev)
    out = np.empty((len(Q), kmax), np.float32)
    for i in range(0, len(Q), chunk):
        d = torch.cdist(torch.tensor(Q[i:i + chunk], dtype=torch.float32, device=dev), Rt)
        out[i:i + chunk] = torch.topk(d, kmax, dim=1, largest=False).values.cpu().numpy()
    return out


class ClassKNN:
    group = "cknn"

    def __init__(self, both, y, fold, ks=(1, 5, 20), seed=0):
        """both: train 행 뒤에 test 행을 붙인 원본 피처. y, fold: train 행의 타깃과 fold 번호."""
        self.n, self.K, self.ks = len(y), int(fold.max()) + 1, [int(k) for k in ks]
        kmax = max(self.ks)
        rows = [np.where(fold == j)[0] for j in range(self.K)]
        self.rows = rows
        test = np.arange(self.n, len(both))
        fraud = [r[y[r] > 0.5] for r in rows]
        n_ref = min(sum(len(fraud[j]) for j in range(self.K) if j not in (a, b))
                    for a in range(self.K) for b in range(a + 1, self.K))
        rng = np.random.default_rng(seed)
        bg = rng.choice(len(both), 2 * n_ref, replace=False)
        in_a = np.zeros(len(both), bool)
        in_a[bg[:n_ref]] = True
        stat = [f"d{k}" for k in self.ks] + ["dmean"] + [f"lr{k}" for k in self.ks if k > 1]
        self.columns = [f"cknn_{sp}_{st}" for sp in SPACES for st in stat]
        # pair[(a, b)]: fold a·b 행과 test 행에서 잰 통계. {"a": (len(fold a), F), "b": ..., "te": (n_test, F)}
        self.pair = {(a, b): {"a": [], "b": [], "te": []} for a in range(self.K) for b in range(a + 1, self.K)}
        for sp, cols in SPACES.items():
            Z = np.stack([self._z(both, c) for c in cols], axis=1).astype(np.float32)
            bgd = np.empty((len(both), kmax), np.float32)      # 배경 거리 (타깃 미사용)
            bgd[~in_a] = _topk_dist(Z[~in_a], Z[bg[:n_ref]], kmax)
            bgd[in_a] = _topk_dist(Z[in_a], Z[bg[n_ref:]], kmax)
            for (a, b), store in self.pair.items():
                ref = np.concatenate([fraud[j] for j in range(self.K) if j not in (a, b)])
                ref = rng.choice(ref, n_ref, replace=False)    # 기준 행 수를 모든 조합에서 같게
                for name, q in (("a", rows[a]), ("b", rows[b]), ("te", test)):
                    d = _topk_dist(Z[q], Z[ref], kmax)
                    f = [np.log(d[:, k - 1] + 1e-3) for k in self.ks] + [np.log(d.mean(1) + 1e-3)]
                    f += [np.log(bgd[q][:, k - 1] + 1e-3) - np.log(d[:, k - 1] + 1e-3) for k in self.ks if k > 1]
                    store[name].append(np.stack(f, axis=1))
            print(f"  class_knn: 공간 {sp} ({len(cols)}차원) · 기준 사기 행 {n_ref} · 조합 {len(self.pair)}개", flush=True)
        for store in self.pair.values():
            for name in store:
                store[name] = np.concatenate(store[name], axis=1).astype(np.float32)

    @staticmethod
    def _z(df, c):
        x = df[c].to_numpy(np.float64)
        x = np.log1p(x) if c in CENT2 else x
        return (x - x.mean()) / x.std()

    def _get(self, k, j, which):
        """fold 쌍 {k, j}를 뺀 기준으로 잰 통계. which: 'k'(fold k 행), 'j'(fold j 행), 'te'."""
        a, b = min(k, j), max(k, j)
        if which == "te":
            return self.pair[(a, b)]["te"]
        target = k if which == "k" else j
        return self.pair[(a, b)]["a" if target == a else "b"]

    def fold_frames(self, k, tr_rows, pos):
        tr = np.empty((len(tr_rows), len(self.columns)), np.float32)
        va, te = 0.0, 0.0
        for j in range(self.K):
            if j != k:
                tr[pos[self.rows[j]]] = self._get(k, j, "j")
                va = va + self._get(k, j, "k")
                te = te + self._get(k, j, "te")
        return [pd.DataFrame(a, columns=self.columns) for a in (tr, va / (self.K - 1), te / (self.K - 1))]
