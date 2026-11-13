"""KNN 분류. train.py의 fit_predict(kind="knn")가 부른다. cuML이 Windows를 지원하지 않아 torch GPU로 직접 계산한다.

입력: nn.py와 같은 전처리(고유값 많은 수치 → 분위수 정규, 나머지 수치·bool → 표준화)에 범주는 원핫 × cat_weight.
예측: 가까운 k개 학습 행의 is_fraud를 거리 가중(1 / (거리 + eps)) 평균. 학습 fold의 행만 이웃 후보다.
쿼리를 chunk개씩 끊어 (chunk × 학습 행) 거리 행렬을 GPU에서 계산하고 top-k만 남긴다.
"""
import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer, StandardScaler


def _features(X_tr, others, cat_cols, max_u, cat_weight, seed):
    num = [c for c in X_tr.columns if c not in cat_cols]
    wide = [c for c in num if X_tr[c].nunique() > max_u]
    narrow = [c for c in num if c not in wide]
    # 입력이 target encoding 열뿐일 때처럼 한쪽 묶음이 비어 있을 수 있다 (sklearn 변환기는 열 0개를 받지 않는다)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000,
                             random_state=seed).fit(X_tr[wide]) if wide else None
    ss = StandardScaler().fit(X_tr[narrow].astype(np.float32)) if narrow else None

    def enc(X):
        parts = ([qt.transform(X[wide])] if wide else []) + \
                ([ss.transform(X[narrow].astype(np.float32))] if narrow else [])
        for c in cat_cols:
            parts.append(np.eye(len(X_tr[c].cat.categories), dtype=np.float32)[X[c].cat.codes.to_numpy()] * cat_weight)
        return np.hstack(parts).astype(np.float32)

    return enc(X_tr), [enc(X) for X in others]


def fit_predict_knn(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols):
    p = dict(cfg.get("params", {}))
    k, chunk = p.get("k", 200), p.get("chunk", 512)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref, (q_va, q_te) = _features(X_tr, [X_va, X_te], cat_cols, p.get("onehot_max_unique", 30),
                                  p.get("cat_weight", 0.5), seed)
    ref_t = torch.from_numpy(ref).to(dev)
    ref_sq = (ref_t * ref_t).sum(1)
    y_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)

    @torch.no_grad()
    def predict(q):
        out = []
        for i in range(0, len(q), chunk):
            qt = torch.from_numpy(q[i:i + chunk]).to(dev)
            d2 = (qt * qt).sum(1, keepdim=True) - 2 * qt @ ref_t.T + ref_sq  # 제곱 거리
            d2, idx = torch.topk(d2, k, dim=1, largest=False)
            w = 1.0 / (d2.clamp_min(0).sqrt() + 1e-3)
            out.append(((w * y_t[idx]).sum(1) / w.sum(1)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    return predict(q_va), predict(q_te), k, None
