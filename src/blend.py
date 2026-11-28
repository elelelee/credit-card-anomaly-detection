"""여러 실험의 oof.npy/pred.npy를 결합한다. 재학습은 하지 않는다.

실행: uv run python src/blend.py exp/<exp_id>/config.yaml
config 키: exp_id, pipeline, members(결합할 exp_id 목록), method(rank_mean 기본 | weight_auc | weight_logit | stack_lr | stack_meta | multi_meta),
C(stack_lr 규제. stack_meta의 xgb_resid에서는 출발점 LR 메타의 규제), meta_model(stack_meta 전용: type xgb | xgb_resid | mlp와 params),
metas·member_groups·level3·reuse(multi_meta 전용: 메타마다 멤버 묶음·입력·모델을 정하고 3단계에서 weight_logit 또는 동일 가중 logit 평균으로
합친다. 정의가 같은 메타는 이전 실험 산출물을 재사용한다. multi_meta docstring 참조),
meta_features(stack_lr·stack_meta, src/features.py의 피처 그룹 목록. 값을 원-핫으로 바꿔 멤버 logit 옆에 붙인다),
meta_te(stack_lr·stack_meta, {cols: 원본 컬럼 목록, smooth: 평활 m}. 컬럼 값별 사기율의 logit을 nested OOF로 붙인다),
member_calib(모든 method, fold_rank만 있다. 멤버 OOF를 fold_rank_calibrate로 fold 사이 눈금을 맞춘 뒤 결합한다),
prune(stack_lr 전용, 규칙 dict. 1차 적합의 fold별 멤버 계수로 prune_members가 멤버를 고르고 남은 멤버로 다시 적합한다)
산출물: exp/<exp_id>/{oof.npy, pred.npy, metrics.json}, sub/<exp_id>.csv

모든 멤버가 같은 folds.csv로 학습됐다는 전제다. 그래서 oof.npy의 행 i는 모든 멤버에서 같은 거래다.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RAW, ROOT, load_target, load_test_ids  # noqa: E402
from metric import competition_metric  # noqa: E402


def combine(oofs, preds, y):
    """멤버 예측을 하나로 합친다.

    oofs:  (n_members, n_train) 각 멤버의 OOF 예측 확률 (folds.csv id 순서)
    preds: (n_members, n_test)  각 멤버의 test 예측 확률 (fold 모델 평균)
    y:     (n_train,) 정답. 가중치를 OOF에서 정할 때만 쓴다

    반환: (blend_oof (n_train,), blend_pred (n_test,), info dict)
    info에는 쓴 방법과 가중치를 남긴다. metrics.json에 그대로 기록된다.
    """
    # 동일 가중 rank 평균. 멤버마다 확률 범위(보정 상태)가 달라도 순서만 같은 비중으로 섞인다.
    # 순위를 길이로 나눠 0~1로 맞추고, test는 test 안에서 따로 순위를 매긴다 (AUC는 순서만 본다).
    # y는 쓰지 않는다 — 가중치를 OOF에서 고르지 않으므로 OOF AUC가 부풀려지지 않는다.
    def to_rank(a):
        return np.stack([rankdata(row) / len(row) for row in a])

    weights = np.full(len(oofs), 1.0 / len(oofs))
    blend_oof = weights @ to_rank(oofs)
    blend_pred = weights @ to_rank(preds)
    return blend_oof, blend_pred, {"method": "rank_mean", "weights": weights.round(4).tolist()}


def weight_auc(oofs, preds, y, step=0.05):
    """rank 가중 평균. 가중치는 합이 1인 격자(step 간격)에서 OOF AUC가 가장 높은 조합을 고른다.

    멤버가 2~3개일 때 쓴다(스태킹 3단계). 고른 가중치로 OOF를 다시 매기므로 약간 낙관적이지만 자유도가 1~2라 작다.
    """
    from itertools import product

    def to_rank(a):
        return np.stack([rankdata(row) / len(row) for row in a])

    R, Rt = to_rank(oofs), to_rank(preds)
    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    best = None
    for w in product(grid, repeat=len(oofs) - 1):
        if sum(w) > 1 + 1e-9:
            continue
        w = np.array(list(w) + [1 - sum(w)])
        auc = competition_metric(y, w @ R)
        if best is None or auc > best[0]:
            best = (auc, w)
    w = best[1]
    return w @ R, w @ Rt, {"method": "weight_auc", "step": step, "weights": w.round(4).tolist()}


def weight_logit(oofs, preds, y, fold):
    """가중 평균 결합 (스태킹 3단계용). 멤버 예측 logit의 음이 아닌 가중 평균(합 1) z = Σ wᵢ·logitᵢ에 눈금 a·z + b를 붙인다.

    가중치는 softmax로 두어 음이 아니고 합이 1이며, logloss 최소화로 정한다. fold k의 가중치는 나머지 fold 행으로만 정하므로
    (nested) OOF가 가중치 선택으로 부풀려지지 않는다 — weight_auc는 전체 OOF로 고른 가중치로 같은 OOF를 매긴다.
    test: 전체 OOF 행으로 정한 가중치. AUC는 가중치만으로 정해지고(a > 0), a·b는 확률 눈금(logloss)만 바꾼다.
    """
    from scipy.optimize import minimize

    def logit(a):
        a = np.clip(a, 1e-6, 1 - 1e-6)
        return np.log(a / (1 - a)).T

    Z, Zt = logit(oofs), logit(preds)
    m = Z.shape[1]

    def fit(A, yA):
        def loss(th):  # (손실, 해석적 기울기). 유한 차분은 매 반복 m+2번 전체 행을 다시 계산해 메타가 많으면 느리다
            w = np.exp(th[:m] - th[:m].max())
            w /= w.sum()
            z = A @ w
            s = th[m] * z + th[m + 1]
            r = (1 / (1 + np.exp(-s)) - yA) / len(yA)  # dL/ds
            g_w = th[m] * (A.T @ r)
            g = np.r_[w * (g_w - w @ g_w), r @ z, r.sum()]  # softmax 야코비안: dw/dθ = diag(w) − w wᵀ
            return float(np.mean(np.logaddexp(0, s) - yA * s)), g

        # 종료 기준을 조인다: 기본값(gtol 1e-5)에서는 메타끼리 거의 같을 때 가중치 기울기가 처음부터 그보다 작아
        # 초기값(동일 가중)에서 바로 '수렴'으로 멈춘다 (131에서 18개 모두 1/18로 확인)
        res = minimize(loss, np.r_[np.zeros(m), 1.0, 0.0], method="L-BFGS-B", jac=True,
                       options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10})
        w = np.exp(res.x[:m] - res.x[:m].max())
        return w / w.sum(), res.x[m], res.x[m + 1]

    oof = np.zeros(len(y))
    fold_w = []
    for k in range(int(fold.max()) + 1):
        tr, va = fold != k, fold == k
        w, a, b = fit(Z[tr], y[tr])
        oof[va] = 1 / (1 + np.exp(-(a * (Z[va] @ w) + b)))
        fold_w.append(w.round(4).tolist())
    w, a, b = fit(Z, y)
    pred = 1 / (1 + np.exp(-(a * (Zt @ w) + b)))
    # 진단: test용 가중치 하나를 모든 OOF 행에 고정한 AUC. fold 사이 눈금 어긋남이 없지만 평가 행도 보고 정한 가중치라 낙관적이다
    fixed = competition_metric(y, Z @ w)
    return oof, pred, {"method": "weight_logit", "weights": w.round(4).tolist(), "scale": round(float(a), 4),
                       "intercept": round(float(b), 4), "fold_weights": fold_w, "fixed_weight_oof_auc": round(fixed, 5)}


def logit_mean(oofs, preds, y):
    """동일 가중 logit 평균 (스태킹 3단계용). 정하는 가중치가 없어 OOF가 가중치 선택으로 부풀려지지 않고, 모든 fold에
    같은 결합이 쓰여 fold 사이 점수 눈금이 어긋나지 않는다(weight_logit의 nested 가중치는 fold마다 달라 전체 OOF AUC가 깎인다).
    확률 눈금 a·z + b는 전체 OOF로 정한다 — 모든 행에 같은 증가 변환이라 AUC는 바뀌지 않고 logloss만 맞춘다.
    """
    from sklearn.linear_model import LogisticRegression

    def logit(a):
        a = np.clip(a, 1e-6, 1 - 1e-6)
        return np.log(a / (1 - a)).T

    z, zt = logit(oofs).mean(1), logit(preds).mean(1)
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
    a, b = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    return (1 / (1 + np.exp(-(a * z + b))), 1 / (1 + np.exp(-(a * zt + b))),
            {"method": "logit_mean", "scale": round(a, 4), "intercept": round(b, 4)})


def search_metas(oofs, preds, y, fold, mode, names=None, steps=40, negative=False, space="logit"):
    """메타 조합 탐색 (스태킹 3단계용). 조합의 점수는 '고른 메타 logit의 평균'의 AUC이고, 메타를 다시 학습하지 않는다.

    mode:
    - backward: 전부에서 시작해, 뺐을 때 AUC가 가장 높아지는 메타를 하나씩 뺀다. 지나온 조합 중 AUC가 가장 높은 것(같으면 작은 쪽)
    - forward: 빈 조합에서 시작해, 넣었을 때 AUC가 가장 높아지는 메타를 하나씩 넣는다(중복 없음). 같은 기준으로 고른다
    - caruana: forward와 같되 같은 메타를 여러 번 넣을 수 있다(Caruana 2004 ensemble selection) — 넣은 횟수가 가중치가 된다. 최대 steps번(기본 40)
      negative=True면 걸음마다 '더하기'와 '빼기'를 같이 재서 나은 쪽을 고른다(음수 가중치 허용 힐 클라이밍). 가중치는 (더한 횟수 − 뺀 횟수) / 걸음 수
    - bruteN: 크기 N 이하의 모든 조합을 다 재서 가장 높은 것 (N은 1~4)
    fold k에 쓰는 조합은 나머지 fold 행으로만 고르고(nested) fold k에는 적용만 하므로, OOF가 조합 선택으로 부풀려지지 않는다.
    test에는 전체 행으로 고른 조합을 쓴다. 확률 눈금은 전체 OOF에 맞춘 1차원 LR 하나 — 순위는 바뀌지 않는다.
    space: 후보를 합치는 눈금. logit(기본)은 확률의 logit, rank는 후보마다 행 순위를 (−0.5, 0.5)로 편 값(train은 train 행끼리, test는 test 행끼리 — 라벨을 쓰지 않는다)
    후보가 메타가 아니라 1단계 멤버여도 같다(src/hill.py) — 이 함수는 후보를 다시 학습하지 않는다.
    탐색 중 AUC는 GPU에서 후보 여러 개를 한꺼번에 정렬해 순위 합으로 계산한다(동점 무시, float32). 보고하는 점수는 competition_metric으로 다시 잰다.
    """
    from itertools import combinations
    from sklearn.linear_model import LogisticRegression

    def logit(a):
        a = np.clip(a, 1e-6, 1 - 1e-6)
        return np.log(a / (1 - a)).T

    if space == "rank":
        from scipy.stats import rankdata

        def unit_rank(a):
            a = np.asarray(a)
            return ((rankdata(a, axis=1) - 0.5) / a.shape[1] - 0.5).T

        Z, Zt = unit_rank(oofs), unit_rank(preds)
    elif space == "logit":
        Z, Zt = logit(oofs), logit(preds)
    else:
        raise ValueError(f"알 수 없는 space: {space}")
    m = Z.shape[1]
    names = list(names or range(m))

    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def search(rows):
        A = torch.from_numpy(Z[rows].astype(np.float32)).to(dev)
        pos = torch.from_numpy(y[rows] == 1).to(dev)
        n1 = int(pos.sum())
        n0 = len(pos) - n1
        rank = torch.arange(1, len(pos) + 1, device=dev, dtype=torch.float64)

        def aucs(C, bs=16):  # C: (행, 후보) 점수 → 후보마다 AUC. 양성 행의 순위 합으로 계산한다
            out = []
            for i in range(0, C.shape[1], bs):
                order = torch.argsort(C[:, i:i + bs], dim=0)
                out.append(((pos[order] * rank[:, None]).sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0))
            return torch.cat(out).cpu().numpy()

        path = []  # (AUC, 가중치로 쓸 메타 번호 목록)
        if mode == "backward":
            S, tot = list(range(m)), A.sum(1)
            path.append((float(aucs(tot[:, None])[0]), list(S)))
            while len(S) > 1:
                a = aucs(tot[:, None] - A[:, S])
                j = S[int(a.argmax())]
                S.remove(j)
                tot = tot - A[:, j]
                path.append((float(a.max()), list(S)))
        elif mode in ("forward", "caruana"):
            S, tot = [], torch.zeros(len(pos), device=dev)
            for _ in range(steps if mode == "caruana" else m):
                cand = list(range(m)) if mode == "caruana" else [j for j in range(m) if j not in S]
                a = aucs(tot[:, None] + A[:, cand])
                j, sg, top = cand[int(a.argmax())], 1, float(a.max())
                if negative and mode == "caruana" and S:  # 빼는 쪽도 잰다. 번호는 −(j + 1)로 적는다
                    a2 = aucs(tot[:, None] - A[:, cand])
                    if float(a2.max()) > top:
                        j, sg, top = cand[int(a2.argmax())], -1, float(a2.max())
                S.append(j if sg > 0 else -(j + 1))
                tot = tot + sg * A[:, j]
                path.append((top, list(S)))
        elif mode.startswith("brute"):
            for r in range(1, int(mode[5:]) + 1):
                combos = list(combinations(range(m), r))
                for i in range(0, len(combos), 16):
                    part = combos[i:i + 16]
                    a = aucs(A[:, torch.tensor(part, device=dev)].sum(2))
                    path += [(float(x), list(c)) for x, c in zip(a, part)]
        else:
            raise ValueError(f"알 수 없는 탐색 mode: {mode}")
        del A
        best = max(a for a, _ in path)
        a, S = min(((a, S) for a, S in path if a >= best - 1e-9), key=lambda t: len(t[1]))
        S = np.asarray(S)
        w = (np.bincount(S[S >= 0], minlength=m) - np.bincount(-S[S < 0] - 1, minlength=m)) / len(S)
        return w, round(float(a), 5), len(path)

    z = np.zeros(len(y))
    fold_w, fold_sel = [], []
    for k in range(int(fold.max()) + 1):
        tr, va = fold != k, fold == k
        w, s, n_eval = search(tr)
        z[va] = Z[va] @ w
        fold_w.append(w)
        fold_sel.append({"train_auc": s, "metas": {names[j]: round(float(w[j]), 3) for j in np.flatnonzero(w)}})
    w, s, n_eval = search(np.ones(len(y), bool))
    # 확률 눈금은 전체 OOF 행에 하나만 맞춘다(logit_mean과 같다). 모든 행에 같은 증가 변환이라 AUC를 바꾸지 않는다.
    # fold마다 따로 맞추면 같은 조합이어도 fold 사이 눈금이 조금씩 어긋나 전체 OOF AUC가 깎인다(메타 하나만 고른 경우에도 −0.00008)
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
    a, b = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    oof = 1 / (1 + np.exp(-(a * z + b)))
    pred = 1 / (1 + np.exp(-(a * (Zt @ w) + b)))
    kept = np.sum([fw != 0 for fw in fold_w], axis=0)
    info = {"method": f"search_{mode}", "evaluated_per_fit": n_eval,
            "selected": {names[j]: round(float(w[j]), 3) for j in np.flatnonzero(w)}, "selected_auc_all_rows": s,
            "fold_selected": fold_sel, "kept_folds": {names[j]: int(kept[j]) for j in range(m)}}
    return oof, pred, info


def meta_onehot(groups):
    """메타 모델에 붙일 피처. 그룹 피처 값을 원-핫으로 바꿔 (train, test, 열 이름)을 돌려준다. 타깃은 보지 않는다."""
    from data import load_features
    from features import GROUPS

    X, _, _, X_te, cat_cols = load_features("train")
    both = pd.concat([X, X_te], ignore_index=True)
    del X, X_te
    F = pd.concat([GROUPS[g](both, cat_cols)[0] for g in groups], axis=1).astype(np.int64)
    del both
    D = pd.get_dummies(F, columns=list(F.columns), dtype=np.float64)  # train+test 합집합 수준으로 열을 맞춘다
    n = len(load_target()[0])
    return D.iloc[:n].to_numpy(), D.iloc[n:].to_numpy(), list(D.columns)


def lm_col_features(exp_id):
    """target-first LM(src/lm.py) 실험의 열별 로그 가능도비를 메타 입력으로 (train, test, 열 이름).

    lpcol_valid_f{k}.npy([행, 순서, 라벨, 열])에서 열마다 log p(값 | True) − log p(값 | False)를 순서 평균한다.
    train 행은 자기 fold를 뺀 모델의 값(OOF), test는 fold 모델 다섯의 평균이다. 행 합이 그 LM의 log-odds(순서 평균판)다.
    열마다 train 평균·표준편차로 표준화한다(라벨 미사용). 메타가 LM의 열별 증거를 다시 가중할 수 있게 한다.
    """
    d = ROOT / "exp" / exp_id
    y, fold = load_target()
    K = int(fold.max()) + 1
    cols = [c for c in pd.read_csv(RAW / "train.csv", nrows=0).columns if c not in ("id", "is_fraud")]
    A, T = np.zeros((len(y), len(cols))), None
    for k in range(K):
        v = np.load(d / f"lpcol_valid_f{k}.npy", mmap_mode="r")
        A[fold == k] = (v[:, :, 1, :].astype(np.float64) - v[:, :, 0, :]).mean(1)
        t = np.load(d / f"lpcol_test_f{k}.npy", mmap_mode="r")
        tk = (t[:, :, 1, :].astype(np.float64) - t[:, :, 0, :]).mean(1)
        T = tk / K if T is None else T + tk / K
    mu, sd = A.mean(0), A.std(0) + 1e-12
    return (A - mu) / sd, (T - mu) / sd, [f"lmcol_{c}" for c in cols]


class MetaTE:
    """메타 LR용 nested OOF target encoding. 값별 사기율을 (합 + m·prior) / (개수 + m)로 평활하고 logit으로 준다.

    메타 fold k: 학습 행(fold j ≠ k)은 fold j와 k를 뺀 3개 fold, 검증 행은 fold k를 뺀 4개 fold로 계산한다.
    test용 최종 모델: 학습 행은 자기 fold를 뺀 4개 fold(보통의 OOF), test 행은 train 전체로 계산한다.
    어느 행도 자기 타깃이나 자기가 검증받는 fold의 타깃이 들어간 값을 받지 않는다.
    """

    def __init__(self, cols, y, fold, smooth):
        from data import load_features

        X, _, _, X_te, cat_cols = load_features("train")
        both = pd.concat([X, X_te], ignore_index=True)
        del X, X_te
        self.cols, self.m, self.n, self.K = list(cols), float(smooth), len(y), int(fold.max()) + 1
        self.fold_id = fold
        self.rows = [np.where(fold == j)[0] for j in range(self.K)]
        yf = y.astype(np.float64)
        self.ysum = np.array([yf[r].sum() for r in self.rows])
        self.ycnt = np.array([len(r) for r in self.rows], dtype=np.float64)
        self.codes, self.S, self.N = [], [], []
        for c in self.cols:
            v = both[c].cat.codes.to_numpy() if c in cat_cols else np.round(both[c].to_numpy(np.float64) * 100)
            code = np.unique(v, return_inverse=True)[1]
            L = int(code.max()) + 1
            self.codes.append(code)
            self.S.append(np.stack([np.bincount(code[r], weights=yf[r], minlength=L) for r in self.rows]))
            self.N.append(np.stack([np.bincount(code[r], minlength=L) for r in self.rows]).astype(np.float64))

    def _table(self, i, drop):
        """fold 집합 drop을 뺀 행으로 만든 컬럼 i의 값별 logit 사기율 표."""
        keep = [j for j in range(self.K) if j not in drop]
        S, N = self.S[i][keep].sum(0), self.N[i][keep].sum(0)
        prior = self.ysum[keep].sum() / self.ycnt[keep].sum()
        p = (S + self.m * prior) / (N + self.m)
        return np.log(p / (1 - p))

    def fold(self, k):
        """메타 fold k의 (학습 행, 검증 행) 피처. 학습 행 순서는 np.where(fold != k)와 같다."""
        tr = np.where(self.fold_id != k)[0]
        pos = np.empty(self.n, dtype=np.int64)
        pos[tr] = np.arange(len(tr))
        a = np.empty((len(tr), len(self.cols)))
        b = np.empty((len(self.rows[k]), len(self.cols)))
        for i, code in enumerate(self.codes):
            b[:, i] = self._table(i, {k})[code[self.rows[k]]]
            for j in range(self.K):
                if j != k:
                    a[pos[self.rows[j]], i] = self._table(i, {j, k})[code[self.rows[j]]]
        return a, b

    def full(self):
        """test용 최종 모델의 (train 전체 행, test 행) 피처."""
        a = np.empty((self.n, len(self.cols)))
        t = np.empty((len(self.codes[0]) - self.n, len(self.cols)))
        for i, code in enumerate(self.codes):
            for j in range(self.K):
                a[self.rows[j], i] = self._table(i, {j})[code[self.rows[j]]]
            t[:, i] = self._table(i, set())[code[self.n:]]
        return a, t


def fold_rank_calibrate(oofs, fold):
    """멤버 OOF의 fold 사이 눈금을 맞춘다 (config member_calib: fold_rank). 라벨을 보지 않는다.

    멤버 하나의 OOF는 fold 모델 5개가 나눠서 낸 값이라, 같은 순위의 행이라도 fold마다 확률이 조금 다르다.
    fold마다 값을 정렬해 같은 분위 위치끼리 평균한 것을 공유 격자로 두고, 각 행의 값을 자기 fold 안 순위에 해당하는
    격자 값으로 바꾼다. fold 안의 순서는 그대로라 fold별 AUC는 같고, fold를 합친 순서와 메타가 보는 입력 눈금만 바뀐다.
    동점은 평균 순위를 써서 같은 값을 받는다. test 예측(fold 모델 평균)은 건드리지 않는다.
    """
    rows = [np.where(fold == k)[0] for k in range(int(fold.max()) + 1)]
    u = (np.arange(min(len(r) for r in rows)) + 0.5) / min(len(r) for r in rows)
    out = np.empty_like(oofs)
    for i, o in enumerate(oofs):
        grid = np.mean([np.interp(u, (np.arange(len(r)) + 0.5) / len(r), np.sort(o[r])) for r in rows], axis=0)
        for r in rows:
            out[i, r] = np.interp((rankdata(o[r]) - 0.5) / len(r), u, grid)
    return out


def member_inputs(oofs, preds, transform="logit"):
    """멤버 예측 → 메타 입력 (n, n_members). transform:
    - logit(기본): 확률의 logit. 꼬리가 길다 — p 1e-5와 1e-3의 차이가 p 0.3과 0.6의 차이보다 크게 들어간다
    - normal_rank: 멤버마다 OOF 순위를 표준 정규 분위수로 바꾼 값(test는 OOF 분포에서의 위치). 라벨을 보지 않는 변환이고,
      양 끝 꼬리가 눌려 높은 점수 구간 안의 순서가 logit보다 크게 들어간다. 멤버 사이 눈금도 같아진다
    - rank_logit: normal_rank와 같은 순위 u에 분위수 함수만 logit(u)로 바꾼 값(표준 로지스틱 분위수). 멤버 사이 눈금은
      normal_rank처럼 같아지고, 꼬리 길이는 logit 쪽이다(양 끝 ±log 2n, OOF 70만 행에서 ±14.2. normal_rank는 ±4.8).
      확률 0 같은 큰 동점 묶음은 평균 순위 하나를 받아 logit의 clip 값(−13.8)이 아니라 묶음 크기만큼 안쪽에 놓인다
    - logit_clip15: logit과 같고 자르는 값만 1e-6 → 1e-15(logit ±34.5). 1e-6 아래 예측이 −13.8 한 값으로 묶여 순서를 잃는 것을
      막는다. 멤버 예측은 float32로 저장돼 있어 위쪽은 1 − 6e-8에서 막힌다(아래쪽 1e-15는 그대로 표현된다)
    """
    if transform in ("logit", "logit_clip15"):
        eps = 1e-6 if transform == "logit" else 1e-15

        def logit(a):  # 제자리 연산으로 임시 사본을 줄인다 (값은 np.log(a / (1 - a))와 같다)
            a = np.clip(a, eps, 1 - eps)
            np.divide(a, 1 - a, out=a)
            return np.log(a, out=a).T

        return logit(oofs), logit(preds)
    if transform in ("normal_rank", "rank_logit"):
        # u: OOF 순위 (r − 0.5)/n, 동점은 평균 순위. test는 OOF 분포 안의 위치(같은 값이면 그 동점 묶음의 평균 순위와 같다)
        n = oofs.shape[1]
        U = (rankdata(oofs, axis=1) - 0.5) / n
        srt = np.sort(oofs, axis=1)
        Ut = np.stack([(np.searchsorted(s, p, side="left") + np.searchsorted(s, p, side="right")) / 2 for s, p in zip(srt, preds)])
        Ut = np.clip(Ut, 0.5, n - 0.5) / n
        if transform == "normal_rank":
            from scipy.stats import norm

            return norm.ppf(U).T, norm.ppf(Ut).T
        return np.log(U / (1 - U)).T, np.log(Ut / (1 - Ut)).T
    raise ValueError(f"transform은 logit, logit_clip15, normal_rank, rank_logit 중 하나: {transform}")


def _fit_lr_fold(Z, y, fold, k, te_ab, C, lr_kwargs):
    """메타 fold k 하나: fold k를 뺀 행으로 LR을 맞춰 fold k를 예측한다 → (fold k 예측, 계수).
    stack_lr이 차례로, 또는 n_jobs > 1이면 별도 프로세스에서 부른다."""
    from sklearn.linear_model import LogisticRegression

    tr, va = fold != k, fold == k
    Ztr, Zva = Z[tr], Z[va]
    if te_ab is not None:
        Ztr, Zva = np.hstack([Ztr, te_ab[0]]), np.hstack([Zva, te_ab[1]])
    lr = LogisticRegression(C=C, max_iter=1000, **(lr_kwargs or {})).fit(Ztr, y[tr])
    return lr.predict_proba(Zva)[:, 1], lr.coef_[0].round(4).tolist()


def fold_jobs(n_jobs, n_rows, n_cols, liblinear, K):
    """메타 fold를 몇 개 동시에 맞출지: 요청 수를 RAM으로 깎는다 (작업자들이 물리 RAM 안에 들어가는 만큼).
    작업자 하나의 메모리(학습 행 × 열 원소당): 학습 행 사본 8 + te 열을 붙인 사본 8 + 넘겨받은 Z의 memmap 약 10
    + liblinear 내부 구조 16 바이트. 우리 멤버만의 풀(70만 행 × 123열, liblinear)에서 잰 작업자 peak 2.98GB
    = 원소당 46바이트였다(2026-11-22). lbfgs는 내부 구조가 없어 32바이트로 잡는다(재지 않음, 넉넉하게).
    다른 프로그램이 쓰는 메모리는 밀려날 수 있다고 보고 전체 RAM의 90%에서 이 프로세스가 이미 쓰는 양을 뺀다."""
    if n_jobs <= 1:
        return 1
    import psutil

    per_fit = n_rows * (K - 1) / K * n_cols * (48 if liblinear else 32)
    room = 0.9 * psutil.virtual_memory().total - psutil.Process().memory_info().rss
    return int(max(1, min(n_jobs, K, room // per_fit)))


class MetaAborted(Exception):
    """fold_gate: 기준보다 안 오른 메타 fold가 허용 수를 넘어 메타 학습을 중간에 그만둔다."""


def gate_check(fold_gate, state, k, y_va, p_va):
    """fold_gate {ref: 기준 메타의 fold별 AUC, max_not_up}: fold k의 AUC가 기준 이하면 센다. 허용 수를 넘으면 MetaAborted."""
    if fold_gate is None:
        return
    a = competition_metric(y_va, p_va)
    if a <= fold_gate["ref"][k]:
        state.append(k)
        if len(state) > int(fold_gate.get("max_not_up", 1)):
            raise MetaAborted(f"fold {state}가 기준보다 오르지 않았다 (fold {k}: {a:.6f} ≤ {fold_gate['ref'][k]:.6f})")


def stack_lr(oofs, preds, y, fold, C=1.0, extra=None, te=None, lr_kwargs=None, transform="logit", n_jobs=1, fold_gate=None):
    """로지스틱 회귀 스태킹. 입력은 멤버 확률의 logit(transform으로 바꿀 수 있음), 출력은 메타 모델의 확률.

    2단계 OOF: fold k의 메타 예측은 fold k를 뺀 행의 멤버 OOF로 학습한 LR이 낸다.
    test: OOF 전체로 학습한 LR에 멤버 test 예측을 넣는다.
    주의: fold k 밖의 멤버 OOF를 만든 1단계 모델은 fold k 행으로 학습했다. 같은 분할을 두 단계에 쓰는
    표준 방식이고, 메타 모델 파라미터가 (멤버 수 + 1)개뿐이라 이 누출은 무시할 수준이다.
    extra: (train 배열, test 배열, 열 이름) — 멤버 logit 옆에 붙일 메타 피처(meta_onehot). 없으면 None
    n_jobs: fold별 fit을 동시에 돌릴 최대 수(남은 RAM으로 깎는다, fold_jobs). 스레드가 아니라 프로세스로 나눈다 —
      sklearn의 liblinear는 프로세스 전역 난수기(newrand.h mt_rand)를 쓰므로 한 프로세스 안에서 동시에 맞추면
      random_state를 줘도 결과가 달라진다. 프로세스마다 난수기가 따로라 차례로 돌린 결과와 같다
    """
    from sklearn.linear_model import LogisticRegression

    Z, Zt = member_inputs(oofs, preds, transform)
    n_members = Z.shape[1]
    n_base = n_members + (extra[0].shape[1] if extra is not None else 0)  # 멤버 logit + extra. te 열은 그 뒤에 fold마다 붙는다
    n_te = len(te.cols) if te is not None else 0
    K = int(fold.max()) + 1
    liblinear = (lr_kwargs or {}).get("solver") == "liblinear"
    jobs = 1 if fold_gate is not None else fold_jobs(n_jobs, len(y), n_base + n_te, liblinear, K)  # 중간 판정은 fold를 차례로 맞출 때만 한다
    not_up = []
    if jobs == 1:
        # 순차 경로: 멤버 logit·extra·te 칸을 한 배열에 한 번만 잡고, te 칸은 fold마다 덮어쓴다.
        # 행·열 순서와 값이 아래 병렬 경로(hstack)와 같아 결과가 같다. 넓은 풀(325개)에서 hstack 사본 둘이 RAM을 넘겼다
        A = np.empty((len(y), n_base + n_te))
        At = np.empty((Zt.shape[0], n_base + n_te))
        A[:, :n_members], At[:, :n_members] = Z, Zt
        del Z, Zt
        if extra is not None:
            A[:, n_members:n_base], At[:, n_members:n_base] = extra[0], extra[1]
        oof = np.zeros(len(y))
        fold_coef = []
        for k in range(K):
            tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
            if te is not None:
                a, b = te.fold(k)
                A[tr, n_base:], A[va, n_base:] = a, b
            Atr = A[tr]
            lr = LogisticRegression(C=C, max_iter=1000, **(lr_kwargs or {})).fit(Atr, y[tr])
            del Atr
            oof[va] = lr.predict_proba(A[va])[:, 1]
            fold_coef.append(lr.coef_[0].round(4).tolist())
            gate_check(fold_gate, not_up, k, y[va], oof[va])
        if te is not None:
            a, t = te.full()
            A[:, n_base:], At[:, n_base:] = a, t
        lr = LogisticRegression(C=C, max_iter=1000, **(lr_kwargs or {})).fit(A, y)
        pred = lr.predict_proba(At)[:, 1]
        return oof, pred, _lr_info(lr, transform, C, n_members, n_base, fold_coef, extra, te, jobs)
    if extra is not None:
        Z, Zt = np.hstack([Z, extra[0]]), np.hstack([Zt, extra[1]])
    tasks = ((Z, y, fold, k, te.fold(k) if te is not None else None, C, lr_kwargs) for k in range(K))
    from joblib import Parallel, delayed

    # 큰 배열을 프로세스에 넘길 memmap 폴더. 기본(%TEMP%)은 사용자 이름이 한글이라 loky가 ascii로 못 적어 죽는다
    tmp = Path(os.environ.get("JOBLIB_TEMP_FOLDER", "D:/tmp/joblib"))
    tmp.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=jobs, backend="loky", temp_folder=str(tmp))(delayed(_fit_lr_fold)(*t) for t in tasks)
    oof = np.zeros(len(y))
    fold_coef = []
    for k, (p, c) in enumerate(res):
        oof[fold == k] = p
        fold_coef.append(c)
    if te is not None:
        a, t = te.full()
        Z, Zt = np.hstack([Z, a]), np.hstack([Zt, t])
    lr = LogisticRegression(C=C, max_iter=1000, **(lr_kwargs or {})).fit(Z, y)
    pred = lr.predict_proba(Zt)[:, 1]
    return oof, pred, _lr_info(lr, transform, C, n_members, n_base, fold_coef, extra, te, jobs)


def _lr_info(lr, transform, C, n_members, n_base, fold_coef, extra, te, jobs):
    """stack_lr의 기록용 계수 정리 (멤버·extra·te 열의 전체 행 계수와 fold별 계수)."""
    coef = lr.coef_[0]
    member_coef = coef[:n_members]
    info = {"method": "stack_lr", "input": transform, "C": C,
            "coef": member_coef.round(4).tolist(), "intercept": round(float(lr.intercept_[0]), 4),
            "coef_share": (member_coef / member_coef.sum()).round(4).tolist(),
            "fold_coef": [c[:n_members] for c in fold_coef]}
    if jobs > 1:
        info["fold_jobs"] = jobs
    if extra is not None:
        info["meta_feature_coef"] = dict(zip(extra[2], coef[n_members:].round(4).tolist()))
        info["meta_feature_fold_coef"] = {name: [c[n_members + i] for c in fold_coef]
                                          for i, name in enumerate(extra[2])}
    if te is not None:
        info["meta_te"] = {"smooth": te.m,
                           "coef": dict(zip(te.cols, coef[n_base:].round(4).tolist())),
                           "fold_coef": {c: [fc[n_base + i] for fc in fold_coef] for i, c in enumerate(te.cols)}}
    return info


def stack_meta(oofs, preds, y, fold, meta, C=1.0, extra=None, te=None, member_names=None, lr_skip_extra=(), fold_gate=None):
    """비선형·혼합 메타 모델. 입력은 stack_lr과 같다: 멤버 logit + extra(meta_onehot) + 메타 fold마다 nested te(MetaTE).

    meta: config의 meta_model dict. type:
    - xgb: XGBoost 메타 (GPU). params.max_depth로 상호작용 차수를 정한다(1이면 입력마다 계단 함수의 합, 상호작용 없음)
    - lgbm: LightGBM 메타 (CPU). 잎 우선 성장이라 params.num_leaves로 크기를 정한다
    - cat: CatBoost 메타 (GPU). 같은 깊이의 노드가 같은 분할을 쓰는 대칭 트리
    - xgb_resid: stack_lr과 같은 LR 메타(C)의 logit을 base_margin으로 두고 XGBoost가 그 위의 보정만 배운다.
      raw: true인 메타는 lr_start_raw: false를 적어 출발점 LR에서 원본 피처를 뺀다(새 실험은 이렇게 쓴다)
    - mlp: torch MLP 메타 (GPU). 입력은 메타 학습 행 기준으로 표준화. seeds 개수만큼 학습해 확률을 평균한다
    - rank_lr: 선형 메타를 logloss 대신 쌍 순위 손실로 학습한다 — 양성 하나마다 음성 pairs_per_pos개를 뽑아
      softplus(−(sᵢ − sⱼ))의 평균 + l2·‖w‖²/2를 GPU L-BFGS로 푼다(입력은 학습 행 기준 표준화, 절편 없음).
      AUC의 대리 손실이라 순서가 뒤집힌 쌍에만 기울기가 크다 — LR은 이미 맞힌 쉬운 음성 수십만 행의 확률도 맞추느라 계수를 쓴다.
      점수는 학습 행 1차원 LR로 확률로 바꾼다(순위 불변)
    xgb·xgb_resid의 params.monotone_members: true면 멤버 입력 열에 증가 제약(+1)을 건다 — 어느 행에서든 멤버 점수가 오르면
    메타 점수가 내려가지 않는다. 원본 피처·자릿수·TE 열은 제약 없이 '어디서 어느 멤버를 믿을지'를 나눈다.
    meta.transform: 멤버 입력 변환(member_inputs, 기본 logit).
    early stopping(XGBoost 반복 수, MLP epoch)은 메타 학습 행의 holdout(기본 10%, 층화)으로 정하고 검증 fold는 보지 않는다.
    stack_lr도 검증 fold를 보지 않으므로 두 메타의 OOF가 같은 조건이다. test: 전체 행(te.full)으로 fold별 best의 중앙값만큼 다시 학습
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    kind, p = meta["type"], dict(meta.get("params", {}))
    seed, hold, es = int(meta.get("seed", 42)), float(meta.get("holdout", 0.1)), int(meta.get("early_stopping_rounds", 200))

    Z, Zt = member_inputs(oofs, preds, meta.get("transform", "logit"))
    n_mem = Z.shape[1]
    names = [f"m:{n}" for n in (member_names or range(Z.shape[1]))]
    if extra is not None:
        Z, Zt = np.hstack([Z, extra[0]]), np.hstack([Zt, extra[1]])
        names += [f"d_{c}" for c in extra[2]]
    if te is not None:
        names += [f"t_{c}" for c in te.cols]

    # xgb_resid의 출발점 LR이 쓰는 열. meta.lr_members(exp_id 목록)가 있으면 그 멤버 logit + extra + te만 쓰고,
    # 나머지 멤버 logit은 보정 트리만 받는다 — 선형 결합으로는 못 쓰는 멤버 신호를 따로 재는 용도
    # lr_skip_extra(extra 안의 열 번호)는 출발점 LR에서 뺀다. 원본 피처(meta_raw)는 눈금이 제각각이고 범주가 정수 코드라
    # 트리 전용이다 — LR에 넣으면 lbfgs가 1000번을 다 돌고도 수렴하지 못해 fold마다 2분 넘게 걸린다.
    # multi_meta는 메타 model에 lr_start_raw: false가 있을 때만 뺀다(없으면 이전 기록과 같은 동작 — 재현용)
    lr_cols = np.arange(Z.shape[1] + (len(te.cols) if te is not None else 0))
    if len(lr_skip_extra):
        lr_cols = np.setdiff1d(lr_cols, n_mem + np.asarray(lr_skip_extra))
    if meta.get("lr_members"):
        drop = {i for i, n in enumerate(member_names) if n not in set(meta["lr_members"])}
        lr_cols = np.array([i for i in lr_cols if i not in drop])

    def lr_margin(A, yA, others):  # stack_lr과 같은 LR 메타의 logit (xgb_resid의 출발점)
        lr = LogisticRegression(C=C, max_iter=1000).fit(A[:, lr_cols], yA)
        return [lr.decision_function(B[:, lr_cols]) for B in [A] + others]

    def fit_xgb(A, yA, mA, others, m_others, n_iter=None):
        import xgboost as xgb

        prm = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device="cuda", seed=seed,
                   eta=p.get("learning_rate", 0.03), max_depth=p.get("max_depth", 3),
                   min_child_weight=p.get("min_child_weight", 50), subsample=p.get("subsample", 0.8),
                   colsample_bytree=p.get("colsample_bytree", 0.8), reg_lambda=p.get("reg_lambda", 1.0))
        if p.get("monotone_members"):  # 열 순서: 멤버 n_mem개 → extra → te
            prm["monotone_constraints"] = "(" + ",".join(["1"] * n_mem + ["0"] * (A.shape[1] - n_mem)) + ")"

        def dm(X, yy=None, mm=None):
            return xgb.DMatrix(X, label=yy, base_margin=mm)

        if n_iter is None:
            i_fit, i_hold = train_test_split(np.arange(len(A)), test_size=hold, stratify=yA, random_state=seed)
            sel = (lambda a, i: None if a is None else a[i])
            bst = xgb.train(prm, dm(A[i_fit], yA[i_fit], sel(mA, i_fit)), num_boost_round=20000,
                            evals=[(dm(A[i_hold], yA[i_hold], sel(mA, i_hold)), "hold")],
                            early_stopping_rounds=es, verbose_eval=False)
            n_iter = bst.best_iteration + 1
        else:
            bst = xgb.train(prm, dm(A, yA, mA), num_boost_round=n_iter)
        out = [bst.predict(dm(B, mm=mb), iteration_range=(0, n_iter)) for B, mb in zip(others, m_others)]
        gain = bst.get_score(importance_type="total_gain")
        return out, n_iter, {names[int(k[1:])]: v for k, v in gain.items()}

    def fit_lgbm(A, yA, others, n_iter=None):
        import lightgbm as lgb

        prm = dict(objective="binary", learning_rate=p.get("learning_rate", 0.03), num_leaves=p.get("num_leaves", 8),
                   min_child_samples=p.get("min_child_samples", 200), bagging_fraction=p.get("subsample", 0.8),
                   bagging_freq=1, feature_fraction=p.get("colsample_bytree", 0.8), lambda_l2=p.get("reg_lambda", 1.0),
                   seed=seed, verbose=-1)
        if n_iter is None:
            i_fit, i_hold = train_test_split(np.arange(len(A)), test_size=hold, stratify=yA, random_state=seed)
            d_fit = lgb.Dataset(A[i_fit], yA[i_fit])
            bst = lgb.train(prm, d_fit, num_boost_round=20000, valid_sets=[lgb.Dataset(A[i_hold], yA[i_hold], reference=d_fit)],
                            callbacks=[lgb.early_stopping(es, verbose=False)])
            n_iter = bst.best_iteration
        else:
            bst = lgb.train(prm, lgb.Dataset(A, yA), num_boost_round=n_iter)
        gain = {n: float(g) for n, g in zip(names, bst.feature_importance("gain")) if g > 0}
        return [bst.predict(B, num_iteration=n_iter) for B in others], n_iter, gain

    def fit_cat(A, yA, others, n_iter=None):
        from catboost import CatBoostClassifier

        kw = dict(learning_rate=p.get("learning_rate", 0.05), depth=p.get("max_depth", 4), l2_leaf_reg=p.get("reg_lambda", 3.0),
                  loss_function="Logloss", task_type="GPU", random_seed=seed, verbose=0)
        if n_iter is None:
            i_fit, i_hold = train_test_split(np.arange(len(A)), test_size=hold, stratify=yA, random_state=seed)
            m = CatBoostClassifier(iterations=20000, od_type="Iter", od_wait=es, use_best_model=True, **kw)
            m.fit(A[i_fit], yA[i_fit], eval_set=(A[i_hold], yA[i_hold]))
            n_iter = m.get_best_iteration() + 1
        else:
            m = CatBoostClassifier(iterations=n_iter, **kw).fit(A, yA)
        gain = {n: float(g) for n, g in zip(names, m.get_feature_importance()) if g > 0}
        return [m.predict_proba(B)[:, 1] for B in others], n_iter, gain

    def fit_mlp(A, yA, others, n_ep=None, s=0):
        import torch

        dev = torch.device("cuda")
        torch.manual_seed(seed + s)
        mu, sd = A.mean(0), A.std(0) + 1e-6
        T = (lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev))
        h, drop = p.get("hidden", [64, 32]), p.get("dropout", 0.1)
        layers, d = [], A.shape[1]
        for w in h:
            layers += [torch.nn.Linear(d, w), torch.nn.SiLU(), torch.nn.Dropout(drop)]
            d = w
        net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=p.get("lr", 1e-3), weight_decay=p.get("weight_decay", 1e-4))
        lossf = torch.nn.BCEWithLogitsLoss()
        bs, max_ep, pat = int(p.get("batch_size", 4096)), int(p.get("max_epochs", 60)), int(p.get("patience", 6))
        if n_ep is None:
            i_fit, i_hold = train_test_split(np.arange(len(A)), test_size=hold, stratify=yA, random_state=seed + s)
        else:
            i_fit, i_hold = np.arange(len(A)), None
        Xf, yf = T(A[i_fit]), torch.tensor(yA[i_fit], dtype=torch.float32, device=dev)
        Xh = T(A[i_hold]) if i_hold is not None else None
        best, best_ep, best_state = np.inf, 0, None
        g = torch.Generator(device=dev).manual_seed(seed + s)
        for ep in range(1, (n_ep or max_ep) + 1):
            net.train()
            perm = torch.randperm(len(Xf), device=dev, generator=g)
            for i in range(0, len(Xf), bs):
                b = perm[i:i + bs]
                opt.zero_grad()
                lossf(net(Xf[b]).squeeze(1), yf[b]).backward()
                opt.step()
            if Xh is not None:
                net.eval()
                with torch.no_grad():
                    hl = lossf(net(Xh).squeeze(1), torch.tensor(yA[i_hold], dtype=torch.float32, device=dev)).item()
                if hl < best - 1e-7:
                    best, best_ep = hl, ep
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                elif ep - best_ep >= pat:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            out = [torch.sigmoid(net(T(B)).squeeze(1)).cpu().numpy().astype(np.float64) for B in others]
        return out, (best_ep if n_ep is None else n_ep)

    def fit_rank(A, yA, others):
        import torch

        dev = torch.device("cuda")
        mu, sd = A.mean(0), A.std(0) + 1e-6
        T = (lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev))
        rng = np.random.default_rng(seed)
        pos, neg = np.where(yA == 1)[0], np.where(yA == 0)[0]
        k = int(p.get("pairs_per_pos", 50))
        i_p, i_n = np.repeat(pos, k), rng.choice(neg, size=len(pos) * k)
        Xa = T(A)
        D = Xa[torch.from_numpy(i_p).to(dev)] - Xa[torch.from_numpy(i_n).to(dev)]  # (쌍, 열) 점수 차의 입력
        w = torch.zeros(A.shape[1], device=dev, requires_grad=True)
        l2 = float(p.get("l2", 1e-4))
        opt = torch.optim.LBFGS([w], lr=1, max_iter=int(p.get("max_iter", 500)), history_size=20,
                                tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.softplus(-(D @ w)).mean() + 0.5 * l2 * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            s_tr = (Xa @ w).cpu().numpy().astype(np.float64)
            out = [(T(B) @ w).cpu().numpy().astype(np.float64) for B in others]
        cal = LogisticRegression(C=1e6, max_iter=1000).fit(s_tr[:, None], yA)
        del D, Xa
        torch.cuda.empty_cache()
        return [cal.predict_proba(o[:, None])[:, 1] for o in out], int(opt.state[opt._params[0]]["n_iter"]), \
            (w.detach().cpu().numpy() / sd)

    oof = np.zeros(len(y))
    rank_w = []
    fold_iters, gains, not_up = [], [], []
    n_seeds = int(meta.get("seeds", 1))
    for k in range(int(fold.max()) + 1):
        tr, va = fold != k, fold == k
        Ztr, Zva = Z[tr], Z[va]
        if te is not None:
            a, b = te.fold(k)
            Ztr, Zva = np.hstack([Ztr, a]), np.hstack([Zva, b])
        if kind in ("xgb", "xgb_resid"):
            mtr, mva = lr_margin(Ztr, y[tr], [Zva]) if kind == "xgb_resid" else (None, None)
            (oof[va],), it, gain = fit_xgb(Ztr, y[tr], mtr, [Zva], [mva])
            fold_iters.append(it)
            gains.append(gain)
        elif kind in ("lgbm", "cat"):
            (oof[va],), it, gain = (fit_lgbm if kind == "lgbm" else fit_cat)(Ztr, y[tr], [Zva])
            fold_iters.append(it)
            gains.append(gain)
        elif kind == "mlp":
            res = [fit_mlp(Ztr, y[tr], [Zva], s=s) for s in range(n_seeds)]
            oof[va] = np.mean([r[0][0] for r in res], axis=0)
            fold_iters.append([r[1] for r in res])
        elif kind == "rank_lr":
            (oof[va],), it, wk = fit_rank(Ztr, y[tr], [Zva])
            fold_iters.append(it)
            rank_w.append(wk[:n_mem])
        else:
            raise ValueError(f"알 수 없는 meta_model.type: {kind}")
        print(f"  메타 fold {k}: AUC {competition_metric(y[va], oof[va]):.5f} · best {fold_iters[-1]}", flush=True)
        gate_check(fold_gate, not_up, k, y[va], oof[va])
    if te is not None:
        a, t = te.full()
        Z, Zt = np.hstack([Z, a]), np.hstack([Zt, t])
    if kind in ("xgb", "xgb_resid"):
        n_full = int(np.median(fold_iters))
        mz, mzt = lr_margin(Z, y, [Zt]) if kind == "xgb_resid" else (None, None)
        (pred,), _, _ = fit_xgb(Z, y, mz, [Zt], [mzt], n_iter=n_full)
    elif kind in ("lgbm", "cat"):
        n_full = int(np.median(fold_iters))
        (pred,), _, _ = (fit_lgbm if kind == "lgbm" else fit_cat)(Z, y, [Zt], n_iter=n_full)
    elif kind == "rank_lr":  # 반복 수는 수렴까지라 test도 같은 방식으로 전체 행에 다시 푼다
        (pred,), n_full, w_full = fit_rank(Z, y, [Zt])
    else:
        n_full = [int(np.median([f[s] for f in fold_iters])) for s in range(n_seeds)]
        pred = np.mean([fit_mlp(Z, y, [Zt], n_ep=n_full[s], s=s)[0][0] for s in range(n_seeds)], axis=0)
    info = {"method": "stack_meta", "meta_model": meta, "C_lr": C, "fold_best": fold_iters, "full_fit_best": n_full}
    if kind == "rank_lr":  # 멤버 입력의 원 단위 계수 (표준화를 되돌린 값)
        info["coef"] = w_full[:n_mem].round(4).tolist()
        info["fold_coef"] = [c.round(4).tolist() for c in rank_w]
    if meta.get("lr_members"):
        info["resid_only_members"] = [n for n in member_names if n not in set(meta["lr_members"])]
    if gains:  # 입력 묶음별 gain 비중 (fold 평균): 멤버 logit / 자릿수 원핫 / 메타 TE
        share = []
        for g in gains:
            tot = sum(g.values())
            share.append({grp: sum(v for n, v in g.items() if n.startswith(pre)) / tot
                          for grp, pre in (("member", "m:"), ("digit", "d_"), ("te", "t_"))})
        info["gain_share"] = {grp: round(float(np.mean([s[grp] for s in share])), 4) for grp in share[0]}
        top = {}
        for g in gains:
            tot = sum(g.values())
            for n, v in g.items():
                top[n] = top.get(n, 0.0) + v / tot / len(gains)
        info["top_inputs"] = {n: round(v, 4) for n, v in sorted(top.items(), key=lambda kv: -kv[1])[:12]}
    return oof, pred, info


def disagree_features(oofs, preds, top=0.95, div_corr=0.9):
    """멤버 사이 불일치 피처 (train, test, 열 이름, 정보). 라벨을 보지 않는다 — 멤버 예측의 순위만 쓴다.

    강한 멤버들은 서로 거의 같고(순위 상관 0.98), 다르게 보는 멤버(거리·밀도·이상 탐지·생성 모형)는 약하다. 약한 멤버의 정보는
    '강한 멤버들은 애매하다는데 다른 멤버 하나가 크게 튄다' 같은 행별 신호에 있어, logit의 선형 결합으로는 잘 쓰이지 않는다.
    그 신호를 열로 직접 만든다. 멤버마다 OOF 순위 u(0~1, test는 OOF 분포에서의 위치)와 정규 점수 z = Φ⁻¹(u)를 쓴다.
    - 다른 멤버(div): z가 멤버 평균 z(합의)와의 상관 div_corr 미만인 멤버
    - dis_ntop_all / dis_ntop_div: 상위 (1 − top) 안에 넣은 멤버 비율 (전체 / 다른 멤버 중)
    - dis_max_div: 다른 멤버 z의 최댓값
    - dis_gap_div: dis_max_div − 나머지 멤버 z의 평균 (다른 멤버가 합의보다 얼마나 높게 보는가)
    - dis_std_all: 멤버 z의 표준편차 (전체 불일치)
    각 열은 train 행의 평균·표준편차로 표준화한다(LR 메타의 규제가 열 눈금에 따라 달라지지 않게).
    """
    from scipy.stats import norm

    n = oofs.shape[1]
    srt = np.sort(oofs, axis=1)
    U = ((rankdata(oofs, axis=1) - 0.5) / n).T
    Ut = np.stack([(np.searchsorted(s, p, side="left") + np.searchsorted(s, p, side="right")) / 2
                   for s, p in zip(srt, preds)]).T
    Ut = np.clip(Ut, 0.5, n - 0.5) / n
    Z, Zt = norm.ppf(U), norm.ppf(Ut)
    cons = Z.mean(1)
    corr = np.array([np.corrcoef(Z[:, j], cons)[0, 1] for j in range(Z.shape[1])])
    div = corr < div_corr
    if div.sum() == 0 or div.sum() == len(div):
        raise ValueError(f"disagree: 합의 상관 {div_corr} 미만 멤버가 {int(div.sum())}개 — 나눌 수 없다")

    def feats(U_, Z_):
        hi = U_ >= top
        mx = Z_[:, div].max(1)
        return np.column_stack([hi.mean(1), hi[:, div].mean(1), mx, mx - Z_[:, ~div].mean(1), Z_.std(1)])

    A, At = feats(U, Z), feats(Ut, Zt)
    mu, sd = A.mean(0), A.std(0) + 1e-12
    names = ["dis_ntop_all", "dis_ntop_div", "dis_max_div", "dis_gap_div", "dis_std_all"]
    return (A - mu) / sd, (At - mu) / sd, names, {"div_idx": np.where(div)[0].tolist(), "corr": corr.round(4).tolist()}


def meta_raw():
    """메타 입력용 원본 피처 24개 (train, test, 열 이름). 범주는 정수 코드 — 트리 메타(xgb·xgb_resid) 전용."""
    from data import load_features

    X, _, _, X_te, cat_cols = load_features("train")

    def arr(D):
        D = D.copy()
        for c in cat_cols:
            D[c] = D[c].cat.codes
        return D.to_numpy(np.float64)

    return arr(X), arr(X_te), [f"raw_{c}" for c in X.columns]


def multi_meta(cfg, members, oofs, preds, y, fold, exp_dir, metas_only=False):
    """다중 메타 + 3단계. cfg["metas"]의 메타마다 (보는 멤버 묶음, 입력, 모델)을 따로 정해 2단계 예측을 만들고,
    3단계에서 weight_logit(nested 가중 평균)으로 합친다. 메타를 하나씩 뺀 3단계 점수도 낸다(빼보기 = 그 메타의 몫).

    메타 키:
    - name: 산출물 이름. exp/<id>/meta_<name>_oof.npy·_pred.npy로 남긴다
    - members: 이 메타가 보는 1단계 멤버 목록, 또는 groups: config member_groups의 묶음 이름 목록. 둘 다 없으면 members 전체
    - digit, te: 자릿수 원핫·메타 TE를 입력에 붙일지 (기본 true — 069와 같은 입력)
    - raw: 원본 피처 24개를 입력에 붙일지 (기본 false. 트리 메타 전용 — '어떤 거래에서 어느 멤버를 믿을지'를 원본 값으로 가른다)
    - lmcol: true면 config meta_lmcol(LM 실험 exp_id)의 열별 로그 가능도비 24열을 입력에 붙인다 (lm_col_features)
    - disagree: true 또는 {top, div_corr} — 이 메타가 보는 멤버들 사이의 불일치 피처 5열을 붙인다 (disagree_features, 라벨 미사용)
    - model: {type: lr, C} 또는 stack_meta의 meta_model과 같은 dict(type xgb | lgbm | cat | xgb_resid | mlp | rank_lr)
    - gate_ref: [fold별 AUC] — 이 메타의 기준 판(멤버를 하나 넣기 전)의 fold 점수. fold를 차례로 맞추다가 기준 이하인 fold가
      config gate_max_not_up(기본 1)개를 넘으면 이 메타를 그만두고 다음 메타로 간다(산출물을 남기지 않는다). metas_only 실행 전용
      (src/seq_stack.py). 재사용 판단(_meta_spec)에는 들어가지 않는다

    config 최상위 키:
    - level3: weight_logit(기본, nested 가중 평균) | mean(동일 가중 logit 평균). 어느 쪽이든 둘 다 계산해 info에 남긴다
    - level3_search: [backward, forward, caruana, brute3, ...] — 메타 조합 탐색(search_metas)을 mode마다 돌려 info에 남긴다.
      level3에 그중 하나를 적으면 그 조합이 실험의 출력이 된다
    - reuse: [exp_id, ...] — 그 실험에 이름·정의(보는 멤버 순서, digit·te·raw, model, meta_features·meta_te)가 같은 메타가 있으면
      다시 학습하지 않고 저장된 meta_<name>_oof.npy·_pred.npy를 쓴다(float32로 저장된 값)
    - meta_test_from: {메타 이름: exp_id} — 그 메타의 test 예측만 그 실험에 저장된 같은 이름 메타의 것으로 바꾼다.
      메타 OOF가 같아야 한다(다르면 멈춘다). 멤버 test를 바꾼 몫이 메타마다 얼마인지 떼어 볼 때 쓴다(`361`)

    metas_only: true면 메타 산출물만 저장하고 3단계 없이 (None, None, {"metas": summary})를 돌려준다.
    main의 --only로 느린 메타 몇 개를 프로세스마다 나눠 돌린 뒤, 같은 config를 다시 돌려 자기 디렉토리 재사용으로 3단계를 낸다
    """
    need_digit = any(m.get("digit", True) for m in cfg["metas"]) and cfg.get("meta_features")
    reuse = {}  # 메타 이름 → 같은 정의의 메타를 저장한 실험 디렉토리
    # 자기 실험 디렉토리도 후보로 둔다: 같은 config를 다시 돌리면(예: 3단계만 고쳐 재실행) 이미 만든 메타를 다시 학습하지 않는다
    for rid in [cfg["exp_id"]] + list(cfg.get("reuse", [])):
        rpath = ROOT / "exp" / rid / "config.yaml"
        if not rpath.exists():
            continue
        rcfg = yaml.safe_load(rpath.read_text(encoding="utf-8"))
        for rm in rcfg.get("metas", []):
            if (ROOT / "exp" / rid / f"meta_{rm['name']}_oof.npy").exists():
                reuse.setdefault((rm["name"], json.dumps(_meta_spec(rcfg, rm), sort_keys=True)), ROOT / "exp" / rid)
    todo = [m for m in cfg["metas"] if (m["name"], json.dumps(_meta_spec(cfg, m, members), sort_keys=True)) not in reuse]
    digit = meta_onehot(cfg["meta_features"]) if need_digit and todo else None
    te_cfg = cfg.get("meta_te")
    te_all = MetaTE(te_cfg["cols"], y, fold, te_cfg.get("smooth", 200.0)) if te_cfg and todo else None
    raw = meta_raw() if any(m.get("raw") for m in todo) else None
    lmcol = lm_col_features(cfg["meta_lmcol"]) if any(m.get("lmcol") for m in todo) else None
    K = int(fold.max()) + 1
    names, m_oofs, m_preds, summary = [], [], [], {}
    for meta in cfg["metas"]:
        sub = _meta_spec(cfg, meta, members)["members"]
        missing = [m for m in sub if m not in members]
        if missing:
            raise ValueError(f"{meta['name']}: members에 없는 멤버 {missing}")
        src = reuse.get((meta["name"], json.dumps(_meta_spec(cfg, meta, members), sort_keys=True)))
        if src is not None:
            o = np.load(src / f"meta_{meta['name']}_oof.npy").astype(np.float64)
            p = np.load(src / f"meta_{meta['name']}_pred.npy").astype(np.float64)
            np.save(exp_dir / f"meta_{meta['name']}_oof.npy", o.astype(np.float32))
            np.save(exp_dir / f"meta_{meta['name']}_pred.npy", p.astype(np.float32))
            fa = [competition_metric(y[fold == k], o[fold == k]) for k in range(K)]
            summary[meta["name"]] = {"n_members": len(sub), "model": meta.get("model", {"type": "lr"}),
                                     "oof_auc": round(competition_metric(y, o), 5), "fold_auc": [round(a, 5) for a in fa],
                                     "reused_from": src.name}
            print(f"메타 {meta['name']}: {src.name}에서 재사용 → OOF AUC {summary[meta['name']]['oof_auc']:.5f}", flush=True)
            names.append(meta["name"])
            m_oofs.append(o)
            m_preds.append(p)
            continue
        idx = [members.index(m) for m in sub]
        parts = ([digit] if (meta.get("digit", True) and digit is not None) else []) + ([raw] if meta.get("raw") else [])             + ([lmcol] if meta.get("lmcol") else [])
        n_digit = digit[0].shape[1] if (meta.get("digit", True) and digit is not None) else 0
        raw_pos = list(range(n_digit, n_digit + raw[0].shape[1])) if meta.get("raw") else []  # extra 안의 원본 피처 열
        dis_info = None
        if meta.get("disagree"):  # 이 메타가 보는 멤버들 사이의 불일치 피처 (disagree_features). true면 기본값
            dk = meta["disagree"] if isinstance(meta["disagree"], dict) else {}
            *dis, dis_info = disagree_features(oofs[idx], preds[idx], **dk)
            parts.append(tuple(dis))
            dis_info = {"div_members": [sub[i] for i in dis_info["div_idx"]]}
        extra = None if not parts else (np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts]),
                                        [n for p in parts for n in p[2]])
        te = te_all if meta.get("te", True) else None
        model = dict(meta.get("model", {"type": "lr"}))
        fg = {"ref": meta["gate_ref"], "max_not_up": cfg.get("gate_max_not_up", 1)} if meta.get("gate_ref") else None
        if fg is not None and not metas_only:
            raise ValueError("gate_ref는 --only(metas_only) 실행에서만 쓴다")
        print(f"메타 {meta['name']}: 멤버 {len(sub)}개 · {model['type']} · digit {bool(meta.get('digit', True) and digit is not None)}"
              f" · te {te is not None} · raw {bool(meta.get('raw'))}", flush=True)
        try:
            if model["type"] == "lr":
                o, p, info = stack_lr(oofs[idx], preds[idx], y, fold, C=model.get("C", 1.0), extra=extra, te=te,
                                      lr_kwargs=model.get("lr_kwargs"), transform=model.get("transform", "logit"), fold_gate=fg)
            else:
                o, p, info = stack_meta(oofs[idx], preds[idx], y, fold, model, C=model.get("C", 1.0), extra=extra, te=te,
                                        member_names=sub, lr_skip_extra=raw_pos if model.get("lr_start_raw") is False else (),
                                        fold_gate=fg)
        except MetaAborted as e:
            summary[meta["name"]] = {"n_members": len(sub), "model": model, "aborted": str(e)}
            print(f"  → 중단: {e}", flush=True)
            continue
        if model["type"] == "lr":  # lr_kwargs: LogisticRegression에 그대로 넘긴다 (예: L1 규제 {l1_ratio: 1.0, solver: liblinear})
            top = sorted(zip(sub, info["coef"]), key=lambda kv: -abs(kv[1]))[:6]
            detail = {"coef_top": {m: c for m, c in top},
                      "n_zero_coef": int(sum(abs(c) < 1e-8 for c in info["coef"]))}
            if dis_info is not None:  # 불일치 피처의 계수(전체 적합, fold별)
                detail["dis_coef"] = {k: v for k, v in info["meta_feature_coef"].items() if k.startswith("dis_")}
                detail["dis_fold_coef"] = {k: v for k, v in info["meta_feature_fold_coef"].items() if k.startswith("dis_")}
        else:
            detail = {k: info[k] for k in ("fold_best", "full_fit_best", "gain_share", "top_inputs") if k in info}
            if "coef" in info:
                detail["coef_top"] = {m: c for m, c in sorted(zip(sub, info["coef"]), key=lambda kv: -abs(kv[1]))[:6]}
        if dis_info is not None:
            detail["dis_div_members"] = dis_info["div_members"]
        np.save(exp_dir / f"meta_{meta['name']}_oof.npy", o.astype(np.float32))
        np.save(exp_dir / f"meta_{meta['name']}_pred.npy", p.astype(np.float32))
        fa = [competition_metric(y[fold == k], o[fold == k]) for k in range(K)]
        summary[meta["name"]] = {"n_members": len(sub), "model": model, "oof_auc": round(competition_metric(y, o), 5),
                                 "fold_auc": [round(a, 5) for a in fa], **detail}
        print(f"  → OOF AUC {summary[meta['name']]['oof_auc']:.5f}", flush=True)
        names.append(meta["name"])
        m_oofs.append(o)
        m_preds.append(p)
    if metas_only:
        return None, None, {"metas": summary}
    for name, rid in (cfg.get("meta_test_from") or {}).items():
        # 이 메타의 test만 다른 실험에 저장된 같은 메타의 것으로 바꾼다. OOF가 같아야 한다(같은 적합에 test 입력만 다른 판)
        i = names.index(name)
        src = ROOT / "exp" / rid
        d = float(np.abs(np.load(src / f"meta_{name}_oof.npy").astype(np.float64) - m_oofs[i]).max())
        if d > 1e-6:
            raise ValueError(f"meta_test_from {name}: {rid}의 메타 OOF가 이 실험과 다르다 (최대 차 {d:.2e})")
        m_preds[i] = np.load(src / f"meta_{name}_pred.npy").astype(np.float64)
        np.save(exp_dir / f"meta_{name}_pred.npy", m_preds[i].astype(np.float32))
        summary[name]["test_from"] = rid
        print(f"메타 {name}: test 예측을 {rid}의 것으로 바꿈 (OOF 최대 차 {d:.1e})", flush=True)
    M, Mt = np.stack(m_oofs), np.stack(m_preds)
    kind = cfg.get("level3", "weight_logit")
    modes = list(cfg.get("level3_search", []))  # 메타 조합 탐색(search_metas) mode 목록. 결과는 info["level3_search"]에 남긴다
    if kind not in ("weight_logit", "mean") and kind not in modes:
        raise ValueError(f"level3는 weight_logit, mean, 또는 level3_search에 적은 mode: {kind}")
    l3f = weight_logit if kind == "weight_logit" else (lambda a, b, yy, ff: logit_mean(a, b, yy))
    oof_w, pred_w, l3 = weight_logit(M, Mt, y, fold)
    oof_m, pred_m, l3m = logit_mean(M, Mt, y)
    oof, pred = (oof_w, pred_w) if kind == "weight_logit" else (oof_m, pred_m)
    searched = {}
    for mode in modes:
        o_s, p_s, inf = search_metas(M, Mt, y, fold, mode, names)
        inf["oof_auc"] = round(competition_metric(y, o_s), 5)
        inf["fold_auc"] = [round(competition_metric(y[fold == k], o_s[fold == k]), 5) for k in range(K)]
        np.save(exp_dir / f"l3_{mode}_oof.npy", o_s.astype(np.float32))
        np.save(exp_dir / f"l3_{mode}_pred.npy", p_s.astype(np.float32))
        searched[mode] = inf
        print(f"탐색 {mode}: nested OOF AUC {inf['oof_auc']:.5f} · fold {inf['fold_auc']} · 전체 행으로 고른 조합 {inf['selected']}", flush=True)
        if mode == kind:
            oof, pred = o_s, p_s
    l3["metas"] = names
    l3m["oof_auc"] = round(competition_metric(y, oof_m), 5)
    l3m["fold_auc"] = [round(competition_metric(y[fold == k], oof_m[fold == k]), 5) for k in range(K)]
    l3["oof_auc"] = round(competition_metric(y, oof_w), 5)
    print(f"3단계: weight_logit {l3['oof_auc']:.5f} (가중치 고정 시 {l3['fixed_weight_oof_auc']:.5f}) · "
          f"mean {l3m['oof_auc']:.5f} · 채택 {kind}", flush=True)
    loo = {}
    for j, n in enumerate(names if kind in ("weight_logit", "mean") else []):  # 메타 j를 뺀 3단계 (탐색 mode면 생략)
        keep = [i for i in range(len(names)) if i != j]
        o_j, _, _ = l3f(M[keep], Mt[keep], y, fold)
        loo[n] = round(competition_metric(y, o_j), 5)
    corr = spearmanr(M, axis=1).statistic
    info = {"method": "multi_meta", "level3_type": kind, "level3": l3, "level3_mean": l3m, "metas": summary,
            "level3_without": loo, "meta_spearman": np.round(np.atleast_2d(corr), 4).tolist()}
    if searched:
        info["level3_search"] = searched
    return oof, pred, info


def _meta_spec(cfg, meta, members=None):
    """메타 하나의 정의(재사용 판단용): 보는 멤버(순서 포함), 입력 플래그, 모델, 공통 메타 입력 설정."""
    groups = cfg.get("member_groups", {})
    if meta.get("members"):
        sub = list(meta["members"])
    elif meta.get("groups"):
        sub = [m for g in meta["groups"] for m in groups[g]]
    else:
        sub = list(cfg["members"] if members is None else members)
    spec = {"members": sub, "digit": meta.get("digit", True), "te": meta.get("te", True), "raw": bool(meta.get("raw")),
            "model": meta.get("model", {"type": "lr"}), "meta_features": cfg.get("meta_features"),
            "meta_te": cfg.get("meta_te")}
    if meta.get("lmcol"):  # LM 열별 로그 가능도비를 입력에 붙인 메타 (config meta_lmcol의 LM 실험)
        spec["lmcol"] = cfg["meta_lmcol"]
    if meta.get("disagree"):  # 있을 때만 키를 둔다 — 이 키가 없던 이전 실험의 메타와도 재사용 판단이 그대로 맞는다
        spec["disagree"] = meta["disagree"]
    if cfg.get("member_calib"):  # 멤버 입력이 달라지므로 보정 없는 실험의 메타를 재사용하지 않는다
        spec["member_calib"] = cfg["member_calib"]
    return spec


def prune_members(fold_coef, names, rule):
    """스태킹 1차 적합의 fold별 멤버 계수를 보고, 2차 적합에 남길 멤버를 고른다.

    fold_coef: (n_folds, n_members) 배열. 메타 fold k의 LR이 멤버 k번째 logit에 준 계수 (stack_lr의 info["fold_coef"])
    names:     멤버 exp_id 목록 (fold_coef 열 순서와 같다)
    rule:      config의 prune dict. 임계값 등 규칙의 매개변수를 여기에 둔다
    반환:      남길 exp_id 목록 (names 순서 유지)

    참고:
    - 음수 계수는 잡음이 아닐 수 있다. 043에서 025 깊은 CatBoost는 5개 fold 모두 −0.13~−0.18로, 과적합 멤버의 몫을
      빼는 보정 역할이었다. 부호만 보고 버리면 이런 멤버가 빠진다.
    - 계수 크기는 멤버 logit의 스케일에 따라 다르다 (얕은 GBDT와 KNN의 logit 분산이 다르다).
    - 같은 정보를 가진 멤버 둘은 계수를 나눠 갖는다 (046에서 041 0.455 → 041 0.252 + 045 0.274).
      둘 다 작아 보여도 하나를 빼면 다른 하나가 계수를 되찾는다.
    - 고르는 데 쓴 계수는 메타 fold 4개씩의 행으로 학습한 것이라, 고른 뒤의 OOF AUC는 약간 낙관적이다.
    """
    fold_coef = np.asarray(fold_coef)
    # TODO(user): 남길 멤버를 고르는 규칙. 예) 5개 fold 부호 일치, |평균 계수| 하한, 평균/표준편차 비
    raise NotImplementedError


def main(config_path, only=None):
    """only: multi_meta의 메타 이름 목록. 주면 그 메타만 학습해 exp/<id>/meta_<name>_*.npy로 저장하고 끝낸다
    (3단계·oof.npy·metrics.json·제출 파일은 만들지 않는다). 나머지는 같은 config를 다시 돌릴 때 자기 디렉토리에서 재사용된다."""
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if only:
        if cfg.get("method") != "multi_meta":
            raise ValueError("--only는 method: multi_meta 전용")
        unknown = set(only) - {m["name"] for m in cfg["metas"]}
        if unknown:
            raise ValueError(f"config에 없는 메타: {sorted(unknown)}")
        cfg["metas"] = [m for m in cfg["metas"] if m["name"] in only]
    exp_dir, exp_id, members = config_path.parent, cfg["exp_id"], cfg["members"]
    # 한 실험 아래 스택 여러 개를 두는 경우(exp/<exp_id>/<시도>/config.yaml, src/seq_stack.py) exp_id는 'exp/' 아래 경로 전체다
    rel = exp_dir.relative_to(ROOT / "exp").as_posix() if exp_dir.is_relative_to(ROOT / "exp") else exp_dir.name
    assert exp_id in (exp_dir.name, rel), f"config의 exp_id({exp_id})와 디렉토리명({rel})이 다르다"

    y, fold = load_target()
    oofs = np.stack([np.load(ROOT / "exp" / m / "oof.npy").astype(np.float64) for m in members])
    preds = np.stack([np.load(ROOT / "exp" / m / "pred.npy").astype(np.float64) for m in members])

    raw_auc = None
    if cfg.get("member_calib"):
        if cfg["member_calib"] != "fold_rank":
            raise ValueError(f"member_calib는 fold_rank: {cfg['member_calib']}")
        raw_auc = {m: round(competition_metric(y, o), 5) for m, o in zip(members, oofs)}
        oofs = fold_rank_calibrate(oofs, fold)
    if only:  # 메타 산출물만 만들고 끝낸다. 계수 등 메타 요약은 재사용 때 metrics.json에 남지 않으므로 로그로 남긴다
        _, _, info = multi_meta(cfg, members, oofs, preds, y, fold, exp_dir, metas_only=True)
        print(json.dumps(info, ensure_ascii=False))
        return
    print("멤버별 OOF AUC" + (" (fold별 순위 보정 뒤 · 괄호는 보정 전)" if raw_auc else ""))
    for m, o in zip(members, oofs):
        print(f"  {m}: {competition_metric(y, o):.5f}" + (f" ({raw_auc[m]:.5f})" if raw_auc else ""))
    print("OOF 예측 Spearman 상관 (1에 가까우면 사실상 같은 모델)")
    # 멤버가 많으면 전체 행 순위 행렬만 수 GB라, 고정 표본 20만 행으로 잰다(기록용 값이라 결합 결과와 무관하다)
    rows = (np.sort(np.random.default_rng(0).choice(oofs.shape[1], 200_000, replace=False))
            if len(members) > 100 else slice(None))
    corr = spearmanr(oofs[:, rows], axis=1).statistic
    if np.ndim(corr) == 0:  # 멤버가 2개면 행렬 대신 상관계수 하나가 나온다
        corr = np.array([[1.0, corr], [corr, 1.0]])
    if len(members) <= 100:  # 수백 개면 표가 너무 커서 로그에 남기지 않는다(metrics.json에는 남는다)
        print(pd.DataFrame(corr, index=members, columns=members).round(4).to_string())

    method = cfg.get("method", "rank_mean")
    if method == "rank_mean":
        blend_oof, blend_pred, info = combine(oofs, preds, y)
    elif method == "weight_auc":
        blend_oof, blend_pred, info = weight_auc(oofs, preds, y, step=cfg.get("step", 0.05))
    elif method == "stack_lr":
        extra = meta_onehot(cfg["meta_features"]) if cfg.get("meta_features") else None
        te_cfg = cfg.get("meta_te")
        te = MetaTE(te_cfg["cols"], y, fold, te_cfg.get("smooth", 200.0)) if te_cfg else None
        blend_oof, blend_pred, info = stack_lr(oofs, preds, y, fold, C=cfg.get("C", 1.0), extra=extra, te=te)
        if cfg.get("prune"):  # 1차 적합의 fold별 계수로 멤버를 고르고, 남은 멤버로 다시 적합한다
            kept = prune_members(info["fold_coef"], members, cfg["prune"])
            idx = [members.index(m) for m in kept]
            first = {"oof_auc": round(competition_metric(y, blend_oof), 5), "coef": info["coef"]}
            blend_oof, blend_pred, info = stack_lr(oofs[idx], preds[idx], y, fold, C=cfg.get("C", 1.0),
                                                   extra=extra, te=te)
            info["prune"] = {"rule": cfg["prune"], "kept": kept, "dropped": [m for m in members if m not in kept],
                             "first_fit": first}
            print(f"prune: {len(members)} → {len(kept)}개, 뺀 멤버 {info['prune']['dropped']}")
    elif method == "multi_meta":  # 메타마다 멤버 묶음·입력·모델을 달리 한 2단계 여러 개 + 3단계 가중 평균
        blend_oof, blend_pred, info = multi_meta(cfg, members, oofs, preds, y, fold, exp_dir)
    elif method == "weight_logit":  # 가중 평균 (nested, 음이 아닌 가중치)
        blend_oof, blend_pred, info = weight_logit(oofs, preds, y, fold)
    elif method == "stack_meta":  # 비선형·혼합 메타 (meta_model). 메타 입력은 stack_lr과 같다
        extra = meta_onehot(cfg["meta_features"]) if cfg.get("meta_features") else None
        te_cfg = cfg.get("meta_te")
        te = MetaTE(te_cfg["cols"], y, fold, te_cfg.get("smooth", 200.0)) if te_cfg else None
        blend_oof, blend_pred, info = stack_meta(oofs, preds, y, fold, cfg["meta_model"], C=cfg.get("C", 1.0),
                                                 extra=extra, te=te, member_names=members)
    else:
        raise ValueError(f"알 수 없는 method: {method}")
    n_folds = int(fold.max()) + 1
    fold_auc = [competition_metric(y[fold == k], blend_oof[fold == k]) for k in range(n_folds)]
    metrics = dict(
        exp_id=exp_id,
        members=members,
        oof_auc=round(competition_metric(y, blend_oof), 5),
        fold_auc=[round(a, 5) for a in fold_auc],
        fold_std=round(float(np.std(fold_auc)), 5),
        member_oof_auc={m: round(competition_metric(y, o), 5) for m, o in zip(members, oofs)},
        spearman=np.round(corr, 4).tolist(),
        combine=info,
    )
    if raw_auc:
        metrics["member_calib"] = cfg["member_calib"]
        metrics["member_oof_auc_raw"] = raw_auc
    np.save(exp_dir / "oof.npy", blend_oof.astype(np.float32))
    np.save(exp_dir / "pred.npy", blend_pred.astype(np.float32))
    if exp_dir.parent == ROOT / "exp":  # 하위 시도(exp/<exp_id>/<시도>)는 제출 파일을 만들지 않는다
        (ROOT / "sub").mkdir(exist_ok=True)
        pd.DataFrame({"id": load_test_ids(), "is_fraud": blend_pred}).to_csv(ROOT / "sub" / f"{exp_id}.csv", index=False)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    # python src/blend.py <config.yaml> [--only 메타이름[,메타이름...]]
    args = sys.argv[1:]
    only = args[args.index("--only") + 1].split(",") if "--only" in args else None
    main(args[0], only=only)
