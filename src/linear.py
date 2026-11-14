"""02-linear의 lr 밖 모델. train.py의 fit_predict가 부른다.

입력은 train.py lr과 같은 규칙으로 만든다. 고유값 많은 수치 열은 학습 fold 분위수 구간, 나머지(범주·bool·저카디널리티 정수)는
값 그대로 범주로 쓰고 원핫으로 편다. 그래서 052-lr-fe-keep과 같은 입력에서 손실·규제·추정 방식만 바뀐다.

- ridge: 제곱 손실 + L2 (sklearn Ridge). 0/1 타깃의 회귀, 즉 선형 확률 모형이다
- lasso / enet: 제곱 손실 + L1 / L1+L2. 규제 강도 alpha는 학습 fold 안 3-fold CV(LassoCV / ElasticNetCV)로 고르고 검증 fold는 보지 않는다
- svm: squared hinge + L2 (LinearSVC primal). 여유 있게 맞힌 행은 손실이 0이라 경계 근처 행만 가중치를 정한다
- nb: 범주형 Naive Bayes. 같은 구간 번호·값을 범주로 받아 피처마다 따로 사기율을 센다(상관된 피처를 할인하지 않는다)

ridge·lasso·enet·svm은 확률이 아닌 점수를 낸다. nb의 log-odds는 상관된 피처를 겹쳐 세어 범위가 넓다. 그래서 다섯 모두
학습 fold 표본에서 맞춘 1차원 LR로 눈금을 맞춰 확률로 낸다(anomaly.py와 같은 방식). 점수의 1차 함수라 순위는 그대로이고,
스태킹 메타 LR이 받는 멤버 logit도 점수의 1차 함수다. 눈금을 맞추지 않으면 NB의 극단 확률이 스태킹의 logit 자르기(1e-6)에 걸린다.
"""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from anomaly import _calibrate


def binned(X_tr, cat_cols, n_bins=20, max_u=30):
    """학습 fold로 구간 경계·범주 수준을 정하고 (codes, onehot, sizes)를 돌려준다.

    codes(X): (n, 열 수) 정수 코드. 학습 fold에 없던 값은 -1
    onehot(C): codes를 원핫 희소 행렬로. -1은 모든 열 0 (train.py lr의 OneHotEncoder handle_unknown="ignore"와 같다)
    sizes: 열마다 수준 수
    """
    num = [c for c in X_tr.columns if c not in cat_cols and X_tr[c].nunique() > max_u]
    disc = [c for c in X_tr.columns if c not in num]
    med = X_tr[num].median()  # 파생 피처의 결측은 학습 fold 중앙값 구간 (train.py lr과 같다)
    kb = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile", subsample=None).fit(X_tr[num].fillna(med))
    oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64).fit(X_tr[disc].astype(str))
    sizes = np.r_[kb.n_bins_, [len(c) for c in oe.categories_]].astype(np.int64)
    offset = np.r_[0, np.cumsum(sizes)[:-1]]

    def codes(X):
        return np.hstack([kb.transform(X[num].fillna(med)).astype(np.int64), oe.transform(X[disc].astype(str))])

    def onehot(C):
        n, d = C.shape
        ok = C >= 0
        rows = np.broadcast_to(np.arange(n)[:, None], (n, d))[ok]
        return sparse.csr_matrix((np.ones(len(rows)), (rows, (C + offset)[ok])), shape=(n, int(sizes.sum())))

    return codes, onehot, sizes


def _nb_log_odds(m, C):
    """CategoricalNB의 log P(사기|x) − log P(정상|x). 학습 fold에 없던 값(-1)은 그 피처를 빼고 계산한다.

    sklearn에 맡기면 처음 보는 값도 평활된 확률을 받는데, 사기 행이 정상 행의 1/59이라 분모가 작은 사기 쪽 확률이
    커진다(평활값 α / (N_사기 + αk) 대 α / (N_정상 + αk)). 그러면 처음 보는 값 하나가 log-odds를 약 +4 움직인다.
    """
    s = np.full(len(C), m.class_log_prior_[1] - m.class_log_prior_[0])
    for j, lp in enumerate(m.feature_log_prob_):
        c = C[:, j]
        seen = c >= 0
        s[seen] += (lp[1] - lp[0])[c[seen]]
    return s


def fit_predict_linear(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols):
    kind, p = cfg["type"], dict(cfg.get("params", {}))
    cal_rows = p.pop("calibrate_rows", 200_000)
    codes, onehot, sizes = binned(X_tr, cat_cols, cfg.get("n_bins", 20), cfg.get("onehot_max_unique", 30))
    C_tr, C_va, C_te = codes(X_tr), codes(X_va), codes(X_te)
    cal = np.random.default_rng(seed).choice(len(C_tr), size=min(cal_rows, len(C_tr)), replace=False)

    if kind == "nb":
        from sklearn.naive_bayes import CategoricalNB

        m = CategoricalNB(**p, min_categories=sizes).fit(np.maximum(C_tr, 0), y_tr)  # 학습 fold에는 -1이 없다

        def score(C):
            return _nb_log_odds(m, C)

        to_p = _calibrate(score(C_tr[cal]), y_tr[cal])
        return to_p(score(C_va)), to_p(score(C_te)), 1, None

    Z_tr = onehot(C_tr)
    if kind == "ridge":
        from sklearn.linear_model import Ridge

        m = Ridge(**p).fit(Z_tr, y_tr)
        score, it = m.predict, 1
    elif kind in ("lasso", "enet"):
        from sklearn.linear_model import ElasticNetCV, LassoCV
        from sklearn.model_selection import KFold

        cv = KFold(p.pop("cv", 3), shuffle=True, random_state=seed)
        M = LassoCV if kind == "lasso" else ElasticNetCV
        m = M(**p, cv=cv, random_state=seed).fit(Z_tr, y_tr)
        score, it = m.predict, int(m.n_iter_)
        nz = int((m.coef_ != 0).sum())
        print(f"    {kind}: alpha {m.alpha_:.3e}" + (f" · l1_ratio {m.l1_ratio_}" if kind == "enet" else "") +
              f" · 0 아닌 계수 {nz}/{len(m.coef_)}", flush=True)
    elif kind == "svm":
        from sklearn.svm import LinearSVC

        m = LinearSVC(**p, dual=False, random_state=seed).fit(Z_tr, y_tr)
        score, it = m.decision_function, int(m.n_iter_)
    else:
        raise ValueError(f"linear.py가 모르는 model.type: {kind}")

    to_p = _calibrate(score(Z_tr[cal]), y_tr[cal])
    del Z_tr
    return to_p(score(onehot(C_va))), to_p(score(onehot(C_te))), it, None
