"""이상 탐지 멤버: Isolation Forest(kind="iforest")와 오토인코더(kind="ae"). train.py의 fit_predict가 부른다.

둘 다 학습 fold의 정상 행(is_fraud 0)만으로 '정상의 모양'을 배우고(params.fit_on: normal, 기본), 거기서 벗어난 정도를
이상 점수로 낸다. fit_on: all이면 학습 fold 전체 행으로 배운다(라벨 미사용. 사기 비율 1.67%라 정상만과 거의 같다).

입력 전처리는 knn.py와 같다(고유값 많은 수치 → 학습 fold 분위수 정규, 나머지 수치·bool → 표준화). 범주는 cat_mode로 고른다:
- onehot: 원핫 × cat_weight (knn.py와 같음)
- freq: 학습 fold에서 그 수준이 차지하는 비율의 log 한 열(표준화). 원본 컬럼 하나가 한 차원이 된다. Isolation Forest는 분할마다
  차원을 균등하게 고르므로, 원핫이면 차원 54개 중 35개(65%)가 범주라 분할 대부분이 '드문 범주인가'에 쓰인다

출력: 이상 점수 s를 학습 fold 표본에서 맞춘 1차원 로지스틱 회귀(s → is_fraud)로 확률로 바꾼다. 그래서 스태킹 메타 LR이 받는
멤버 logit은 s의 1차 함수이고, 순위는 그대로라 멤버 단독 AUC는 이상 점수의 AUC다.
오토인코더는 보정에 쓴 학습 fold 행을 학습했으므로 그 행의 재구성 오차가 검증 행보다 작게 나온다. 기울기가 조금 커질 뿐이고,
검증과 test 예측은 둘 다 학습에 쓰지 않은 행이라 서로 같은 조건이다.
"""
import copy

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from knn import _features
from metric import competition_metric


def _inputs(X_tr, others, cat_cols, p, seed):
    """(학습 fold 배열, [다른 배열들], 수치 차원 수). 수치 차원이 앞에, 범주 차원이 뒤에 온다.

    파생 피처의 결측(0 나누기 등)은 변환 뒤 0으로 둔다 — nn.py와 같은 규칙(분위수 정규에서는 중앙값, 표준화에서는 평균 자리).
    원본 24개에는 결측이 없어 이전 실험(070·071·073)의 값은 그대로다.
    """
    ref, outs, n_num = _inputs_raw(X_tr, others, cat_cols, p, seed)
    return np.nan_to_num(ref, copy=False), [np.nan_to_num(o, copy=False) for o in outs], n_num


def _inputs_raw(X_tr, others, cat_cols, p, seed):
    mode = p.pop("cat_mode", "onehot")
    max_u, cw = p.pop("onehot_max_unique", 30), p.pop("cat_weight", 1.0)
    num = [c for c in X_tr.columns if c not in cat_cols]
    if mode == "onehot":
        ref, outs = _features(X_tr, others, cat_cols, max_u, cw, seed)
        return ref, outs, len(num)
    if mode != "freq":
        raise ValueError(f"cat_mode는 onehot 또는 freq: {mode}")
    ref, outs = _features(X_tr[num], [X[num] for X in others], [], max_u, cw, seed)
    ref_c, outs_c = [], [[] for _ in others]
    for c in cat_cols:
        codes = X_tr[c].cat.codes.to_numpy()
        lf = np.log(np.bincount(codes, minlength=len(X_tr[c].cat.categories)) / len(codes) + 1e-6)
        v = lf[codes]
        mu, sd = v.mean(), v.std() + 1e-12
        ref_c.append((v - mu) / sd)
        for i, X in enumerate(others):
            outs_c[i].append((lf[X[c].cat.codes.to_numpy()] - mu) / sd)
    ref = np.hstack([ref, np.stack(ref_c, 1)]).astype(np.float32)
    outs = [np.hstack([o, np.stack(oc, 1)]).astype(np.float32) for o, oc in zip(outs, outs_c)]
    return ref, outs, len(num)


def _fit_rows(y_tr, fit_on):
    if fit_on == "normal":
        return np.where(y_tr == 0)[0]
    if fit_on == "all":
        return np.arange(len(y_tr))
    raise ValueError(f"fit_on은 normal 또는 all: {fit_on}")


def _calibrate(s, y):
    """학습 fold 표본의 (이상 점수, 타깃)으로 1차원 LR을 맞추고, 점수 → 확률 함수를 돌려준다."""
    mu, sd = s.mean(), s.std() + 1e-12
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(((s - mu) / sd)[:, None], y)
    return lambda a: lr.predict_proba(((a - mu) / sd)[:, None])[:, 1]


# ---------------------------------------------------------------- Isolation Forest

def fit_predict_iforest(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols):
    from sklearn.ensemble import IsolationForest

    p = dict(cfg.get("params", {}))
    fit_on, cal_rows = p.pop("fit_on", "normal"), p.pop("calibrate_rows", 200_000)
    ref, (q_va, q_te), _ = _inputs(X_tr, [X_va, X_te], cat_cols, p, seed)
    m = IsolationForest(**p, n_jobs=8, random_state=seed).fit(ref[_fit_rows(y_tr, fit_on)])

    def score(Z):  # score_samples는 클수록 정상이다. 부호를 바꿔 클수록 이상으로
        return -m.score_samples(Z)

    cal = np.random.default_rng(seed).choice(len(ref), size=min(cal_rows, len(ref)), replace=False)
    to_p = _calibrate(score(ref[cal]), y_tr[cal])
    return to_p(score(q_va)), to_p(score(q_te)), len(m.estimators_), None


# ---------------------------------------------------------------- 오토인코더

class AE(torch.nn.Module):
    """대칭 MLP 오토인코더: d → hidden... → bottleneck → ...hidden → d. 병목이 좁아 정상 행에 흔한 구조만 복원하게 한다."""

    def __init__(self, d, hidden, bottleneck, dropout):
        super().__init__()

        def stack(dims):
            layers = []
            for a, b in zip(dims[:-2], dims[1:-1]):
                layers += [torch.nn.Linear(a, b), torch.nn.SiLU(), torch.nn.Dropout(dropout)]
            return torch.nn.Sequential(*layers, torch.nn.Linear(dims[-2], dims[-1]))

        self.enc = stack([d, *hidden, bottleneck])
        self.dec = stack([bottleneck, *hidden[::-1], d])

    def forward(self, x):
        return self.dec(self.enc(x))


def recon_score(err, ref_err, n_num, mode):
    """행별 재구성 오차 → 이상 점수 하나 (클수록 이상). 오토인코더 멤버의 출력과 곡선의 AUC가 이 함수로 정해진다.

    err: (행, 차원) 제곱 오차 (x − x̂)². 앞 n_num개 차원은 수치·bool(분위수 정규·표준화), 나머지는 범주 원핫(차원 35개)
    ref_err: (차원,) 학습 fold 정상 행의 차원별 평균 제곱 오차 — 그 차원이 '보통' 얼마나 틀리는지
    mode (config params.score):
    - mean: 모든 차원의 평균 제곱 오차. 차원마다 같은 비중이라 원핫 35개가 수로 앞선다. 다른 열과 묶이지 않아 압축되지 않는
      차원은 오차가 자기 값의 z²에 가까워, 점수가 '중심에서 얼마나 먼가'에 가까워진다
    - ratio: 차원별로 평소 오차(ref_err)의 몇 배인지를 평균. 평소 잘 복원되는 차원 — 다른 열과 연결돼 압축되는 차원 — 에서
      오차가 크면, 그 행이 평소의 관계를 깨뜨렸다는 뜻이다. 평소 오차가 거의 0인 차원이 잡음으로 폭주하지 않게 1e-4로 하한을 둔다
    둘 다 log를 씌운다. 순위(AUC)는 그대로이고, 메타 LR이 받는 선형 항이 긴 꼬리에 끌려가지 않게 한다.
    """
    if mode == "mean":
        s = err.mean(1)
    elif mode == "ratio":
        s = (err / np.maximum(ref_err, 1e-4)).mean(1)
    else:
        raise ValueError(f"score는 mean 또는 ratio: {mode}")
    return np.log(s + 1e-12)


def fit_predict_ae(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols):
    p = dict(cfg.get("params", {}))
    es = cfg.get("early_stopping_rounds", 3)
    fit_on, mode = p.pop("fit_on", "normal"), p.pop("score")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref, (q_va, q_te), n_num = _inputs(X_tr, [X_va, X_te], cat_cols, p, seed)
    rows = _fit_rows(y_tr, fit_on)
    xt = torch.from_numpy(ref[rows]).to(dev)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(ref), size=min(100_000, len(ref)), replace=False)  # 학습셋 곡선·보정용 표본 (사기 행 포함)

    model = AE(ref.shape[1], p.get("hidden", [64, 32]), p.get("bottleneck", 8), p.get("dropout", 0.0)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=p.get("lr", 1e-3), weight_decay=p.get("weight_decay", 1e-5))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    bs = p.get("batch_size", 2048)

    @torch.no_grad()
    def sq_err(Z, chunk=65536):
        model.eval()
        out = []
        for i in range(0, len(Z), chunk):
            z = torch.from_numpy(Z[i:i + chunk]).to(dev)
            out.append(((model(z) - z) ** 2).cpu().numpy())
        return np.concatenate(out)

    def scores(*Zs):
        """표본의 정상 행으로 ref_err를 잡고 각 배열의 이상 점수를 낸다. (표본 점수, [배열별 점수])."""
        e_sub = sq_err(ref[sub])
        ref_err = e_sub[y_tr[sub] == 0].mean(0)
        return recon_score(e_sub, ref_err, n_num, mode), [recon_score(sq_err(Z), ref_err, n_num, mode) for Z in Zs]

    hist = {k: [] for k in ["train_auc", "valid_auc", "train_logloss", "valid_logloss", "train_recon", "valid_recon"]}
    best, best_epoch, best_state, wait = None, 0, None, 0
    for epoch in range(1, p.get("max_epochs", 40) + 1):
        model.train()
        perm = torch.randperm(len(xt), device=dev)
        for i in range(0, len(perm), bs):
            xb = xt[perm[i:i + bs]]
            opt.zero_grad()
            torch.nn.functional.mse_loss(model(xb), xb).backward()
            opt.step()
        # 멈추는 기준은 검증 fold 전체 행의 평균 재구성 오차다 — 라벨을 쓰지 않는다. AUC·logloss는 기록용
        recon_va = float(sq_err(q_va).mean())
        s_sub, (s_va,) = scores(q_va)
        to_p = _calibrate(s_sub, y_tr[sub])
        hist["train_auc"].append(competition_metric(y_tr[sub], s_sub))
        hist["valid_auc"].append(competition_metric(y_va, s_va))
        hist["train_logloss"].append(log_loss(y_tr[sub], to_p(s_sub)))
        hist["valid_logloss"].append(log_loss(y_va, to_p(s_va)))
        hist["train_recon"].append(float(sq_err(ref[sub][y_tr[sub] == 0]).mean()))
        hist["valid_recon"].append(recon_va)
        sched.step(recon_va)
        if best is None or recon_va < best:
            best, best_epoch, best_state, wait = recon_va, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= es:
                break
    model.load_state_dict(best_state)
    s_sub, (s_va, s_te) = scores(q_va, q_te)
    to_p = _calibrate(s_sub, y_tr[sub])
    curves = {k: (np.arange(1, len(v) + 1), np.asarray(v)) for k, v in hist.items()}
    return to_p(s_va), to_p(s_te), best_epoch, curves
