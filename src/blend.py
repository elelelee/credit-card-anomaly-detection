"""여러 실험의 oof.npy/pred.npy를 결합한다. 재학습은 하지 않는다.

실행: uv run python src/blend.py exp/<exp_id>/config.yaml
config 키: exp_id, pipeline, members(결합할 exp_id 목록), method(rank_mean 기본 | weight_auc | stack_lr), C(stack_lr 규제),
meta_features(stack_lr 전용, src/features.py의 피처 그룹 목록. 값을 원-핫으로 바꿔 멤버 logit 옆에 붙인다),
meta_te(stack_lr 전용, {cols: 원본 컬럼 목록, smooth: 평활 m}. 컬럼 값별 사기율의 logit을 nested OOF로 붙인다),
prune(stack_lr 전용, 규칙 dict. 1차 적합의 fold별 멤버 계수로 prune_members가 멤버를 고르고 남은 멤버로 다시 적합한다)
산출물: exp/<exp_id>/{oof.npy, pred.npy, metrics.json}, sub/<exp_id>.csv

모든 멤버가 같은 folds.csv로 학습됐다는 전제다. 그래서 oof.npy의 행 i는 모든 멤버에서 같은 거래다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, load_target, load_test_ids  # noqa: E402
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


def stack_lr(oofs, preds, y, fold, C=1.0, extra=None, te=None):
    """로지스틱 회귀 스태킹. 입력은 멤버 확률의 logit, 출력은 메타 모델의 확률.

    2단계 OOF: fold k의 메타 예측은 fold k를 뺀 행의 멤버 OOF로 학습한 LR이 낸다.
    test: OOF 전체로 학습한 LR에 멤버 test 예측을 넣는다.
    주의: fold k 밖의 멤버 OOF를 만든 1단계 모델은 fold k 행으로 학습했다. 같은 분할을 두 단계에 쓰는
    표준 방식이고, 메타 모델 파라미터가 (멤버 수 + 1)개뿐이라 이 누출은 무시할 수준이다.
    extra: (train 배열, test 배열, 열 이름) — 멤버 logit 옆에 붙일 메타 피처(meta_onehot). 없으면 None
    """
    from sklearn.linear_model import LogisticRegression

    def logit(a):
        a = np.clip(a, 1e-6, 1 - 1e-6)
        return np.log(a / (1 - a)).T  # (n, n_members)

    Z, Zt = logit(oofs), logit(preds)
    n_members = Z.shape[1]
    if extra is not None:
        Z, Zt = np.hstack([Z, extra[0]]), np.hstack([Zt, extra[1]])
    n_base = Z.shape[1]  # 멤버 logit + extra. te 열은 그 뒤에 fold마다 따로 붙는다
    oof = np.zeros(len(y))
    fold_coef = []
    for k in range(int(fold.max()) + 1):
        tr, va = fold != k, fold == k
        Ztr, Zva = Z[tr], Z[va]
        if te is not None:
            a, b = te.fold(k)
            Ztr, Zva = np.hstack([Ztr, a]), np.hstack([Zva, b])
        lr = LogisticRegression(C=C, max_iter=1000).fit(Ztr, y[tr])
        oof[va] = lr.predict_proba(Zva)[:, 1]
        fold_coef.append(lr.coef_[0].round(4).tolist())
    if te is not None:
        a, t = te.full()
        Z, Zt = np.hstack([Z, a]), np.hstack([Zt, t])
    lr = LogisticRegression(C=C, max_iter=1000).fit(Z, y)
    pred = lr.predict_proba(Zt)[:, 1]
    coef = lr.coef_[0]
    member_coef = coef[:n_members]
    info = {"method": "stack_lr", "input": "logit", "C": C,
            "coef": member_coef.round(4).tolist(), "intercept": round(float(lr.intercept_[0]), 4),
            "coef_share": (member_coef / member_coef.sum()).round(4).tolist(),
            "fold_coef": [c[:n_members] for c in fold_coef]}
    if extra is not None:
        info["meta_feature_coef"] = dict(zip(extra[2], coef[n_members:].round(4).tolist()))
        info["meta_feature_fold_coef"] = {name: [c[n_members + i] for c in fold_coef]
                                          for i, name in enumerate(extra[2])}
    if te is not None:
        info["meta_te"] = {"smooth": te.m,
                           "coef": dict(zip(te.cols, coef[n_base:].round(4).tolist())),
                           "fold_coef": {c: [fc[n_base + i] for fc in fold_coef] for i, c in enumerate(te.cols)}}
    return oof, pred, info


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


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id, members = config_path.parent, cfg["exp_id"], cfg["members"]
    assert exp_dir.name == exp_id

    y, fold = load_target()
    oofs = np.stack([np.load(ROOT / "exp" / m / "oof.npy").astype(np.float64) for m in members])
    preds = np.stack([np.load(ROOT / "exp" / m / "pred.npy").astype(np.float64) for m in members])

    print("멤버별 OOF AUC")
    for m, o in zip(members, oofs):
        print(f"  {m}: {competition_metric(y, o):.5f}")
    print("OOF 예측 Spearman 상관 (1에 가까우면 사실상 같은 모델)")
    corr = spearmanr(oofs, axis=1).statistic
    if np.ndim(corr) == 0:  # 멤버가 2개면 행렬 대신 상관계수 하나가 나온다
        corr = np.array([[1.0, corr], [corr, 1.0]])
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
    np.save(exp_dir / "oof.npy", blend_oof.astype(np.float32))
    np.save(exp_dir / "pred.npy", blend_pred.astype(np.float32))
    (ROOT / "sub").mkdir(exist_ok=True)
    pd.DataFrame({"id": load_test_ids(), "is_fraud": blend_pred}).to_csv(ROOT / "sub" / f"{exp_id}.csv", index=False)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
