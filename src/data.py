"""train/test/folds 로딩. 모든 실험이 같은 행 순서(folds.csv의 id 순서)를 쓰도록 여기서만 읽는다."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TARGET = "is_fraud"


def load_folds():
    """folds.csv가 없으면 학습을 시작하지 않는다 (CLAUDE.md 차단 규칙)."""
    path = ROOT / "folds.csv"
    if not path.exists():
        raise SystemExit("folds.csv가 없다. src/make_folds.py로 분할을 먼저 고정한다.")
    return pd.read_csv(path)


def load_target():
    """folds.csv의 id 순서에 맞춘 (y, fold) 배열."""
    folds = load_folds()
    y = pd.read_csv(RAW / "train.csv", usecols=["id", TARGET])
    df = folds.merge(y, on="id", how="left", validate="one_to_one")
    return df[TARGET].to_numpy(np.int8), df["fold"].to_numpy(np.int8)


def load_test_ids():
    return pd.read_csv(RAW / "sample_submission.csv", usecols=["id"])["id"].to_numpy()


def load_features(data="train"):
    """(X_train, y, fold, X_test, cat_cols). 수치는 float32, bool은 int8, 문자열은 category.

    범주 집합은 train+test(+원본) 합집합으로 고정해 category 코드가 같게 한다.
    범주 값만 쓰고 타깃은 보지 않으므로 누출이 아니다.

    data:
    - "train": 대회 train만
    - "train+orig": 원본(data/raw/original) 20,000행을 대회 행 뒤에 붙인다. 원본 행의 fold는 -1이라
      모든 fold의 학습에만 들어가고 검증·OOF에는 들어가지 않는다
    - "train+orig_flag": 위와 같고 원본 여부 열 is_orig(대회·test 0, 원본 1)를 더한다
    """
    if data not in ("train", "train+orig", "train+orig_flag"):
        raise ValueError(f"알 수 없는 data: {data}")
    folds = load_folds()
    tr = pd.read_csv(RAW / "train.csv")
    te = pd.read_csv(RAW / "test.csv")
    tr = folds.merge(tr, on="id", how="left", validate="one_to_one")
    te = te.set_index("id").loc[load_test_ids()].reset_index()

    y = tr.pop(TARGET).to_numpy(np.int8)
    fold = tr.pop("fold").to_numpy(np.int8)
    tr = tr.drop(columns="id")
    te = te.drop(columns="id")
    frames = [tr, te]
    if data != "train":
        og = pd.read_csv(RAW / "original" / "credit_card_fraud_2026.csv")
        y = np.r_[y, og.pop(TARGET).to_numpy(np.int8)]
        fold = np.r_[fold, np.full(len(og), -1, dtype=np.int8)]
        og = og.drop(columns="transaction_id")[tr.columns]
        frames.append(og)

    cat_cols = []
    for c in tr.columns:
        if tr[c].dtype == bool:
            for f in frames:
                f[c] = f[c].astype(np.int8)
        elif pd.api.types.is_numeric_dtype(tr[c]):
            for f in frames:
                f[c] = f[c].astype(np.float32)
        else:
            cats = sorted(set().union(*(set(f[c].unique()) for f in frames)))
            for f in frames:
                f[c] = pd.Categorical(f[c], categories=cats)
            cat_cols.append(c)
    if data != "train":
        if data == "train+orig_flag":
            tr["is_orig"], te["is_orig"], og["is_orig"] = np.int8(0), np.int8(0), np.int8(1)
        tr = pd.concat([tr, og], ignore_index=True)
    return tr, y, fold, te, cat_cols


def load_stack_features(stack_cfg):
    """스태킹 2단계 입력. (X, y, fold, X_te, cat_cols)를 load_features와 같은 모양으로 돌려준다.

    - 멤버 OOF(train)·pred(test) 확률의 logit, 열 이름 m_<exp_id>
    - row_stats: 멤버 logit의 행별 평균(합의)·표준편차(불일치)
    - add_raw: 원본 피처 24개를 앞에 붙인다
    test 입력은 멤버의 fold 모델 평균 예측이라 OOF(단일 모델)보다 약간 매끈하다. 표준 스태킹과 같은 조건이다.
    """
    members = stack_cfg["members"]
    y, fold = load_target()

    def logit(a):
        a = np.clip(a.astype(np.float64), 1e-6, 1 - 1e-6)
        return np.log(a / (1 - a))

    Z = np.stack([logit(np.load(ROOT / "exp" / m / "oof.npy")) for m in members], axis=1)
    Zt = np.stack([logit(np.load(ROOT / "exp" / m / "pred.npy")) for m in members], axis=1)
    cols = [f"m_{m}" for m in members]
    X = pd.DataFrame(Z, columns=cols).astype(np.float32)
    X_te = pd.DataFrame(Zt, columns=cols).astype(np.float32)
    if stack_cfg.get("row_stats", True):
        for df, z in [(X, Z), (X_te, Zt)]:
            df["m_mean"] = z.mean(axis=1).astype(np.float32)
            df["m_std"] = z.std(axis=1).astype(np.float32)
    cat_cols = []
    if stack_cfg.get("add_raw", True):
        Xr, y2, fold2, Xr_te, cat_cols = load_features()
        assert (y2 == y).all() and (fold2 == fold).all()
        X = pd.concat([Xr, X], axis=1)
        X_te = pd.concat([Xr_te, X_te], axis=1)
    return X, y, fold, X_te, cat_cols
