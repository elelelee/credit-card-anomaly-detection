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


def load_features():
    """(X_train, y, fold, X_test, cat_cols). 수치는 float32, bool은 int8, 문자열은 category.

    범주 집합은 train+test 합집합으로 고정해 두 쪽의 category 코드가 같게 한다.
    범주 값만 쓰고 타깃은 보지 않으므로 누출이 아니다.
    """
    folds = load_folds()
    tr = pd.read_csv(RAW / "train.csv")
    te = pd.read_csv(RAW / "test.csv")
    tr = folds.merge(tr, on="id", how="left", validate="one_to_one")
    te = te.set_index("id").loc[load_test_ids()].reset_index()

    y = tr.pop(TARGET).to_numpy(np.int8)
    fold = tr.pop("fold").to_numpy(np.int8)
    tr = tr.drop(columns="id")
    te = te.drop(columns="id")

    cat_cols = []
    for c in tr.columns:
        if tr[c].dtype == bool:
            tr[c] = tr[c].astype(np.int8)
            te[c] = te[c].astype(np.int8)
        elif pd.api.types.is_numeric_dtype(tr[c]):
            tr[c] = tr[c].astype(np.float32)
            te[c] = te[c].astype(np.float32)
        else:
            cats = sorted(set(tr[c].unique()) | set(te[c].unique()))
            tr[c] = pd.Categorical(tr[c], categories=cats)
            te[c] = pd.Categorical(te[c], categories=cats)
            cat_cols.append(c)
    return tr, y, fold, te, cat_cols
