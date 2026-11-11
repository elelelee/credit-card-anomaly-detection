"""folds.csv(id, fold)를 만든다. 한 번 만든 뒤에는 다시 돌리지 않는다.

split 근거 (EDA.md `구조`, `train / test 관계`):
- 개체 ID가 없어 그룹 축이 없다 → group split 불필요
- 절대 시각이 없고 adversarial AUC 0.50049 → 시간 split 불필요, 무작위 분할 타당
- 양성 1.67% (11,689건) → 클래스 비율을 fold마다 맞추도록 stratify

실행: uv run python src/make_folds.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
N_SPLITS = 5
SEED = 42  # folds.csv v1

out = ROOT / "folds.csv"
if out.exists():
    raise SystemExit(f"{out} 가 이미 있다. 분할을 바꾸면 이전 실험과 비교할 수 없으므로 덮어쓰지 않는다.")

train = pd.read_csv(ROOT / "data/raw/train.csv", usecols=["id", "is_fraud"])
folds = pd.DataFrame({"id": train["id"], "fold": -1})
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
for k, (_, va) in enumerate(skf.split(train, train["is_fraud"])):
    folds.loc[va, "fold"] = k

assert (folds["fold"] >= 0).all()
folds.to_csv(out, index=False)
summary = folds.assign(y=train["is_fraud"]).groupby("fold")["y"].agg(["size", "sum", "mean"])
print(summary.to_string())
print(f"saved {out}")
