"""두 실험의 세 신호(개선폭 대 변동폭, fold 일관성, 분산 변화)와 예측 상관을 출력한다.

실행: uv run python src/compare.py <대조 exp_id> <비교 exp_id> [변동폭]
변동폭 기본값은 01-gbdt의 0.00014 (pipelines/01-gbdt.md 현재 상태).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def load(exp_id):
    return json.loads((ROOT / "exp" / exp_id / "metrics.json").read_text(encoding="utf-8"))


def main(base, cand, noise=0.00014):
    a, b = load(base), load(cand)
    d = b["oof_auc"] - a["oof_auc"]
    fd = np.array(b["fold_auc"]) - np.array(a["fold_auc"])
    up = int((fd > 0).sum())
    print(f"{cand} vs {base}")
    print(f"  OOF AUC {a['oof_auc']:.5f} -> {b['oof_auc']:.5f} · 개선폭 {d:+.5f} · 변동폭 {noise:.5f}의 {d / noise:+.1f}배")
    print(f"  fold별 차이 [{', '.join(f'{x:+.5f}' for x in fd)}] · 상승 {up}/{len(fd)}")
    print(f"  fold std {a['fold_std']:.5f} -> {b['fold_std']:.5f}")
    oa = np.load(ROOT / "exp" / base / "oof.npy")
    ob = np.load(ROOT / "exp" / cand / "oof.npy")
    print(f"  OOF Spearman {spearmanr(oa, ob).statistic:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(float(x) for x in sys.argv[3:]))
