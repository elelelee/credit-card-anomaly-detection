"""학습 곡선(iteration별 AUC·logloss) 정리와 plot.

라이브러리마다 기록 형식이 달라 여기서 같은 모양으로 맞춘다:
{"train_auc" | "valid_auc" | "train_logloss" | "valid_logloss": (iteration 배열, 값 배열)}
iteration은 1부터 센다. 없는 곡선은 키가 빠진다 (예: CatBoost는 학습셋 AUC를 계산하지 않는다).
"""
from pathlib import Path

import numpy as np


def _xy(values, total=None, period=1):
    y = np.asarray(values, dtype=np.float64)
    if total is None or len(y) == total:
        return np.arange(1, len(y) + 1), y
    # period마다 기록하고 마지막 iteration을 한 번 더 기록한 경우 (CatBoost metric_period)
    x = np.r_[1 + period * np.arange(len(y) - 1), total]
    return x, y


def from_lgbm(r):
    return {"train_auc": _xy(r["train"]["auc"]), "valid_auc": _xy(r["valid"]["auc"]),
            "train_logloss": _xy(r["train"]["binary_logloss"]), "valid_logloss": _xy(r["valid"]["binary_logloss"])}


def from_xgb(r):
    tr, va = r["validation_0"], r["validation_1"]
    return {"train_auc": _xy(tr["auc"]), "valid_auc": _xy(va["auc"]),
            "train_logloss": _xy(tr["logloss"]), "valid_logloss": _xy(va["logloss"])}


def from_cat(r, period):
    total = max(len(v) for part in r.values() for v in part.values())  # 매 iteration 기록된 곡선의 길이
    return {"valid_auc": _xy(r["validation"]["AUC"]),
            "train_logloss": _xy(r["learn"]["Logloss"], total, period),
            "valid_logloss": _xy(r["validation"]["Logloss"], total, period)}


def save(fold_curves, path):
    """fold별 곡선을 npz 하나로 저장한다. 키는 f{fold}_{곡선}_{x|y}."""
    arrays = {}
    for k, c in enumerate(fold_curves):
        for name, (x, y) in (c or {}).items():
            arrays[f"f{k}_{name}_x"] = x
            arrays[f"f{k}_{name}_y"] = y
    np.savez_compressed(path, **arrays)


def load(path):
    """save()로 저장한 npz를 fold별 곡선 목록으로 되돌린다."""
    d = np.load(path)
    folds = {}
    for key in d.files:
        f, rest = key.split("_", 1)
        name, axis = rest.rsplit("_", 1)
        folds.setdefault(int(f[1:]), {}).setdefault(name, {})[axis] = d[key]
    return [{n: (v["x"], v["y"]) for n, v in folds[k].items()} for k in sorted(folds)]


def _ylim(ax, series, x0, pad=0.08):
    """x0 이후 구간의 값만으로 y축 범위를 잡는다."""
    vals = np.concatenate([y[x >= x0] for x, y in series if np.any(x >= x0)])
    lo, hi = vals.min(), vals.max()
    span = hi - lo or abs(hi) * 0.01 or 1e-3
    ax.set_ylim(lo - span * pad, hi + span * pad)


def plot(fold_curves, best_iters, title, path, start_frac=0.5):
    """2×2: 위 = 검증 AUC · 학습 대 검증 AUC, 아래 = 검증 logloss · 학습 대 검증 logloss.
    점선 = 학습셋, 점 = best iteration. 검증만 그린 왼쪽 칸은 학습셋 곡선에 y축이 눌리지 않게 따로 확대한다.

    초반 급상승 구간을 넣으면 y축이 눌려 평평한 구간의 차이가 안 보이므로,
    fold best iteration 중 가장 이른 것의 start_frac배부터 그리고 y축도 그 구간 값으로 잡는다.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 2, figsize=(14, 8.4))
    axes = grid.ravel()  # 0 검증 AUC, 1 AUC 비교, 2 검증 logloss, 3 logloss 비교
    colors = plt.cm.tab10.colors
    x0 = max(1, int(start_frac * min(best_iters)))  # NN은 epoch 수가 작아 1부터 허용
    xmax = 0
    groups = {0: [], 1: [], 2: [], 3: []}
    for k, (c, best) in enumerate(zip(fold_curves, best_iters)):
        if not c:
            continue
        col = colors[k % 10]
        x, y = c["valid_auc"]
        xmax = max(xmax, x[-1])
        axes[0].plot(x, y, color=col, lw=1, label=f"fold {k}")
        i = min(np.searchsorted(x, best), len(x) - 1)
        axes[0].plot(x[i], y[i], "o", color=col, ms=5)
        groups[0].append((x, y))
        axes[1].plot(x, y, color=col, lw=1)
        groups[1].append((x, y))
        if "train_auc" in c:
            axes[1].plot(*c["train_auc"], "--", color=col, lw=1)
            groups[1].append(c["train_auc"])
        if "valid_logloss" in c:
            xl, yl = c["valid_logloss"]
            axes[2].plot(xl, yl, color=col, lw=1)
            j = min(np.searchsorted(xl, best), len(xl) - 1)
            axes[2].plot(xl[j], yl[j], "o", color=col, ms=5)
            groups[2].append(c["valid_logloss"])
        for key, ls in [("valid_logloss", "-"), ("train_logloss", "--")]:
            if key in c:
                axes[3].plot(*c[key], ls, color=col, lw=1)
                groups[3].append(c[key])
        for ax in axes:
            ax.axvline(best, color=col, lw=0.5, ls=":")
    for j, ax in enumerate(axes):
        ax.set_xlim(x0, xmax)
        if groups[j]:
            _ylim(ax, groups[j], x0)
        ax.set_xlabel(f"iteration (boosting round / NN epoch, from {x0})")
        ax.grid(alpha=0.3)
    axes[0].set_title("valid AUC · dot = best iteration")
    axes[1].set_title("AUC: train (dashed) vs valid (solid)")
    axes[2].set_title("valid logloss · dot = best iteration")
    axes[3].set_title("logloss: train (dashed) vs valid (solid)")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    # 저장된 곡선으로 다시 그린다: uv run python src/curves.py exp/<exp_id>
    import json
    import sys

    import yaml

    d = Path(sys.argv[1])
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    stop = cfg["model"].get("early_stopping_metric", "auc")
    plot(load(d / "curves.npz"), m["iters"],
         f"{m['exp_id']} · seed {m['seeds'][0]['seed']} · stop on valid {stop} · OOF AUC {m['oof_auc']:.5f}",
         d / "curves.png")
    print(f"saved {d / 'curves.png'}")
