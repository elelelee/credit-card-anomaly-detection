"""사기 0건 구간 후처리: 기준 실험의 예측에서, train에 사기가 없는 구간의 행을 맨 아래로 보낸다.

실행: python src/zone.py exp/<exp_id>/config.yaml
config 키: exp_id, pipeline, base(기준 실험 exp_id), zones: [{col: 원본 컬럼, side: low | high} | {cols: [...], side: pareto_low}, ...]
  side low: col < (경계를 정하는 행의 사기 중 col 최솟값)인 행. high: col > (최댓값)인 행. 여러 개면 합집합
  side pareto_low: 경계를 정하는 행의 사기 어느 것에도 지배되지 않는 행 — 어떤 사기 f에 대해서도 "모든 열에서 f ≤ 행"이
    아닌 행. 열마다 값이 클수록 사기율이 오른다고 보는 단조 구간이다(bool은 True = 1). 열이 하나면 low와 같다
산출물: exp/<exp_id>/{oof.npy, pred.npy, metrics.json}, sub/<exp_id>.csv

경계는 라벨을 볼 수 있는 행으로만 정한다. OOF는 바깥 fold f마다 나머지 4개 fold의 사기로 경계를 정해 fold f 행에 적용하고
(nested), test는 train 전체의 사기로 정한다. 구간 안 행끼리의 순서와 구간 밖 행의 확률은 그대로 두고, 구간 안 행의 확률만
구간 밖 최솟값의 절반 아래로 옮긴다. AUC는 구간 안 음성이 사기보다 위에 있던 쌍만큼 오르고, 구간에 사기가 있으면 그만큼 내린다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RAW, ROOT, load_folds, load_target, load_test_ids  # noqa: E402
from metric import competition_metric  # noqa: E402

PT = 1e5  # 1점 = AUC 0.00001


def pareto_minimal(F):
    """점 집합 F(행 = 점)에서 다른 점에 지배되지 않는 점(모든 열에서 g ≤ f인 다른 g가 없는 f). 같은 점은 하나만 남긴다."""
    F = np.unique(F, axis=0)
    keep = np.ones(len(F), bool)
    for s in range(0, len(F), 256):
        blk = F[s:s + 256]
        dom = (F[None, :, :] <= blk[:, None, :]).all(-1)  # dom[i, j]: F[j]가 blk[i]를 지배하거나 같다
        dom[np.arange(len(blk)), np.arange(s, s + len(blk))] = False
        keep[s:s + len(blk)] = ~dom.any(1)
    return F[keep]


def pareto_free(X, F, chunk=4096):
    """X의 행 중 F의 어느 점에도 지배되지 않는(모든 열에서 f ≤ x인 f가 없는) 행."""
    out = np.zeros(len(X), bool)
    for s in range(0, len(X), chunk):
        out[s:s + chunk] = ~(F[None, :, :] <= X[s:s + chunk, None, :]).all(-1).any(1)
    return out


def zone_mask(df, y_fit, df_fit, zones):
    """df 행 중 구간에 드는 행. 경계는 df_fit(라벨 y_fit) 행의 사기로 정한다. 반환: (mask, 경계 목록)"""
    mask, cuts = np.zeros(len(df), bool), []
    for z in zones:
        if z["side"] == "pareto_low":
            F = pareto_minimal(df_fit[z["cols"]].to_numpy(np.float64)[y_fit == 1])
            mask |= pareto_free(df[z["cols"]].to_numpy(np.float64), F)
            cuts.append(int(len(F)))  # 경계를 이루는 사기 점 수
            continue
        v_fraud = df_fit[z["col"]].to_numpy()[y_fit == 1]
        if z["side"] == "low":
            t = float(v_fraud.min())
            mask |= df[z["col"]].to_numpy() < t
        elif z["side"] == "high":
            t = float(v_fraud.max())
            mask |= df[z["col"]].to_numpy() > t
        else:
            raise ValueError(f"side는 low 또는 high: {z['side']}")
        cuts.append(round(t, 6))
    return mask, cuts


def push_down(p, mask):
    """mask 행의 값을 나머지 행의 최솟값 절반 아래로 옮긴다. mask 안 순서는 유지한다."""
    q = p.astype(np.float64).copy()
    if mask.any():
        floor = q[~mask].min() * 0.5
        q[mask] = floor * rankdata(q[mask]) / (mask.sum() + 1)
    return q


def _logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id, zones = config_path.parent, cfg["exp_id"], cfg["zones"]
    assert exp_dir.name == exp_id

    y, fold = load_target()
    cols = sorted({c for z in zones for c in z.get("cols", [z.get("col")])})
    tr = pd.read_csv(RAW / "train.csv", usecols=["id"] + cols)
    te = pd.read_csv(RAW / "test.csv", usecols=["id"] + cols)
    assert (tr["id"].to_numpy() == load_folds()["id"].to_numpy()).all(), "train.csv와 folds.csv의 행 순서가 다르다"
    assert (te["id"].to_numpy() == load_test_ids()).all()
    n_folds = int(fold.max()) + 1

    base_oof = np.load(ROOT / "exp" / cfg["base"] / "oof.npy").astype(np.float64)
    base_pred = np.load(ROOT / "exp" / cfg["base"] / "pred.npy").astype(np.float64)

    m_oof, per_fold = np.zeros(len(y), bool), []
    for f in range(n_folds):
        fit, sc = fold != f, fold == f
        m, cuts = zone_mask(tr[sc], y[fit], tr[fit], zones)
        m_oof[np.flatnonzero(sc)] = m
        per_fold.append({"fold": f, "cuts": cuts, "zone_rows": int(m.sum()), "zone_frauds": int(y[sc][m].sum())})
    m_te, cuts_all = zone_mask(te, y, tr, zones)

    oof, pred = push_down(base_oof, m_oof), push_down(base_pred, m_te)

    def fold_auc(x):
        return np.array([competition_metric(y[fold == k], x[fold == k]) for k in range(n_folds)])

    a0, a1 = competition_metric(y, base_oof), competition_metric(y, oof)
    f0, f1 = fold_auc(base_oof), fold_auc(oof)
    # 기준이 구간 행을 어디에 두고 있었나: 기준 OOF 안 순위 비율, 구간 행보다 아래에 있던 사기 수
    u = (rankdata(base_oof) - 0.5) / len(base_oof)
    zmax = base_oof[m_oof].max() if m_oof.any() else -np.inf
    metrics = dict(
        exp_id=exp_id,
        base=cfg["base"],
        zones=zones,
        oof_auc=round(a1, 5),
        fold_auc=[round(a, 5) for a in f1],
        fold_std=round(float(np.std(f1)), 5),
        base_oof_auc=round(a0, 5),
        change=dict(pooled=round(PT * (a1 - a0), 2), fold=np.round(PT * (f1 - f0), 2).tolist(),
                    folds_up=int(((f1 - f0) > 0).sum())),
        oof_logloss=dict(base=round(_logloss(y, base_oof), 6), zone=round(_logloss(y, oof), 6)),
        oof_zone=dict(rows=int(m_oof.sum()), frauds=int(y[m_oof].sum()), per_fold=per_fold,
                      base_rank_pct=dict(mean=round(float(u[m_oof].mean()), 4), max=round(float(u[m_oof].max()), 4)),
                      frauds_below_top_zone_row=int(((base_oof < zmax) & (y == 1)).sum())),
        test_zone=dict(rows=int(m_te.sum()), cuts=cuts_all),
    )
    np.save(exp_dir / "oof.npy", oof.astype(np.float32))
    np.save(exp_dir / "pred.npy", pred.astype(np.float32))
    (ROOT / "sub").mkdir(exist_ok=True)
    pd.DataFrame({"id": load_test_ids(), "is_fraud": pred}).to_csv(ROOT / "sub" / f"{exp_id}.csv", index=False)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
