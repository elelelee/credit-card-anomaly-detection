"""진단: 한 멤버의 입력 열들이 얼마나 겹치는지 (순위 상관·VIF·고유값). 학습 없음.

config (exp/<exp_id>/config.yaml):
  exp_id: <exp_id>
  source: exp/<member>/config.yaml   # 입력을 볼 멤버. features·target_enc·feature_keep을 그대로 쓴다
  columns: exp/<member>/features.txt # 그 멤버가 실제로 쓴 열 목록
  fold: 0                            # 이 fold의 학습 행에서 잰다 (target encoding은 이 fold 규칙으로 계산)
  sample: 200000                     # 상관을 잴 학습 행 표본 수
  seed: 0

순위 상관(Spearman)을 쓰는 것은 신경망 입력이 분위수 변환·표준화를 거치기 때문이다. 범주 열은 뺀다.
출력: exp/<exp_id>/report.txt, metrics.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load_features, load_folds, load_test_ids  # noqa: E402
from features import add_features, select_features  # noqa: E402


def member_matrix(src, cols, k):
    """멤버 config대로 피처를 만들고 fold k 학습 행의 cols 열을 돌려준다."""
    X, y, fold, X_te, cat_cols = load_features(src.get("data", "train"))
    te = None
    if "target_enc" in src:
        from target_enc import NestedTE

        both = pd.concat([X, X_te], ignore_index=True)
        ids = np.r_[load_folds()["id"].to_numpy(), load_test_ids()]
        te = NestedTE(both, y, fold, src["target_enc"].get("smooth", 30.0), ids=ids)
        del both
    X, X_te, cat_cols, col_group = add_features(X, X_te, cat_cols, src.get("features", "raw"), return_groups=True)
    del X_te
    keep = None
    if "feature_keep" in src:
        keep = set(select_features(pd.read_csv(ROOT / src["feature_keep"]["from"]), src["feature_keep"]))
    tr = np.where(fold != k)[0]
    parts = [X.iloc[tr][[c for c in cols if c in X.columns]].reset_index(drop=True)]
    del X
    if te is not None:
        T_tr, _, _ = te.fold_features(k, keep)
        col_group.update({c: "te" for c in te.columns})
        parts.append(T_tr[[c for c in cols if c in T_tr.columns]])
    M = pd.concat(parts, axis=1)
    missing = [c for c in cols if c not in M.columns]
    assert not missing, f"열 목록에 있는데 만들어지지 않은 열: {missing[:10]}"
    return M[cols], set(cat_cols), col_group


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir = config_path.parent
    src = yaml.safe_load((ROOT / cfg["source"]).read_text(encoding="utf-8"))
    cols = [c.strip() for c in (ROOT / cfg["columns"]).read_text(encoding="utf-8").splitlines() if c.strip()]
    M, cat_cols, col_group = member_matrix(src, cols, int(cfg.get("fold", 0)))
    num = [c for c in cols if c not in cat_cols and M[c].nunique() > 1]
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    n = min(int(cfg.get("sample", 200_000)), len(M))
    S = M.iloc[rng.choice(len(M), n, replace=False)][num].astype("float64")
    del M
    S = S.fillna(S.median())
    R = S.rank().corr().to_numpy()
    grp = np.array([col_group.get(c, "raw") for c in num])
    iu = np.triu_indices(len(num), 1)
    a = np.abs(R[iu])
    same = grp[iu[0]] == grp[iu[1]]
    lines, out = [], {"n_cols": len(cols), "n_numeric": len(num), "n_rows": n}
    lines.append(f"열 {len(cols)}개 중 수치 {len(num)}개 · 쌍 {len(a)}개 · 표본 {n}행 (fold {cfg.get('fold', 0)} 학습 행)")
    for t in (0.8, 0.9, 0.95, 0.99):
        hit = a > t
        cols_in = len(set(iu[0][hit]) | set(iu[1][hit]))
        out[f"pairs_gt_{t}"], out[f"cols_gt_{t}"] = int(hit.sum()), cols_in
        lines.append(f"|rho|>{t}: 쌍 {int(hit.sum())} (같은 그룹 {int((hit & same).sum())}, "
                     f"다른 그룹 {int((hit & ~same).sum())}), 걸린 열 {cols_in}")
    lines.append("가장 겹치는 쌍:")
    for i in np.argsort(-a)[:25]:
        lines.append(f"  {a[i]:.4f}  {num[iu[0][i]]} [{grp[iu[0][i]]}] ~ {num[iu[1][i]]} [{grp[iu[1][i]]}]")
    ev = np.linalg.eigvalsh(R)
    out.update(eig_min=float(ev.min()), eig_max=float(ev.max()), cond=float(ev.max() / max(ev.min(), 1e-12)),
               eig_lt_0_01=int((ev < 0.01).sum()), eig_lt_0_05=int((ev < 0.05).sum()))
    lines.append(f"상관행렬 고유값 최소 {ev.min():.2e} · 최대 {ev.max():.1f} · 조건수 {out['cond']:.2e} · "
                 f"0.01 미만 {out['eig_lt_0_01']}개 · 0.05 미만 {out['eig_lt_0_05']}개")
    vif = np.diag(np.linalg.pinv(R))  # 순위 상관행렬로 잰 VIF
    out.update({f"vif_gt_{t}": int((vif > t).sum()) for t in (10, 100, 1000)})
    lines.append(f"VIF>10 {out['vif_gt_10']}개 · >100 {out['vif_gt_100']}개 · >1000 {out['vif_gt_1000']}개")
    for i in np.argsort(-vif)[:15]:
        lines.append(f"  VIF {vif[i]:.0f}  {num[i]} [{grp[i]}]")
    D = 1 - np.abs(R)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "average")
    for t in (0.9, 0.95):
        out[f"clusters_avg_gt_{t}"] = int(fcluster(Z, 1 - t, "distance").max())
        lines.append(f"평균 |rho|>{t}로 묶은 군집: {out[f'clusters_avg_gt_{t}']}개 (열 {len(num)}개)")
    lines.append("그룹별 수치 열 수: " + ", ".join(f"{g} {c}" for g, c in pd.Series(grp).value_counts().items()))
    (exp_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (exp_dir / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
