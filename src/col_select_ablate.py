"""419: MLP 계열 모델마다 입력 열을 고르는 backward 선택 (지우기 중요도 + 재학습 확인). 사용자 결정 2026-11-29 — "모델별로".

413(src/col_select.py)은 PLE MLP 127벌을 한 텐서 묶음으로 학습해 열마다 '뺀 모델'을 직접 학습했다. TabM(이미 MLP 32개 묶음)·pytabkit 모델
(ResNet·MLP-PLR·RealMLP)·DCN·DeepFM·DenseLight는 그렇게 묶을 수 없고, 열마다 다시 학습하면 한 라운드에 수 시간이 든다. 그래서 라운드마다:
1. 지금 남은 열로 모델을 한 번 학습한다(멤버 config의 모델 설정 그대로, seed 하나, 멈춤은 holdout — 413·train.py와 같은 holdout 행).
2. 학습된 모델에 holdout을 넣되 열 하나만 학습 행 대푯값(수치는 중앙값, 범주는 최빈값)으로 바꿔 예측하고, holdout logloss의 변화 Δ_c를 잰다
   (지우기 중요도 — 다시 학습하지 않는다). Δ_c < 0이면 그 열을 지운 쪽이 holdout에서 낫다.
3. Δ가 음수인 열을 작은 순으로 최대 max_drop_per_round개 빼되, 순위 상관 군집(평균 연결 |ρ| > cluster_rho)마다 하나까지만 뺀다(413과 같다).
4. 다음 라운드에서 줄인 열로 다시 학습한 기준 logloss가 직전보다 조금이라도 나빠지면(revert_if_worse) 직전에 뺀 열을 되돌리고 멈춘다.
   빼는 결정은 이렇게 매번 재학습으로 확인한다. 뺄 열이 없거나 max_rounds에 닿아도 멈춘다.
바깥 fold마다 그 fold의 학습 행 안에서만 고른다(nested). test refit용 열은 다섯 fold 선택의 과반(full_rule majority).

확인용 holdout (config check_holdout, 2026-11-30 사용자 결정 — `425`부터): 고르는 holdout(A — 멈춤 시점·지우기 중요도)과 겹치지 않게 B를 더 떼고,
4의 '나빠지면 되돌리기'를 B의 check_metric(auc 기본 — 대회 지표)으로 판단한다. B는 고르는 데 쓰지 않는다. max_rounds 라운드에서 뺀 열도 모델을
한 번 더 학습해 같은 확인을 거친다. 자세한 이유는 src/col_select.py 머리말. check_holdout이 없으면 이전(419)과 같다.

config (exp/<exp_id>/<칸>/config.yaml): member, seed, holdout, check_holdout, check_metric, max_drop_per_round, cluster_rho, max_rounds,
revert_if_worse, parts, full_rule
출력: cols_fold<k>.txt·cols_full.txt, rounds.jsonl(라운드마다 열별 Δ), metrics.json, select.log
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from col_select import check_mask, clusters, holdout_mask, majority_full, member_data, part_data  # noqa: E402
from metric import competition_metric  # noqa: E402
from train import fit_predict, set_deterministic  # noqa: E402


def fill_values(X_fit, cat_cols):
    """열을 '지울' 때 넣는 학습 행 대푯값: 수치는 중앙값, 범주는 최빈값."""
    out = {}
    for c in X_fit.columns:
        if c in cat_cols:
            out[c] = X_fit[c].mode().iloc[0]
        else:
            v = X_fit[c].median()
            out[c] = 0.0 if pd.isna(v) else float(v)
    return out


def ablation_deltas(predict, X_hold, y_hold, base_ll, fills, cat_cols):
    """열마다 그 열만 대푯값으로 바꾼 holdout의 logloss − 원래 logloss."""
    d = {}
    Xa = X_hold.copy()
    for c in X_hold.columns:
        orig = Xa[c]
        if c in cat_cols:
            Xa[c] = pd.Categorical([fills[c]] * len(Xa), categories=orig.cat.categories)
        else:
            Xa[c] = np.full(len(Xa), fills[c], dtype=orig.dtype if orig.dtype.kind == "f" else np.float32)
        d[c] = float(log_loss(y_hold, np.clip(predict(Xa), 1e-15, 1 - 1e-15))) - base_ll
        Xa[c] = orig
    return d


def select_part(part, X_tr, y_tr, cat_cols, mcfg, scfg, log, rounds_f):
    seed = int(scfg["seed"])
    h = holdout_mask(y_tr, seed, part, float(scfg.get("holdout", 0.1)))
    b = check_mask(y_tr, h, seed, part, float(scfg["check_holdout"])) if scfg.get("check_holdout") else np.zeros(len(y_tr), bool)
    X_fit, X_hold = X_tr.iloc[np.flatnonzero(~h & ~b)], X_tr.iloc[np.flatnonzero(h)]
    y_fit, y_hold = y_tr[~h & ~b], y_tr[h]
    chk = bool(b.any())
    X_chk, y_chk = (X_tr.iloc[np.flatnonzero(b)], y_tr[b]) if chk else (None, None)
    use_auc = scfg.get("check_metric", "auc") == "auc"
    if chk:
        log(f"  {part}: 학습 {int((~h & ~b).sum()):,}행 · 고르는 holdout A {int(h.sum()):,}행 · 확인 holdout B {int(b.sum()):,}행 "
            f"(사기 {int(y_chk.sum())}) · 확인 지표 B {scfg.get('check_metric', 'auc')}")
    num = [c for c in X_fit.columns if c not in cat_cols]
    samp = X_fit[num].sample(n=min(200_000, len(X_fit)), random_state=seed)
    cl = clusters(samp.fillna(samp.median()).to_numpy(np.float64), num, list(cat_cols), float(scfg.get("cluster_rho", 0.9)), seed)
    fills = fill_values(X_fit, cat_cols)
    active = list(X_tr.columns)
    prev, hist = None, []  # prev = (직전 기준 logloss, 직전 열 목록, 직전에 뺀 열, 직전 B (logloss, AUC))
    max_r = int(scfg.get("max_rounds", 4))
    for r in range(1, max_r + (2 if chk else 1)):
        t0 = time.time()
        verify_only = r > max_r  # max_rounds 라운드에서 뺀 열을 확인만 한다
        if verify_only and prev is None:
            break
        cc = [c for c in cat_cols if c in active]
        o = None if verify_only else {"want_predictor": True}
        p_hold, p_chk, it, _ = fit_predict(mcfg, seed, X_fit[active], y_fit, X_hold[active], y_hold,
                                           X_chk[active] if chk else X_hold[active].iloc[:2], cc, out=o)
        base = float(log_loss(y_hold, np.clip(p_hold, 1e-15, 1 - 1e-15)))
        base_auc = float(competition_metric(y_hold, p_hold))
        bchk = (float(log_loss(y_chk, np.clip(p_chk, 1e-15, 1 - 1e-15))), float(competition_metric(y_chk, p_chk))) if chk else None
        if chk and prev is not None:
            worse = bchk[1] < prev[3][1] if use_auc else bchk[0] > prev[3][0]
        else:
            worse = prev is not None and base > prev[0]
        if scfg.get("revert_if_worse") and prev is not None and worse:
            rec = dict(part=str(part), round=r, n_active=len(active), base_logloss=base, base_auc=base_auc, base_iters=it,
                       reverted=prev[2], prev_base_logloss=prev[0], dropped=[], minutes=round((time.time() - t0) / 60, 2))
            if chk:
                rec.update(check_logloss=bchk[0], check_auc=bchk[1], prev_check_logloss=prev[3][0], prev_check_auc=prev[3][1])
            hist.append(rec)
            with open(rounds_f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            what = (f"B AUC {bchk[1]:.5f} < 직전 {prev[3][1]:.5f}" if use_auc else f"B logloss {bchk[0]:.6f} > 직전 {prev[3][0]:.6f}") \
                if chk else f"기준 logloss {base:.6f} > 직전 {prev[0]:.6f}"
            log(f"  {part} 라운드 {r}: {what} → 직전에 뺀 {len(prev[2])}열을 되돌리고 멈춘다 · {rec['minutes']}분")
            active = prev[1]
            break
        if verify_only:
            rec = dict(part=str(part), round=r, n_active=len(active), base_logloss=base, base_auc=base_auc, base_iters=it, verify_only=True,
                       check_logloss=bchk[0], check_auc=bchk[1], prev_check_logloss=prev[3][0], prev_check_auc=prev[3][1], dropped=[],
                       minutes=round((time.time() - t0) / 60, 2))
            hist.append(rec)
            with open(rounds_f, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"  {part} 라운드 {r}: B AUC {bchk[1]:.5f} (직전 {prev[3][1]:.5f}) → 마지막에 뺀 {len(prev[2])}열을 남긴다 · {rec['minutes']}분")
            break
        d = ablation_deltas(o["predictor"], X_hold[active], y_hold, base, fills, cc)
        cand = sorted((c for c in active if d[c] < 0), key=lambda c: d[c])
        drop, used = [], set()
        for c in cand:
            if cl[c] in used:
                continue
            drop.append(c)
            used.add(cl[c])
            if len(drop) >= int(scfg.get("max_drop_per_round", 15)):
                break
        rec = dict(part=str(part), round=r, n_active=len(active), base_logloss=base, base_auc=base_auc, base_iters=it,
                   n_below_zero=len(cand), dropped=drop, delta={c: round(v, 7) for c, v in sorted(d.items(), key=lambda t: t[1])},
                   cluster={c: cl[c] for c in active}, minutes=round((time.time() - t0) / 60, 2))
        if chk:
            rec.update(check_logloss=bchk[0], check_auc=bchk[1])
        hist.append(rec)
        with open(rounds_f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log(f"  {part} 라운드 {r}: 열 {len(active)}개 · 기준 logloss {base:.6f} (AUC {base_auc:.5f}, 반복 {it})"
            + (f" · B AUC {bchk[1]:.5f}" if chk else "") + f" · Δ<0 {len(cand)}개 · 뺌 {drop} · {rec['minutes']}분")
        if not drop:
            break
        prev = (base, list(active), list(drop), bchk)
        active = [c for c in active if c not in drop]
    return active, hist


def main(config_path):
    config_path = Path(config_path).resolve()
    exp_dir = config_path.parent
    scfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mcfg_all = yaml.safe_load((ROOT / scfg["member"]).read_text(encoding="utf-8"))
    mcfg = mcfg_all["model"]
    set_deterministic(scfg.get("deterministic", True))
    logf = open(exp_dir / "select.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    X, y, fold, cat_cols, te, keep = member_data(mcfg_all)
    summary = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8")) if (exp_dir / "metrics.json").exists() else {}
    for part in scfg.get("parts", [0, 1, 2, 3, 4, "full"]):
        out_f = exp_dir / f"cols_{'full' if part == 'full' else f'fold{part}'}.txt"
        if out_f.exists():
            log(f"{part}: {out_f.name}가 있어 건너뛴다")
            continue
        if part == "full" and scfg.get("full_rule") == "majority":
            summary["full"] = majority_full(exp_dir, X.columns, log)
        else:
            t0 = time.time()
            X_tr, y_tr = part_data(part, X, y, fold, te, keep)
            log(f"{part}: 학습 행 {len(X_tr):,} · 열 {X_tr.shape[1]}")
            active, hist = select_part(part, X_tr, y_tr, cat_cols, mcfg, scfg, log, exp_dir / "rounds.jsonl")
            cols = [c for c in X_tr.columns if c in set(active)]
            removed = [c for c in X_tr.columns if c not in set(active)]
            del X_tr
            out_f.write_text("\n".join(cols) + "\n", encoding="utf-8")
            summary[str(part)] = dict(n_start=len(cols) + len(removed), n_kept=len(cols), removed=removed, rounds=len(hist),
                                      minutes=round((time.time() - t0) / 60, 1))
            log(f"{part}: {len(cols) + len(removed)}열 → {len(cols)}열 · 뺀 열 {removed} · {summary[str(part)]['minutes']}분")
        (exp_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
