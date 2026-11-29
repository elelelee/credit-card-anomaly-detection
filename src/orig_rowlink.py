"""원본 행 연결 진단: 키 값으로 이은 원본 행의 라벨이 대회 라벨에 대해 무엇을 알려 주는가. 학습 없음.

S5E2(배낭 가격) 1위의 orig_price — 원본에서 키 열 값의 타깃 평균을 대회 행에 붙이기 — 가 통하려면
대회 행이 키 값을 거쳐 특정 원본 행과 이어져 있어야 한다. 세 가지를 잰다.

1. 연결: 연속형 6열 각각을 키로, 원본에 한 번만 나오는 값과 일치하는 대회 train 행을 그 원본 행에 잇고,
   다른 열이 그 원본 행과 같은 비율을 원본 행을 섞어 이었을 때와 비교한다.
2. 겉보기 신호: 연결된 원본 행이 사기인 대회 행과 정상인 대회 행의 사기율.
3. 남는 몫: 키(단일 6개 + 연속형 × 나머지 열 조합)마다 열 둘(연결 여부, 연결된 원본 행의 라벨)을 만들어
   folds.csv fold마다 LR(logit(기준 OOF) + 두 열)을 맞춘 OOF AUC − LR(logit(기준 OOF)만).
   귀무 대조: 원본 라벨을 원본 행 사이에서 섞어 같은 스캔을 한 번 더 한다(키를 여럿 훑어 최댓값을 고른 효과).

    python src/orig_rowlink.py exp/<exp_id>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CONT = {"amount_usd": 2, "account_balance_usd": 2, "hours_since_last_txn": 2,
        "distance_from_home_km": 2, "velocity_score": 1, "merchant_risk_score": 1}


def main(exp_dir):
    exp_dir = Path(exp_dir)
    cfg = yaml.safe_load(open(exp_dir / "config.yaml", encoding="utf-8"))
    t0 = time.time()
    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    tr = pd.read_csv(ROOT / "data/raw/train.csv")
    og = pd.read_csv(ROOT / "data/raw/original/credit_card_fraud_2026.csv")
    folds = pd.read_csv(ROOT / "folds.csv")
    assert (folds["id"].to_numpy() == tr["id"].to_numpy()).all()
    fold = folds["fold"].to_numpy()
    y = tr["is_fraud"].to_numpy().astype(np.int8)
    yo = og["is_fraud"].to_numpy().astype(np.int8)
    feats = [c for c in tr.columns if c not in ("id", "is_fraud")]
    other = [c for c in feats if c not in CONT]

    # 열마다 대회·원본에 같은 정수 코드. 연속형은 소수 자리를 정수로 바꿔 부동소수 오차를 없앤다
    kt, ko = {}, {}
    for c in feats:
        if c in CONT:
            kt[c] = np.round(tr[c].to_numpy(np.float64) * 10 ** CONT[c]).astype(np.int64)
            ko[c] = np.round(og[c].to_numpy(np.float64) * 10 ** CONT[c]).astype(np.int64)
        else:
            codes = pd.factorize(pd.concat([tr[c], og[c]], ignore_index=True).astype(str))[0]
            kt[c], ko[c] = codes[: len(tr)], codes[len(tr):]

    def link(cols):
        """원본에 한 번만 나오는 키와 일치하는 대회 행 → 그 원본 행 번호 (없으면 -1)."""
        it = pd.MultiIndex.from_arrays([kt[c] for c in cols])
        io = pd.MultiIndex.from_arrays([ko[c] for c in cols])
        s = pd.Series(np.arange(len(og)), index=io)[~io.duplicated(keep=False)]
        pos = s.reindex(it).to_numpy()
        return np.where(np.isnan(pos), -1, pos).astype(np.int64)

    rng = np.random.default_rng(cfg["seed"])
    out("== 1. 단일 키 연결: 다른 열이 연결된 원본 행과 같은 비율 (실제 / 원본 행을 섞어 이었을 때) ==")
    agree = {}
    for c in CONT:
        idx = link([c])
        m = idx >= 0
        li = idx[m]
        sh = rng.permutation(li)
        rows = []
        for o in feats:
            if o == c:
                continue
            a, b = kt[o][m], ko[o]
            rows.append((o, float((a == b[li]).mean()), float((a == b[sh]).mean())))
        rows.sort(key=lambda t: -(t[1] - t[2]))
        agree[c] = {"linked": int(m.sum()), "top": rows[:4]}
        top = ", ".join(f"{o} {s:.1%}/{b:.1%}" for o, s, b in rows[:4])
        out(f"{c}: 연결 {m.sum():,}행 ({m.mean():.1%}) · 차이 큰 열 {top}")

    out("\n== 2. 겉보기 신호: 연결된 원본 행의 라벨별 대회 사기율 ==")
    for c in CONT:
        idx = link([c])
        m = idx >= 0
        lab, yt = yo[idx[m]], y[m]
        if (lab == 1).sum() == 0:
            out(f"{c}: 연결 {m.sum():,}행 · 원본 사기 행에 연결 0행")
            continue
        out(f"{c}: 원본 사기 행에 연결 {(lab == 1).sum():,}행 사기율 {yt[lab == 1].mean():.2%} · "
            f"원본 정상 행에 연결 {(lab == 0).sum():,}행 {yt[lab == 0].mean():.2%}")

    p = np.load(ROOT / cfg["base_oof"]).astype(np.float64)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    z = np.log(pc / (1 - pc))

    def cv_auc(X):
        pred = np.zeros(len(y))
        for k in range(5):
            m = fold == k
            lr = LogisticRegression(C=1.0, max_iter=200)
            lr.fit(X[~m], y[~m])
            pred[m] = lr.decision_function(X[m])
        return roc_auc_score(y, pred), np.array([roc_auc_score(y[fold == k], pred[fold == k]) for k in range(5)])

    base, base_f = cv_auc(z[:, None])
    out(f"\n== 3. 남는 몫 (기준 OOF {cfg['base_oof']}: AUC {roc_auc_score(y, p):.5f} · 대조 LR {base:.5f}) ==")
    keys = [[c] for c in CONT] + [[c, o] for c in CONT for o in other]
    yo_null = rng.permutation(yo)
    res = {"real": [], "null": []}
    for cols in keys:
        idx = link(cols)
        lk = (idx >= 0).astype(np.float64)
        if lk.sum() < cfg["min_linked"]:
            continue
        for name, lab_src in (("real", yo), ("null", yo_null)):
            lab = np.where(idx >= 0, lab_src[np.maximum(idx, 0)], 0).astype(np.float64)
            a, fa = cv_auc(np.column_stack([z, lk, lab]))
            res[name].append({"key": "+".join(cols), "linked": int(lk.sum()), "linked_fraud": int(lab.sum()),
                              "delta": float(a - base), "folds_up": int((fa > base_f).sum())})
    for name in ("real", "null"):
        r = sorted(res[name], key=lambda t: -t["delta"])
        d = np.array([t["delta"] for t in r])
        out(f"[{'실제 원본 라벨' if name == 'real' else '귀무: 원본 라벨 섞음'}] 키 {len(r)}개 · 양수 {int((d > 0).sum())}개 · "
            f"최대 {d.max():+.6f} · 중앙값 {np.median(d):+.6f} · 최소 {d.min():+.6f}")
        for t in r[:5]:
            out(f"  {t['key']:<45} 연결 {t['linked']:>8,} · 원본 사기 {t['linked_fraud']:>6,} · "
                f"{t['delta']:+.6f} ({t['folds_up']}/5)")
    minutes = (time.time() - t0) / 60
    out(f"\n{minutes:.1f}분")
    (exp_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"exp_id": cfg["exp_id"], "base_oof_auc": float(roc_auc_score(y, p)), "base_lr_auc": float(base),
               "agreement": agree, "scan": res, "minutes": minutes},
              open(exp_dir / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
