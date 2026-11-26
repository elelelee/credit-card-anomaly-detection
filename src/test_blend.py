"""OOF가 없는 예측 파일이 낀 test 쪽 고정 가중 결합: 순위 logit의 가중 평균 뒤 사기 0건 구간 후처리.

실행: python src/test_blend.py exp/<exp_id>/config.yaml
config 키: exp_id, pipeline, members: [{name, weight, exp: <exp_id> | file: <ROOT 기준 CSV 경로>, oof_proxy: <exp_id>(선택)}, ...],
  zones: src/zone.py와 같은 형식(선택)
산출물: exp/<exp_id>/{pred.npy, metrics.json}, sub/<exp_id>.csv. oof.npy는 만들지 않는다 — 이 파일의 OOF가 아니기 때문이다

가중치는 config에 적은 고정값이고 여기서 맞추지 않는다. 멤버 중 OOF가 없는 공개 제출 파일(file)은 test 예측만 있어
결합의 OOF AUC를 낼 수 없다. 대신 `oof_proxy`(그 파일과 가장 닮은, OOF가 있는 실험)를 적으면 같은 가중치로 섞은
대리 OOF AUC를 metrics에 `proxy_oof`로 남긴다. 대리값은 이 결합의 검증 점수가 아니라 크기 가늠용이다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import logit
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RAW, ROOT, load_folds, load_target, load_test_ids  # noqa: E402
from metric import competition_metric  # noqa: E402
from zone import push_down, zone_mask  # noqa: E402


def rank_logit(v):
    return logit((rankdata(v) - 0.5) / len(v))


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id, zones = config_path.parent, cfg["exp_id"], cfg.get("zones", [])
    assert exp_dir.name == exp_id
    members, test_ids = cfg["members"], load_test_ids()
    w = np.array([m["weight"] for m in members], np.float64)
    assert abs(w.sum() - 1) < 1e-9, "가중치 합은 1"

    preds = []
    for m in members:
        if "exp" in m:
            p = np.load(ROOT / "exp" / m["exp"] / "pred.npy").astype(np.float64)
        else:
            d = pd.read_csv(ROOT / m["file"])
            assert (d["id"].to_numpy() == test_ids).all(), f"id 순서가 다르다: {m['file']}"
            p = d["is_fraud"].to_numpy(np.float64)
        assert len(p) == len(test_ids) and np.isfinite(p).all()
        preds.append(p)
    z = sum(wi * rank_logit(p) for wi, p in zip(w, preds))
    pred = (rankdata(z) - 0.5) / len(z)  # 순위 비율(0~1). AUC는 순서만 본다

    y, fold = load_target()
    cols = sorted({c for zn in zones for c in zn.get("cols", [zn.get("col")])})
    metrics = dict(exp_id=exp_id, oof_auc=None, note="test 쪽 고정 가중 결합. OOF 없는 멤버가 있어 OOF AUC를 낼 수 없다",
                   members=[{k: m[k] for k in m} for m in members])
    if zones:
        tr = pd.read_csv(RAW / "train.csv", usecols=["id"] + cols)
        te = pd.read_csv(RAW / "test.csv", usecols=["id"] + cols)
        assert (tr["id"].to_numpy() == load_folds()["id"].to_numpy()).all() and (te["id"].to_numpy() == test_ids).all()
        m_te, cuts = zone_mask(te, y, tr, zones)
        pred = push_down(pred, m_te)
        metrics["test_zone"] = dict(rows=int(m_te.sum()), cuts=cuts)
    metrics["test_spearman"] = {m["name"]: round(float(spearmanr(pred, p).statistic), 5) for m, p in zip(members, preds)}

    # 대리 OOF: OOF가 있는 실험으로 file 멤버를 대신해 같은 가중치로 섞는다 (구간 경계는 zone.py처럼 바깥 fold마다 다시 정한다)
    src = [m.get("exp") or m.get("oof_proxy") for m in members]
    if all(src):
        oofs = [np.load(ROOT / "exp" / s / "oof.npy").astype(np.float64) for s in src]
        zo = sum(wi * rank_logit(o) for wi, o in zip(w, oofs))
        po = (rankdata(zo) - 0.5) / len(zo)
        n_folds = int(fold.max()) + 1
        if zones:
            m_oof = np.zeros(len(y), bool)
            for f in range(n_folds):
                fit, sc = fold != f, fold == f
                m_oof[np.flatnonzero(sc)] = zone_mask(tr[sc], y[fit], tr[fit], zones)[0]
            po = push_down(po, m_oof)
        metrics["proxy_oof"] = dict(sources=src, auc=round(competition_metric(y, po), 5),
                                    fold_auc=[round(competition_metric(y[fold == k], po[fold == k]), 5) for k in range(n_folds)],
                                    member_auc=[round(competition_metric(y, o), 5) for o in oofs])

    np.save(exp_dir / "pred.npy", pred.astype(np.float32))
    (ROOT / "sub").mkdir(exist_ok=True)
    pd.DataFrame({"id": test_ids, "is_fraud": pred}).to_csv(ROOT / "sub" / f"{exp_id}.csv", index=False)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
