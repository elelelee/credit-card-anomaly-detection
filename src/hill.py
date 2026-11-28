"""힐 클라이밍(ensemble selection): 1단계 멤버와 2단계 메타의 예측을 다시 학습하지 않고 직접 가중 평균한다.

실행: python src/hill.py exp/<exp_id>/config.yaml
config 키:
- members: 후보로 넣을 1단계 멤버 exp_id 목록 (exp/<id>/oof.npy · pred.npy)
- members_from: [스택 exp_id, ...] — 그 스택 config의 members를 후보에 더한다 (겹치면 한 번만)
- metas_from: [스택 exp_id, ...] — 그 스택의 2단계 메타(meta_<이름>_oof.npy · _pred.npy)를 후보에 더한다. 이름은 '<스택 번호>:<메타>'
- runs: 후보 묶음과 탐색 설정을 바꿔 가며 잰다. run마다
    name, pool: members | metas | both, space: logit | rank, negative: true | false, steps: 걸음 수(기본 40)
- main: oof.npy · pred.npy로 남길 run 이름 (없으면 첫 run)
탐색은 blend.search_metas의 caruana다: 빈 조합에서 시작해 합친 점수의 AUC가 가장 높아지는 후보를 한 걸음에 하나씩 넣고(같은 후보를
여러 번 넣을 수 있다), 지나온 조합 중 AUC가 가장 높은 것을 쓴다. negative면 걸음마다 빼는 쪽도 잰다.
fold k에 쓰는 가중치는 나머지 fold 행으로만 고른다(nested) — OOF AUC가 고르는 일로 부풀려지지 않는다. test에는 전체 행으로 고른 가중치를 쓴다.
산출물: exp/<exp_id>/{<run>_oof.npy, <run>_pred.npy, oof.npy, pred.npy, metrics.json}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import search_metas  # noqa: E402
from data import load_target  # noqa: E402
from metric import competition_metric  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_candidates(cfg):
    """(이름, 종류, oof 경로, pred 경로) 목록. 종류는 member 또는 meta."""
    ids = list(cfg.get("members", []))
    for sid in cfg.get("members_from", []):
        scfg = yaml.safe_load((ROOT / "exp" / sid / "config.yaml").read_text(encoding="utf-8"))
        ids += scfg["members"]
    ids = list(dict.fromkeys(ids))
    cands = [(i, "member", ROOT / "exp" / i / "oof.npy", ROOT / "exp" / i / "pred.npy") for i in ids]
    for sid in cfg.get("metas_from", []):
        scfg = yaml.safe_load((ROOT / "exp" / sid / "config.yaml").read_text(encoding="utf-8"))
        for m in scfg["metas"]:
            d = ROOT / "exp" / sid
            cands.append((f"{sid.split('-')[0]}:{m['name']}", "meta", d / f"meta_{m['name']}_oof.npy", d / f"meta_{m['name']}_pred.npy"))
    missing = [str(p) for _, _, o, t in cands for p in (o, t) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"후보 예측 파일이 없다: {missing[:5]} (모두 {len(missing)}개)")
    return cands


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir = config_path.parent
    assert cfg["exp_id"] == exp_dir.name, "config의 exp_id와 디렉토리명이 다르다"
    y, fold = load_target()
    cands = load_candidates(cfg)
    O = np.stack([np.load(o).astype(np.float32) for _, _, o, _ in cands])
    T = np.stack([np.load(t).astype(np.float32) for _, _, _, t in cands])
    assert O.shape[1] == len(y), "oof 행 수가 train과 다르다"
    kinds = np.array([k for _, k, _, _ in cands])
    names = [n for n, _, _, _ in cands]
    print(f"후보 {len(cands)}개 (멤버 {int((kinds == 'member').sum())} · 메타 {int((kinds == 'meta').sum())})", flush=True)

    out, main_run = {"exp_id": cfg["exp_id"], "n_candidates": len(cands), "runs": {}}, cfg.get("main") or cfg["runs"][0]["name"]
    for r in cfg["runs"]:
        t0 = time.time()
        sel = np.ones(len(cands), bool) if r["pool"] == "both" else kinds == {"members": "member", "metas": "meta"}[r["pool"]]
        idx = np.flatnonzero(sel)
        oof, pred, info = search_metas(O[idx], T[idx], y, fold, "caruana", [names[i] for i in idx],
                                       steps=int(r.get("steps", 40)), negative=bool(r.get("negative", False)), space=r.get("space", "logit"))
        fa = [round(float(competition_metric(y[fold == k], oof[fold == k])), 5) for k in range(int(fold.max()) + 1)]
        res = {"pool": r["pool"], "space": r.get("space", "logit"), "negative": bool(r.get("negative", False)), "steps": int(r.get("steps", 40)),
               "n_candidates": int(len(idx)), "oof_auc": round(float(competition_metric(y, oof)), 5), "fold_auc": fa,
               "fold_std": round(float(np.std(fa)), 5), "selected": info["selected"], "selected_auc_all_rows": info["selected_auc_all_rows"],
               "fold_selected": info["fold_selected"], "kept_folds": {k: v for k, v in info["kept_folds"].items() if v},
               "seconds": round(time.time() - t0, 1)}
        out["runs"][r["name"]] = res
        np.save(exp_dir / f"{r['name']}_oof.npy", oof.astype(np.float32))
        np.save(exp_dir / f"{r['name']}_pred.npy", pred.astype(np.float32))
        if r["name"] == main_run:
            np.save(exp_dir / "oof.npy", oof)
            np.save(exp_dir / "pred.npy", pred)
            out.update(oof_auc=res["oof_auc"], fold_auc=fa, fold_std=res["fold_std"], main=main_run)
        print(f"{r['name']}: OOF AUC {res['oof_auc']:.5f} · fold {fa} · 고른 후보 {len(res['selected'])}개 · {res['seconds']}s", flush=True)
        print(f"    {res['selected']}", flush=True)
        (exp_dir / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
