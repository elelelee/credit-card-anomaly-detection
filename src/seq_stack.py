"""지금 스택에서 시작해 1단계 후보를 하나씩 넣어 보며, 걸음마다 전체 스택(2단계 메타 전부 + 3단계)을 다시 맞춘다.
오르면 남기고 아니면 넘어간다 (사용자 제안 2026-11-28: "하나씩 넣어보면서 오르면 추가", "걍 다 맞추는 것이 좋다").

실행: python src/seq_stack.py exp/<exp_id>/config.yaml
config 키:
- base: 시작 스택 exp_id. 그 config(members·member_groups·metas·3단계 설정)를 그대로 가져온다
- candidates: 넣어 보는 순서대로 적은 1단계 멤버 목록
- groups: {<member_groups 이름>: [후보, ...]} — 후보를 넣을 묶음. 여기 없는 후보는 묶음에 넣지 않는다(풀 전체를 보는 메타만 본다)
- accept: {min_gain: 오른 것으로 볼 최소 OOF AUC 차(기본 0), min_folds_up: 오른 fold 수의 최소(기본 0)}
- gate: true면 시도마다 먼저 '지금 스택의 3단계가 고른 메타'만 맞춰 본다 (사용자 결정 2026-11-28: "fold 2번 이상 안 오르면
    그냥 중단하고 다음 스택"). 그 메타들 가운데 후보가 들어가 예측이 바뀐 것마다 지금 스택의 같은 메타보다 오른 fold 수를 세고,
    어느 메타도 min_folds_up에 못 미치면 나머지 메타와 3단계를 맞추지 않고 넘어간다. 스택 전체의 fold 점수는 3단계가 다른 fold의
    메타 예측으로 가중치를 고르기 때문에 메타를 전부 맞춘 뒤에야 나온다 — 그래서 중간 판정은 3단계가 실제로 쓰는 메타의 fold 점수로 한다
- passes: 후보 목록을 도는 최대 바퀴 수(기본 2). 한 바퀴에서 하나도 안 남으면 멈춘다. 넘어간 후보만 다시 본다
- keep_rejected: false(기본)면 넘어간 시도의 메타 예측 파일(meta_*·l3_*·oof·pred)을 지운다 — metrics.json·config.yaml·blend.log는 남는다
시도마다 exp/<exp_id>/t<번호>-<후보>/에 config를 쓰고 src/blend.py를 돌린다. 보는 멤버가 안 바뀐 메타는 지금까지 남긴 스택에서 재사용한다.
중단 뒤 다시 돌리면 trials.jsonl에 적힌 시도는 다시 돌리지 않는다.

주의: 오르는지를 바깥 fold의 OOF AUC로 본다(메타 전부를 fold 안에서 또 맞추면 5배가 든다). 시도 수가 많을수록 우연히 오른 시도가
섞이므로 마지막 OOF AUC는 유리한 쪽으로 치우친 값이다. accept의 문턱은 그 몫을 줄이려는 것이다.
산출물: exp/<exp_id>/trials.jsonl(시도마다 한 줄), metrics.json, 마지막에 남긴 스택의 oof.npy·pred.npy
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, load_target  # noqa: E402
from metric import competition_metric  # noqa: E402


def score(exp_id, y, fold):
    """스택의 OOF AUC(반올림 안 한 값)와 fold별 AUC."""
    o = np.load(ROOT / "exp" / exp_id / "oof.npy").astype(np.float64)
    return float(competition_metric(y, o)), [float(competition_metric(y[fold == k], o[fold == k])) for k in range(int(fold.max()) + 1)]


def fold_aucs(path, y, fold):
    o = np.load(path).astype(np.float64)
    return o, [float(competition_metric(y[fold == k], o[fold == k])) for k in range(int(fold.max()) + 1)]


def gate_metas(stack_id):
    """그 스택의 3단계(caruana, 전체 행)가 고른 메타 이름."""
    m = json.loads((ROOT / "exp" / stack_id / "metrics.json").read_text(encoding="utf-8"))
    return list(m["combine"]["level3_search"]["caruana"]["selected"])


def run_blend(tdir, only=None):
    with open(tdir / "blend.log", "a", encoding="utf-8") as fh:
        cmd = [sys.executable, str(ROOT / "src" / "blend.py"), str(tdir / "config.yaml")] + (["--only", ",".join(only)] if only else [])
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    if rc != 0:
        raise SystemExit(f"{tdir.name}: blend.py가 실패했다 (exit {rc}). {tdir / 'blend.log'}를 본다")


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id = config_path.parent, cfg["exp_id"]
    assert exp_dir.name == exp_id, "config의 exp_id와 디렉토리명이 다르다"
    y, fold = load_target()
    acc = cfg.get("accept") or {}
    min_gain, min_up = float(acc.get("min_gain", 0.0)), int(acc.get("min_folds_up", 0))
    group_of = {m: g for g, ms in (cfg.get("groups") or {}).items() for m in ms}
    cur_id = cfg["base"]
    cur_cfg = yaml.safe_load((ROOT / "exp" / cur_id / "config.yaml").read_text(encoding="utf-8"))
    cur_auc, cur_fold = score(cur_id, y, fold)
    log_path = exp_dir / "trials.jsonl"
    trials = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []
    for t in trials:  # 다시 돌릴 때: 남긴 시도를 차례로 따라가 지금 스택을 되살린다
        if t["accepted"]:
            cur_id, cur_auc, cur_fold = t["trial"], t["oof_auc"], t["fold_auc"]
            cur_cfg = yaml.safe_load((ROOT / "exp" / cur_id / "config.yaml").read_text(encoding="utf-8"))
    done = {(t["pass"], t["candidate"]) for t in trials}
    print(f"시작 스택 {cur_id}: OOF AUC {cur_auc:.6f} · 후보 {len(cfg['candidates'])}개 · 문턱 +{min_gain} · {min_up}/5", flush=True)

    for ps in range(1, int(cfg.get("passes", 2)) + 1):
        added = any(t["accepted"] for t in trials if t["pass"] == ps)
        for cand in cfg["candidates"]:
            if cand in cur_cfg["members"] or (ps, cand) in done:
                continue
            n = len(trials) + 1
            tid = f"{exp_id}/t{n:03d}-{cand.replace('/', '__')}"
            tdir = ROOT / "exp" / tid
            tdir.mkdir(parents=True, exist_ok=True)
            tcfg = json.loads(json.dumps(cur_cfg))
            tcfg["exp_id"] = tid
            tcfg["members"] = cur_cfg["members"] + [cand]
            if cand in group_of:
                tcfg["member_groups"][group_of[cand]] = cur_cfg["member_groups"][group_of[cand]] + [cand]
            tcfg["reuse"] = list(dict.fromkeys([cur_id, cfg["base"]]))
            (tdir / "config.yaml").write_text(yaml.safe_dump(tcfg, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")
            t0 = time.time()
            gate, passed = {}, True
            if cfg.get("gate"):  # 지금 스택의 3단계가 쓰는 메타만 먼저 맞춰 본다
                names = gate_metas(cur_id)
                run_blend(tdir, only=names)
                for g in names:
                    o_new, f_new = fold_aucs(tdir / f"meta_{g}_oof.npy", y, fold)
                    o_cur, f_cur = fold_aucs(ROOT / "exp" / cur_id / f"meta_{g}_oof.npy", y, fold)
                    if np.array_equal(o_new, o_cur):  # 후보가 안 들어가는 메타(재사용)는 판정에서 뺀다
                        continue
                    dg = [a - b for a, b in zip(f_new, f_cur)]
                    gate[g] = dict(gain=float(competition_metric(y, o_new) - competition_metric(y, o_cur)), fold_gain=dg,
                                   folds_up=int(sum(x > 0 for x in dg)))
                passed = not gate or any(v["folds_up"] >= min_up for v in gate.values())
            if passed:
                run_blend(tdir)
                auc, fa = score(tid, y, fold)
                d = [a - b for a, b in zip(fa, cur_fold)]
                up = int(sum(x > 0 for x in d))
                ok = (auc - cur_auc) > min_gain and up >= min_up
                rec = dict(n=n, **{"pass": ps}, candidate=cand, trial=tid, vs=cur_id, stage="full", oof_auc=auc, fold_auc=fa,
                           gain=auc - cur_auc, fold_gain=d, folds_up=up, accepted=bool(ok), gate=gate)
                msg = f"{auc - cur_auc:+.6f} ({up}/5) → {'남김' if ok else '넘어감'}"
            else:
                auc, fa, ok = None, None, False
                rec = dict(n=n, **{"pass": ps}, candidate=cand, trial=tid, vs=cur_id, stage="gate", accepted=False, gate=gate)
                msg = "중간 판정에서 넘어감 · " + ", ".join(f"{g} {v['gain']:+.6f} ({v['folds_up']}/5)" for g, v in gate.items())
            rec["minutes"] = round((time.time() - t0) / 60, 1)
            trials.append(rec)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{ps}바퀴 {n}] {cand}: {msg} · {rec['minutes']}분", flush=True)
            if ok:
                cur_id, cur_cfg, cur_auc, cur_fold, added = tid, tcfg, auc, fa, True
            elif not cfg.get("keep_rejected", False):
                for f in tdir.glob("*.npy"):
                    f.unlink()
        if not added:
            break

    kept = [t["candidate"] for t in trials if t["accepted"]]
    if cur_id != cfg["base"]:
        for f in ("oof.npy", "pred.npy"):
            shutil.copy(ROOT / "exp" / cur_id / f, exp_dir / f)
    b_auc, b_fold = score(cfg["base"], y, fold)
    d = [a - b for a, b in zip(cur_fold, b_fold)]
    out = dict(exp_id=exp_id, base=cfg["base"], final_stack=cur_id, added=kept, n_trials=len(trials),
               oof_auc=round(cur_auc, 5), fold_auc=[round(a, 5) for a in cur_fold], fold_std=round(float(np.std(cur_fold)), 5),
               vs_base=round(cur_auc - b_auc, 6), vs_base_fold=[round(x, 5) for x in d], vs_base_up=int(sum(x > 0 for x in d)),
               accept=dict(min_gain=min_gain, min_folds_up=min_up), members=cur_cfg["members"],
               minutes=round(sum(t["minutes"] for t in trials), 1))
    (exp_dir / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"끝: 더한 멤버 {kept} · OOF AUC {cur_auc:.6f} ({cur_auc - b_auc:+.6f} vs {cfg['base']}, {out['vs_base_up']}/5)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
