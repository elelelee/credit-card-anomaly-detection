"""지금 스택에서 시작해 1단계 후보를 하나씩 넣어 보며 2단계 메타를 전부 다시 맞추고, 오른 메타에만 그 후보를 남긴다.
(사용자 제안 2026-11-28: "하나씩 넣어보면서 오르면 추가하고 아니면 다른 거 계속", "걍 다 맞추는 것이 좋다",
 "fold 2번 이상 안 오르면 그냥 중단하고 다음 메타")

실행: python src/seq_stack.py exp/<exp_id>/config.yaml
한 후보의 한 걸음:
1. 후보를 볼 수 있는 메타마다(풀 전체를 보는 메타 전부 + 후보의 묶음을 보는 메타) 후보를 넣어 fold를 차례로 맞춘다.
   그 메타의 지금 판보다 안 오른 fold가 2개가 되면 그 메타는 거기서 그만두고 다음 메타로 간다(그 메타는 지금 판 그대로 둔다).
   끝까지 간 메타(안 오른 fold가 1개 이하)에는 후보를 남긴다 — 메타마다 보는 멤버가 달라진다.
2. 후보가 남은 메타가 하나라도 있으면 3단계를 다시 맞춰 스택 점수를 낸다. 스택도 같은 규칙으로 본다: 안 오른 fold가 2개 이상이면
   이 후보의 변경을 전부 되돌린다. 스택 전체 OOF AUC가 오르지 않은 경우도 되돌린다("오르면 추가" — fold 4개가 조금 오르고
   하나가 더 크게 내려 전체가 낮아진 후보가 남는 일이 있었다, 400의 27번째 시도).
config 키:
- base: 시작 스택 exp_id. 그 config(members·member_groups·metas·3단계 설정)를 그대로 가져온다
- candidates: 넣어 보는 순서대로 적은 1단계 멤버 목록
- groups: {<member_groups 이름>: [후보, ...]} — 후보의 묶음. 묶음으로 멤버를 고르는 메타는 그 묶음을 볼 때만 후보를 본다
- max_not_up: 안 오른 fold를 몇 개까지 봐줄지(기본 1 — 2개가 되면 그만둔다). 메타와 스택에 같이 쓴다
- passes: 후보 목록을 도는 최대 바퀴 수(기본 2). 한 바퀴에서 아무 변경도 안 남으면 멈춘다. 스택에 못 남은 후보만 다시 본다.
  마지막으로 넣어 본 스택이 지금 스택과 같은 후보는 건너뛴다(같은 계산의 반복) — 2바퀴는 넣어 본 뒤에 스택이 바뀐 후보만 본다
- skip_metas: [메타 이름, ...] — 후보를 넣어 보지 않고 지금 판 그대로 두는 메타 (사용자 결정 2026-11-28: GPU 학습이 같이 도는 동안은
    CatBoost 메타를 건너뛰고 나중에 따로 돌린다 — 메타 하나에 7분 반·예약 메모리 10.8GB로 가장 무겁다)
- only_metas: [메타 이름, ...] — 이 메타에만 후보를 넣어 본다 (건너뛴 메타를 나중에 따로 돌릴 때). phase와 같이 쓴다
- phase: 시도 기록의 묶음 이름(기본 main). phase가 다르면 같은 후보를 다시 본다
- split_lr: true면 로지스틱 메타(CPU만 쓴다)와 나머지 메타(GPU)를 두 프로세스로 나눠 동시에 맞춘다. 결과는 한 프로세스로 차례로 맞춘 것과 같다
- workers: 동시에 재는 후보 수(기본 1). 후보끼리는 같은 스택에 넣어 보는 것이라 서로 영향이 없다. 한 묶음에서 앞 후보가 남으면
    뒤 후보의 결과는 버리고 바뀐 스택에서 다시 본다 — 결과는 하나씩 차례로 본 것과 같다
- keep_rejected: false(기본)면 남지 않은 시도의 예측 파일(*.npy)을 지운다 — config.yaml·blend.log는 남는다
시도마다 exp/<exp_id>/t<번호>-<후보>/에 config를 쓰고 src/blend.py를 돌린다(메타는 --only로 한 프로세스에서, 3단계는 한 번 더).
중단 뒤 다시 돌리면 trials.jsonl에 적힌 시도는 다시 돌리지 않는다.

주의: 오르는지를 바깥 fold의 점수로 본다(fold 안에서 또 나누면 5배가 든다). 메타 26개 × 후보 수만큼 판정하므로 우연히 통과한
변경이 섞이고, 마지막 OOF AUC는 유리한 쪽으로 치우친 값이다.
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


def fold_aucs(path, y, fold):
    """(전체 AUC, fold별 AUC) — 반올림하지 않은 값."""
    o = np.load(path).astype(np.float64)
    return float(competition_metric(y, o)), [float(competition_metric(y[fold == k], o[fold == k])) for k in range(int(fold.max()) + 1)]


def explicit_metas(cfg):
    """메타마다 보는 멤버를 members 목록으로 풀어 적는다. 묶음으로 고르던 메타는 그 묶음 이름을 따로 돌려준다."""
    groups, seen = cfg.get("member_groups", {}), {}
    for m in cfg["metas"]:
        if m.get("members"):
            continue
        seen[m["name"]] = list(m["groups"]) if m.get("groups") else None
        m["members"] = [x for g in m["groups"] for x in groups[g]] if m.get("groups") else list(cfg["members"])
        m.pop("groups", None)
    return seen


def run_blend(tdir, only=None, parts=None):
    """blend.py를 돌린다. parts: [(로그 이름, 메타 이름 목록), ...]을 주면 묶음마다 프로세스를 따로 띄워 동시에 맞춘다(--only)."""
    jobs = parts if parts else [("blend.log", only)]
    procs = []
    for log, names in jobs:
        if parts and not names:
            continue
        fh = open(tdir / log, "a", encoding="utf-8")
        cmd = [sys.executable, str(ROOT / "src" / "blend.py"), str(tdir / "config.yaml")] + (["--only", ",".join(names)] if names else [])
        procs.append((log, fh, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)))
    bad = []
    for log, fh, pr in procs:
        rc = _wait_watched(pr, tdir / log, 0)
        # 여러 개를 같이 돌리다 메모리가 모자라 죽는 경우가 있다(RAM, 또는 언어 모델과 GPU를 나눠 쓸 때 CUDA OOM) — 끝난 메타는 남아
        # 있으므로 다시 돌린다. GPU가 모자란 때는 언어 모델의 점수 단계(10~20분)라 기다리는 시간을 늘려 가며 세 번까지 한다
        for wait in (60, 300, 900):
            if rc == 0:
                break
            fh.write(f"\n--- exit {rc}, {wait}초 뒤 다시 돌린다\n")
            fh.flush()
            time.sleep(wait)
            off = (tdir / log).stat().st_size
            rc = _wait_watched(subprocess.Popen(pr.args, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT), tdir / log, off)
        if rc != 0:
            bad.append(log)
        fh.close()
    if bad:
        raise SystemExit(f"{tdir.name}: blend.py가 네 번 실패했다. {[str(tdir / b) for b in bad]}를 본다")


def _wait_watched(pr, log_path, offset, stall=180):
    """프로세스가 끝나기를 기다린다. 이번 시도의 로그에 Traceback이 찍힌 뒤 stall초 동안 로그가 그대로인데도 끝나지 않으면
    걸린 것으로 보고 끝낸다(-9). CUDA OOM 뒤 프로세스가 끝나지 않고 CPU만 쓰며 4시간 걸려 있었다(2026-11-29 t083)."""
    while True:
        try:
            return pr.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        try:
            st = log_path.stat()
            with open(log_path, "rb") as f:
                f.seek(offset)
                failed = b"Traceback" in f.read()
        except OSError:
            continue
        if failed and time.time() - st.st_mtime > stall:
            pr.kill()
            pr.wait()
            return -9


def write_cfg(tdir, cfg):
    (tdir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8")


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id = config_path.parent, cfg["exp_id"]
    assert exp_dir.name == exp_id, "config의 exp_id와 디렉토리명이 다르다"
    y, fold = load_target()
    K = int(fold.max()) + 1
    max_down = int(cfg.get("max_not_up", 1))
    group_of = {m: g for g, ms in (cfg.get("groups") or {}).items() for m in ms}
    phase, skip, only_m = cfg.get("phase", "main"), set(cfg.get("skip_metas") or []), set(cfg.get("only_metas") or [])

    cur_id = cfg["base"]
    cur_cfg = yaml.safe_load((ROOT / "exp" / cur_id / "config.yaml").read_text(encoding="utf-8"))
    meta_groups = explicit_metas(cur_cfg)  # 메타 이름 → 시작 스택에서 보던 묶음 이름들(풀 전체를 보면 None)
    log_path = exp_dir / "trials.jsonl"
    trials = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()] if log_path.exists() else []
    for t in trials:  # 다시 돌릴 때: 남긴 시도를 차례로 따라가 지금 스택을 되살린다
        if t["kept"]:
            cur_id = t["trial"]
            cur_cfg = yaml.safe_load((ROOT / "exp" / cur_id / "config.yaml").read_text(encoding="utf-8"))
    cur_auc, cur_fold = fold_aucs(ROOT / "exp" / cur_id / "oof.npy", y, fold)
    done = {(t["pass"], t["candidate"]) for t in trials if t.get("phase", "main") == phase}
    print(f"시작 스택 {cur_id}: OOF AUC {cur_auc:.6f} · 후보 {len(cfg['candidates'])}개 · 안 오른 fold {max_down + 1}개면 그만둔다", flush=True)

    def evaluate(n, ps, cand):
        """후보 하나를 지금 스택에 넣어 본다 → (기록, 남길 때 쓸 스택 config). 지금 스택(cur_*)은 읽기만 한다."""
        tid = f"{exp_id}/t{n:03d}-{cand.replace('/', '__')}"
        tdir = ROOT / "exp" / tid
        tdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        # 1. 후보를 볼 수 있는 메타마다 넣어서 맞춘다. 기준은 그 메타의 지금 판 fold 점수
        tcfg = json.loads(json.dumps(cur_cfg))
        tcfg.update(exp_id=tid, reuse=[cur_id], gate_max_not_up=max_down)
        if cand not in tcfg["members"]:
            tcfg["members"] = cur_cfg["members"] + [cand]
        ref, tried = {}, []
        for m in tcfg["metas"]:
            g = meta_groups.get(m["name"])
            if cand in m["members"] or (g is not None and group_of.get(cand) not in g):
                continue
            if m["name"] in skip or (only_m and m["name"] not in only_m):
                continue
            ref[m["name"]] = fold_aucs(ROOT / "exp" / cur_id / f"meta_{m['name']}_oof.npy", y, fold)
            m["members"] = m["members"] + [cand]
            m["gate_ref"] = ref[m["name"]][1]
            tried.append(m["name"])
        write_cfg(tdir, tcfg)
        if cfg.get("split_lr"):  # 로지스틱 메타(CPU)와 나머지(GPU)를 동시에
            is_lr = {m["name"]: m.get("model", {"type": "lr"}).get("type", "lr") == "lr" for m in tcfg["metas"]}
            run_blend(tdir, parts=[("blend_lr.log", [x for x in tried if is_lr[x]]), ("blend_gpu.log", [x for x in tried if not is_lr[x]])])
        else:
            run_blend(tdir, only=tried)
        metas, kept_metas = {}, []
        for name in tried:
            f = tdir / f"meta_{name}_oof.npy"
            if not f.exists():
                metas[name] = None  # fold 도중에 그만둔 메타
                continue
            a, fa = fold_aucs(f, y, fold)
            d = [x - r for x, r in zip(fa, ref[name][1])]
            up = int(sum(x > 0 for x in d))
            metas[name] = dict(gain=a - ref[name][0], fold_gain=d, folds_up=up)
            if K - up <= max_down:
                kept_metas.append(name)
        # 2. 후보가 남은 메타만 바꾼 스택을 적고 3단계를 맞춘다
        rec = dict(n=n, phase=phase, **{"pass": ps}, candidate=cand, trial=tid, vs=cur_id, metas_tried=len(tried), metas_kept=kept_metas,
                   metas=metas, kept=False)
        fcfg = None
        if kept_metas:
            fcfg = json.loads(json.dumps(cur_cfg))
            fcfg.update(exp_id=tid, reuse=[cur_id])
            fcfg["members"] = tcfg["members"]
            for m in fcfg["metas"]:
                if m["name"] in kept_metas:
                    m["members"] = m["members"] + [cand]
            for name in tried:
                if name not in kept_metas:
                    for f in tdir.glob(f"meta_{name}_*.npy"):
                        f.unlink()
            write_cfg(tdir, fcfg)
            run_blend(tdir)
            auc, fa = fold_aucs(tdir / "oof.npy", y, fold)
            d = [a - b for a, b in zip(fa, cur_fold)]
            up = int(sum(x > 0 for x in d))
            rec.update(oof_auc=auc, fold_auc=fa, gain=auc - cur_auc, fold_gain=d, folds_up=up, kept=bool(K - up <= max_down and auc > cur_auc))
            rec["msg"] = (f"메타 {len(kept_metas)}/{len(tried)}개에 남음 {kept_metas} · 스택 {auc - cur_auc:+.6f} ({up}/5) → "
                          f"{'남김' if rec['kept'] else '되돌림'}")
        else:
            rec["msg"] = f"메타 {len(tried)}개 모두 안 오름 → 넘어감"
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        return rec, fcfg

    from concurrent.futures import ThreadPoolExecutor

    W = int(cfg.get("workers", 1))  # 동시에 재는 후보 수. 후보마다 blend.py 프로세스를 따로 띄운다
    for ps in range(1, int(cfg.get("passes", 2)) + 1):
        changed = any(t["kept"] for t in trials if t["pass"] == ps and t.get("phase", "main") == phase)
        while True:
            taken = {t["candidate"] for t in trials if t["kept"] and t.get("phase", "main") == phase}
            # 마지막으로 넣어 본 스택이 지금 스택과 같은 후보는 다시 보지 않는다 — 같은 계산의 반복이다(2바퀴는 그 뒤 스택이 바뀐 후보만 본다)
            last_vs = {t["candidate"]: t["vs"] for t in trials if t.get("phase", "main") == phase}
            batch = [c for c in cfg["candidates"] if (ps, c) not in done and c not in taken and last_vs.get(c) != cur_id][:W]
            if not batch:
                break
            n0 = max((t["n"] for t in trials), default=0)
            with ThreadPoolExecutor(len(batch)) as ex:
                res = list(ex.map(lambda ic: evaluate(n0 + 1 + ic[0], ps, ic[1]), enumerate(batch)))
            stale = False  # 같은 묶음의 앞 후보가 남아 지금 스택이 바뀌면, 뒤 후보는 옛 스택에 넣어 본 것이라 버리고 다시 본다
            for (rec, fcfg), cand in zip(res, batch):
                tdir = ROOT / "exp" / rec["trial"]
                if stale:
                    shutil.rmtree(tdir, ignore_errors=True)
                    print(f"[{ps}바퀴] {cand}: 앞 후보가 남아 스택이 바뀌었다 → 새 스택에서 다시 본다", flush=True)
                    continue
                msg = rec.pop("msg")
                trials.append(rec)
                done.add((ps, cand))
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[{ps}바퀴 {rec['n']}] {cand}: {msg} · {rec['minutes']}분", flush=True)
                if rec["kept"]:
                    cur_id, cur_cfg, cur_auc, cur_fold, changed, stale = rec["trial"], fcfg, rec["oof_auc"], rec["fold_auc"], True, True
                elif not cfg.get("keep_rejected", False):
                    for f in tdir.glob("*.npy"):
                        f.unlink()
        if not changed:
            break

    kept = [(t["candidate"], t["metas_kept"]) for t in trials if t["kept"]]
    if cur_id != cfg["base"]:
        for f in ("oof.npy", "pred.npy"):
            shutil.copy(ROOT / "exp" / cur_id / f, exp_dir / f)
    b_auc, b_fold = fold_aucs(ROOT / "exp" / cfg["base"] / "oof.npy", y, fold)
    d = [a - b for a, b in zip(cur_fold, b_fold)]
    out = dict(exp_id=exp_id, base=cfg["base"], final_stack=cur_id, added=[dict(candidate=c, metas=m) for c, m in kept], n_trials=len(trials),
               oof_auc=round(cur_auc, 5), fold_auc=[round(a, 5) for a in cur_fold], fold_std=round(float(np.std(cur_fold)), 5),
               vs_base=round(cur_auc - b_auc, 6), vs_base_fold=[round(x, 5) for x in d], vs_base_up=int(sum(x > 0 for x in d)),
               max_not_up=max_down, minutes=round(sum(t["minutes"] for t in trials), 1))
    (exp_dir / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"끝: 남긴 후보 {[c for c, _ in kept]} · OOF AUC {cur_auc:.6f} ({cur_auc - b_auc:+.6f} vs {cfg['base']}, {out['vs_base_up']}/5)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
