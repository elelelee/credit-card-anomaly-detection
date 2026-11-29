"""모델별 열 선택 체인(419 열 선택 → 420 멤버)이 칸·fold마다 어디까지 왔는지 한 표로 보여준다. 학습 결과는 바꾸지 않고 로그만 읽는다.

    python src/chain_status.py [선택 디렉토리=exp/419-nn-colselect-ablate] [멤버 디렉토리=exp/420-nn-fe-colsel]

칸 순서는 선택 디렉토리의 chain.sh `for cell in ...` 줄을 따른다. fold마다 라운드 수, 열 수(시작 → 지금), holdout 기준 logloss(첫 라운드 → 지금),
되돌림 여부, 걸린 분을 적고, 진행 중인 fold는 지금 라운드가 몇 분째인지(select.log를 마지막으로 쓴 뒤 지난 시간)를 적는다.
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cells_in_order(sel_dir):
    """체인 스크립트(*.sh, 줄이 여럿이면 파일 이름 순)의 `for cell in ...` 순서."""
    out = []
    for sh in sorted(sel_dir.glob("*.sh")):
        for m in re.finditer(r"for cell in ([^;]+);", sh.read_text(encoding="utf-8")):
            out += [c for c in m.group(1).split() if c not in out]
    return out or sorted(p.name for p in sel_dir.iterdir() if (p / "config.yaml").exists())


def read_rounds(cell_dir):
    f = cell_dir / "rounds.jsonl"
    out = {}
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out.setdefault(str(r["part"]), []).append(r)
    return out


def fold_line(part, recs, done, running_min):
    if not recs:
        return f"  fold {part}: {'진행 중 — 1라운드 ' + format(running_min, '.0f') + '분째' if running_min is not None else '대기'}"
    first, last = recs[0], recs[-1]
    reverted = bool(last.get("reverted"))
    n_now = last["n_active"] + len(last["reverted"]) if reverted else last["n_active"] - len(last.get("dropped", []))
    ll_now = last.get("prev_base_logloss", last["base_logloss"]) if reverted else last["base_logloss"]
    mins = sum(r.get("minutes", 0) for r in recs)
    s = (f"  fold {part}: 라운드 {len(recs)} · 열 {first['n_active']} → {n_now} · 기준 logloss {first['base_logloss']:.6f} → {ll_now:.6f}"
         f" · {mins:.0f}분")
    if reverted:
        s += f" · 마지막에 뺀 {len(last['reverted'])}열 되돌림"
    if done:
        return s + " · 끝"
    return s + f" · 진행 중 — {len(recs) + 1}라운드 {running_min:.0f}분째"


def main(sel_dir, mem_dir):
    status = (sel_dir / "run_status.txt").read_text(encoding="utf-8").splitlines() if (sel_dir / "run_status.txt").exists() else []
    now = time.time()
    print(time.strftime("%H:%M", time.localtime(now)), "기준")
    sn, mn = sel_dir.name.split("-")[0], mem_dir.name.split("-")[0]  # 상태 줄의 실험 번호 (예: 425 열 선택, 426 멤버)
    for cell in cells_in_order(sel_dir):
        cd = sel_dir / cell
        started = any(l.startswith(f"start {sn} {cell} ") for l in status)
        sel_done = any(l.startswith(f"done {sn} {cell} ") for l in status)
        sel_fail = any(l.startswith(f"FAILED {sn} {cell} ") for l in status)
        mem_done = any(l.startswith(f"done {mn} {cell} ") for l in status)
        mem_fail = any(l.startswith(f"FAILED {mn} {cell} ") for l in status)
        if not started:
            print(f"{cell}: 대기")
            continue
        head = "열 선택 끝" if sel_done else ("열 선택 실패 — run.log" if sel_fail else "열 선택 중")
        if sel_done:
            head += " · 멤버 " + ("끝" if mem_done else "실패 — train.log" if mem_fail else "학습 중")
        print(f"{cell}: {head}")
        rounds = read_rounds(cd)
        log = cd / "select.log"
        since = (now - log.stat().st_mtime) / 60 if log.exists() else None
        for part in ["0", "1", "2", "3", "4"]:
            done = (cd / f"cols_fold{part}.txt").exists()
            running = not done and not sel_done and not sel_fail and (part in rounds or all((cd / f"cols_fold{p}.txt").exists() for p in map(str, range(int(part)))))
            print(fold_line(part, rounds.get(part, []), done, since if running else None))
        fin = [sum(r.get("minutes", 0) for r in rounds[p]) for p in map(str, range(5)) if (cd / f"cols_fold{p}.txt").exists() and p in rounds]
        left = sum(not (cd / f"cols_fold{p}.txt").exists() for p in range(5))
        if fin and left and not sel_done:
            avg = sum(fin) / len(fin)
            print(f"  끝난 fold 평균 {avg:.0f}분 → 남은 fold {left}개(진행 중 포함) 어림 {avg * left - (since or 0):.0f}분 남음")
        if (cd / "cols_full.txt").exists():
            n_full = len([l for l in (cd / "cols_full.txt").read_text(encoding="utf-8").splitlines() if l.strip()])
            print(f"  test refit 열(과반): {n_full}개")
        if sel_done and not mem_done and not mem_fail:
            tl = mem_dir / cell / "train.log"
            lines = [l.strip() for l in tl.read_text(encoding="utf-8").splitlines() if l.strip()] if tl.exists() else []
            last = next((l for l in reversed(lines) if re.match(r"(seed \d+ fold \d|seed \d+:|full_fit)", l)), "시작 전")
            print(f"  멤버(420) 마지막 줄: {last}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(ROOT / (a[0] if a else "exp/425-nn-colselect-split"), ROOT / (a[1] if len(a) > 1 else "exp/426-nn-colsel-split"))
    tail = [l for l in ((ROOT / (a[0] if a else "exp/425-nn-colselect-split")) / "run_status.txt").read_text(encoding="utf-8").splitlines()
            if re.match(r"(start|done|FAILED) \d{3}-", l)]
    for l in tail:  # 스택 바꿔 넣기 등 칸 밖의 단계
        print(l)
