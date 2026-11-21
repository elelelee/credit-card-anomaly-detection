"""기준 스택의 메타 하나만 다시 맞춰 1단계 멤버를 넣고 뺀 몫을 잰다 (멤버 기여 진단, 3단계 없음).

실행: python src/stack_probe.py exp/<exp_id>/config.yaml
config 키:
- base: 기준 스택 실험 (members·meta_features·meta_te·metas를 거기서 읽는다)
- meta: 기준 스택의 L1 메타 이름 (l1c 계열 설정의 출처, 기본 lr_pool_l1c)
- base_drop, base_add: 기준 스택의 멤버 목록에서 빼고 더할 멤버 (없으면 그대로)
- runs: ["<tag>@<메타>=<+멤버,-멤버,...>", ...]. 메타:
    l1c[_rs<k>][_tol<e>][_clip15] — 기준의 L1 LR(liblinear)에 random_state k·tol 1e-e를 지정 (안 주면 기준 그대로: random_state 없음).
      clip15면 멤버 logit을 1e-15에서 자른다(기본 1e-6)
    nr — L2 LR C 1.0, 순위 정규 분위수 입력, lbfgs (기준 스택 lr_pool_nr과 같은 정의. 해가 하나라 결정적이다)
    C<v>를 붙이면 C만 바꾸고(l1c_rs0_C0.1, nr_C0.03), l2[_C<v>][_lg|_nrk|_rl]은 입력 변환을 고른 L2 lbfgs다 (meta_setting)
    _lmcol을 붙이면 config lmcol(LM 실험 exp_id)의 열별 로그 가능도비 24열을 메타 입력에 더한다 (blend.lm_col_features)
  tag가 base로 시작하면 그 메타의 짝 비교 기준이 된다. 뒤의 run은 같은 메타의 base와 fold별로 비교한다
- n_jobs: 메타 fold fit을 동시에 돌릴 최대 수 (기본 2, 남은 RAM으로 깎는다 — blend.fold_jobs). 결과는 1일 때와 같다.
    3개는 우리 멤버만의 풀(65개)에서도 RAM 15GB를 다 채워 9~25%만 빨라졌다(2026-11-22) — 사용자 결정으로 2개
산출물: exp/<exp_id>/probe.jsonl (run마다 한 줄: OOF AUC, fold별 AUC·logloss, 기준 대비, 더한 멤버의 계수), metrics.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import MetaTE, lm_col_features, meta_onehot, stack_lr  # noqa: E402
from data import ROOT, load_target  # noqa: E402
from metric import competition_metric  # noqa: E402


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


TRANSFORMS = {"lg": "logit", "nrk": "normal_rank", "rl": "rank_logit", "clip15": "logit_clip15"}


def meta_setting(name, l1):
    """메타 이름 → (C, lr_kwargs, transform).
    - l1c[_rs<k>][_tol<e>][_clip15][_C<v>]: 기준의 L1 LR(liblinear). C<v>면 C만 바꾼다
    - nr[_C<v>]: L2 lbfgs, 순위 정규 분위수 입력 (C 기본 1.0 — 기준 스택 lr_pool_nr과 같다)
    - l2[_C<v>][_lg|_nrk|_rl]: L2 lbfgs, 입력 변환 logit(기본)·normal_rank·rank_logit (C 기본 1.0)"""
    parts = name.split("_")
    if parts[0] in ("nr", "l2"):
        C, kw, tf = 1.0, None, "normal_rank" if parts[0] == "nr" else "logit"
        for part in parts[1:]:
            if part.startswith("C"):
                C = float(part[1:])
            elif part in TRANSFORMS:
                tf = TRANSFORMS[part]
        return C, kw, tf
    C, kw, tf = l1["model"]["C"], dict(l1["model"].get("lr_kwargs") or {}), "logit"
    for part in parts[1:]:
        if part.startswith("rs"):
            kw["random_state"] = int(part[2:])
        elif part.startswith("tol"):
            kw["tol"] = 10.0 ** -int(part[3:])
        elif part.startswith("C"):
            C = float(part[1:])
        elif part == "clip15":  # 멤버 logit을 1e-6 대신 1e-15에서 자른다 (blend.member_inputs logit_clip15)
            tf = "logit_clip15"
    return C, kw, tf


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir = config_path.parent
    bcfg = yaml.safe_load((ROOT / "exp" / cfg["base"] / "config.yaml").read_text(encoding="utf-8"))
    l1 = next(m for m in bcfg["metas"] if m["name"] == cfg.get("meta", "lr_pool_l1c"))
    # base_drop·base_add: 기준 스택의 멤버 풀을 바꾼 판을 기준으로 삼는다 (예: 208에서 언어 모델 4개를 뺀 '우리 멤버만' 풀)
    base_members = [m for m in bcfg["members"] if m not in set(cfg.get("base_drop", []))] + list(cfg.get("base_add", []))
    y, fold = load_target()
    K = int(fold.max()) + 1
    # 기준 멤버는 미리 잡은 배열에 한 번만 읽는다(멤버 dict + 쌓은 사본을 함께 두면 넓은 풀에서 RAM을 넘긴다).
    # 멤버를 바꾸지 않는 run(메타만 바꾼 run)은 이 배열을 그대로 넘긴다
    O = np.empty((len(base_members), len(y)))
    P = np.empty((len(base_members), np.load(ROOT / "exp" / base_members[0] / "pred.npy", mmap_mode="r").shape[0]))
    for i, m in enumerate(base_members):
        O[i] = np.load(ROOT / "exp" / m / "oof.npy")
        P[i] = np.load(ROOT / "exp" / m / "pred.npy")
    extra_o, extra_p = {}, {}  # run에서 더하는 멤버
    digit = meta_onehot(bcfg["meta_features"]) if bcfg.get("meta_features") else None
    te = MetaTE(bcfg["meta_te"]["cols"], y, fold, bcfg["meta_te"].get("smooth", 200.0)) if bcfg.get("meta_te") else None
    lmcol = None  # config lmcol(LM 실험)의 열별 로그 가능도비. 메타 이름에 _lmcol이 붙은 run만 자릿수 원핫 옆에 붙인다
    if cfg.get("lmcol"):
        a, t, names = lm_col_features(cfg["lmcol"])
        lmcol = (a, t, names) if digit is None else (np.hstack([digit[0], a]), np.hstack([digit[1], t]), digit[2] + names)
    out_path = exp_dir / "probe.jsonl"
    done = {json.loads(line)["tag"] for line in out_path.read_text(encoding="utf-8").splitlines()} if out_path.exists() else set()
    base_by_meta, records = {}, []
    if out_path.exists():  # 이어서 돌릴 때 이미 잰 base를 짝 비교 기준으로 다시 읽는다
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            records.append(r)
            if r["tag"].startswith("base"):
                base_by_meta[r["tag"].split("@")[1]] = (r["oof_auc"], r["fold_auc"], r["fold_logloss"])
    for spec in cfg["runs"]:
        head, _, ch = spec.partition("=")
        tag, _, mname = head.partition("@")
        mname = mname or "l1c"
        tag = f"{tag}@{mname}"
        if tag in done:
            continue
        C, kw, tf = meta_setting(mname, l1)
        add = [c[1:] for c in ch.split(",") if c.startswith("+")]
        drop = [c[1:] for c in ch.split(",") if c.startswith("-")]
        for m in add:
            if m not in extra_o:
                extra_o[m] = np.load(ROOT / "exp" / m / "oof.npy").astype(np.float64)
                extra_p[m] = np.load(ROOT / "exp" / m / "pred.npy").astype(np.float64)
        members = [m for m in base_members if m not in drop] + add
        if add or drop:
            keep = [i for i, m in enumerate(base_members) if m not in drop]
            Or = np.concatenate([O[keep]] + [extra_o[m][None] for m in add])
            Pr = np.concatenate([P[keep]] + [extra_p[m][None] for m in add])
        else:
            Or, Pr = O, P
        t1 = time.time()
        ex = lmcol if "lmcol" in mname.split("_") else digit
        o, _, info = stack_lr(Or, Pr, y, fold, C=C, extra=ex, te=te, lr_kwargs=kw, transform=tf,
                              n_jobs=int(cfg.get("n_jobs", 2)))
        del Or, Pr
        auc = competition_metric(y, o)
        fa = [competition_metric(y[fold == k], o[fold == k]) for k in range(K)]
        fl = [logloss(y[fold == k], o[fold == k]) for k in range(K)]
        rec = dict(tag=tag, meta=dict(C=C, lr_kwargs=kw, transform=tf), add=add, drop=drop, n_members=len(members),
                   oof_auc=round(auc, 5), fold_auc=[round(a, 5) for a in fa], fold_logloss=[round(x, 6) for x in fl],
                   coef={m: dict(full=round(info["coef"][members.index(m)], 4),
                                 folds=[round(fc[members.index(m)], 4) for fc in info["fold_coef"]]) for m in add},
                   n_zero=int(sum(abs(c) < 1e-8 for c in info["coef"])), sec=round(time.time() - t1),
                   fold_jobs=info.get("fold_jobs", 1))
        if tag.startswith("base"):
            base_by_meta[mname] = (auc, fa, fl)
        elif mname in base_by_meta:
            b_auc, b_fa, b_fl = base_by_meta[mname]
            d = [a - b for a, b in zip(fa, b_fa)]
            dl = [a - b for a, b in zip(fl, b_fl)]
            rec.update(vs_base=round(auc - b_auc, 5), vs_base_fold=[round(x, 5) for x in d],
                       vs_base_up=int(sum(x > 0 for x in d)), vs_base_dlogloss=[round(x, 6) for x in dl],
                       vs_base_ll_down=int(sum(x < 0 for x in dl)))
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        records.append(rec)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {r["tag"]: {k: r[k] for k in ("oof_auc", "vs_base", "vs_base_fold", "vs_base_up") if k in r} for r in records}
    (exp_dir / "metrics.json").write_text(json.dumps(dict(exp_id=cfg["exp_id"], base=cfg["base"], runs=summary),
                                                     indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
