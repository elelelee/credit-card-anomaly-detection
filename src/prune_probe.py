"""1단계 멤버를 줄인(가지친) 판의 몫을 메타 하나로 잰다. 고르는 일은 바깥 fold마다 학습 fold 안에서만 한다(nested).

실행: python src/prune_probe.py exp/<exp_id>/config.yaml
config 키:
- base: 기준 스택 실험 (members·meta_features·meta_te·metas를 거기서 읽는다. stack_probe.py와 같다)
- meta: 기준 스택의 L1 메타 이름 (l1c 계열 설정의 출처, 기본 lr_pool_l1c)
- base_drop, base_add: 기준 스택의 멤버 목록에서 빼고 더할 후보 (없으면 그대로. stack_probe.py와 같다)
- runs: ["<tag>@<메타>=<규칙>", ...]. 메타 이름은 stack_probe.meta_setting과 같다(nr, l1c_rs0 등).
  규칙(고르는 데 쓰는 행은 바깥 fold k를 뺀 학습 행뿐이다):
    all            — 줄이지 않음. 같은 메타의 짝 비교 기준이 된다
    topk:<K>       — 학습 행 AUC 상위 K개
    clus:<t>       — 학습 행 표본(10만)의 멤버 순위 상관으로 평균 연결 군집을 만들고 상관 t 이상끼리 한 묶음으로 본다.
                     묶음마다 학습 행 AUC가 가장 높은 멤버 하나를 남긴다. 상관은 라벨을 보지 않는다
    l1sel:<C>      — 학습 행에 L1 LR(liblinear, C, random_state 0, 메타 입력 전부)을 맞춰 계수가 0이 아닌 멤버를 남긴다
    fwd:<N>        — 앞으로 고르기(중복 허용, Caruana). 정규 분위수 순위 입력의 합을 학습 행 표본(사기 전부 + 정상 15만)
                     AUC가 가장 오르게 한 걸음씩 N걸음 더하고, 한 번이라도 뽑힌 멤버를 남긴다
  남긴 멤버로 메타를 학습 행에 맞춰 fold k를 예측한다. 모든 fold의 예측을 모은 것이 대표 점수(nested OOF AUC)다.
  같은 규칙을 전체 행에 적용한 목록(`full_selected`)도 남긴다 — 줄인 멤버로 스택 전체를 다시 쌓을 때 쓴다
- n_sample: clus의 상관 표본 행 수 (기본 100000)
산출물: exp/<exp_id>/probe.jsonl (run마다 한 줄: OOF AUC, fold별 AUC·logloss, 기준 대비, fold별 남긴 멤버 수,
  멤버별 남은 fold 수, 전체 행 선택), metrics.json

stack_probe.py는 모든 fold에 같은 멤버 목록을 쓰므로, 전체 OOF로 고른 목록을 넣으면 고른 몫이 점수에 섞인다.
여기서는 fold마다 따로 고르므로 고르는 몫이 점수에 들어가지 않는다.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import MetaTE, member_inputs, meta_onehot  # noqa: E402
from data import ROOT, load_target  # noqa: E402
from metric import competition_metric  # noqa: E402
from stack_probe import logloss, meta_setting  # noqa: E402


def fast_auc(y, s):
    """순위합 AUC (동점은 평균 순위). roc_auc_score와 같은 값."""
    r = rankdata(s)
    npos = int(y.sum())
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))


def select(rule, rows, O, Z, y, extra, te_tr, names, rng, n_sample, l1):
    """rows(학습 행)만 보고 남길 멤버 번호(정렬된 배열)를 고른다."""
    kind, _, arg = rule.partition(":")
    yr = y[rows]
    if kind == "all":
        return np.arange(len(names))
    if kind in ("topk", "clus"):
        auc = np.array([fast_auc(yr, O[i, rows]) for i in range(len(names))])
    if kind == "topk":
        return np.sort(np.argsort(-auc)[:int(arg)])
    if kind == "clus":
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        sub = rng.choice(rows, min(n_sample, len(rows)), replace=False)
        R = np.corrcoef(rankdata(O[:, sub], axis=1))
        D = np.clip(1 - R, 0, None)
        np.fill_diagonal(D, 0)
        lab = fcluster(linkage(squareform(D, checks=False), "average"), t=1 - float(arg), criterion="distance")
        return np.sort([max(np.where(lab == c)[0], key=lambda i: auc[i]) for c in np.unique(lab)])
    if kind == "l1sel":
        from sklearn.linear_model import LogisticRegression

        A = Z[rows]
        if extra is not None:
            A = np.hstack([A, extra[0][rows]])
        if te_tr is not None:
            A = np.hstack([A, te_tr])
        lr = LogisticRegression(C=float(arg), max_iter=1000, solver="liblinear", l1_ratio=1.0, random_state=0).fit(A, yr)
        keep = np.where(np.abs(lr.coef_[0][:len(names)]) > 1e-8)[0]
        return keep
    if kind == "fwd":
        from scipy.stats import norm

        pos = rows[yr == 1]
        neg = rng.choice(rows[yr == 0], min(150_000, int((yr == 0).sum())), replace=False)
        sub = np.r_[pos, neg]
        ys = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        # 정규 분위수 순위 입력(라벨 없는 변환, 멤버 사이 눈금이 같다)
        Q = norm.ppf((rankdata(O[:, sub], axis=1) - 0.5) / len(sub))
        cur, picked = np.zeros(len(sub)), []
        for _ in range(int(arg)):
            best = max(range(len(names)), key=lambda i: fast_auc(ys, cur + Q[i]))
            cur += Q[best]
            picked.append(best)
        return np.unique(picked)
    raise ValueError(f"알 수 없는 규칙: {rule}")


def main(config_path):
    from sklearn.linear_model import LogisticRegression

    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir = config_path.parent
    bcfg = yaml.safe_load((ROOT / "exp" / cfg["base"] / "config.yaml").read_text(encoding="utf-8"))
    l1 = next(m for m in bcfg["metas"] if m["name"] == cfg.get("meta", "lr_pool_l1c"))
    drop = set(cfg.get("base_drop") or [])
    names = [m for m in bcfg["members"] if m not in drop] + list(cfg.get("base_add") or [])
    assert len(set(names)) == len(names), "후보 멤버가 겹친다"
    y, fold = load_target()
    K = int(fold.max()) + 1
    O = np.stack([np.load(ROOT / "exp" / m / "oof.npy").astype(np.float64) for m in names])
    extra = meta_onehot(bcfg["meta_features"]) if bcfg.get("meta_features") else None
    te = MetaTE(bcfg["meta_te"]["cols"], y, fold, bcfg["meta_te"].get("smooth", 200.0)) if bcfg.get("meta_te") else None
    n_sample = int(cfg.get("n_sample", 100_000))
    Zcache = {}

    out_path = exp_dir / "probe.jsonl"
    records = [json.loads(x) for x in out_path.read_text(encoding="utf-8").splitlines()] if out_path.exists() else []
    done = {r["tag"] for r in records}
    base_by_meta = {r["tag"].split("@")[1]: (r["oof_auc"], r["fold_auc"], r["fold_logloss"])
                    for r in records if r["rule"] == "all"}
    for spec in cfg["runs"]:
        head, _, rule = spec.partition("=")
        tag, _, mname = head.partition("@")
        tag = f"{tag}@{mname}"
        if tag in done:
            continue
        C, kw, tf = meta_setting(mname, l1)
        if tf not in Zcache:  # 메타 입력 변환. l1sel은 logit 입력으로 고른다
            Zcache[tf] = member_inputs(O.copy(), O[:, :1].copy(), tf)[0]
        if "logit" not in Zcache:
            Zcache["logit"] = member_inputs(O.copy(), O[:, :1].copy(), "logit")[0]
        Z = Zcache[tf]
        t1 = time.time()
        oof = np.zeros(len(y))
        kept_by_fold = []
        for k in range(K):
            tr, va = np.where(fold != k)[0], np.where(fold == k)[0]
            te_tr, te_va = te.fold(k) if te is not None else (None, None)
            S = select(rule, tr, O, Zcache["logit"], y, extra, te_tr, names, np.random.default_rng(k), n_sample, l1)
            kept_by_fold.append(S)
            parts_tr, parts_va = [Z[np.ix_(tr, S)]], [Z[np.ix_(va, S)]]
            if extra is not None:
                parts_tr.append(extra[0][tr])
                parts_va.append(extra[0][va])
            if te is not None:
                parts_tr.append(te_tr)
                parts_va.append(te_va)
            A = np.hstack(parts_tr)
            lr = LogisticRegression(C=C, max_iter=1000, **(kw or {})).fit(A, y[tr])
            del A
            oof[va] = lr.predict_proba(np.hstack(parts_va))[:, 1]
        # 같은 규칙을 전체 행에 적용한 목록(스택을 다시 쌓을 때 쓴다). te는 전체 행 OOF 판
        allrows = np.arange(len(y))
        te_all = te.full()[0] if te is not None else None
        full = select(rule, allrows, O, Zcache["logit"], y, extra, te_all, names, np.random.default_rng(99), n_sample, l1)
        auc = competition_metric(y, oof)
        fa = [competition_metric(y[fold == k], oof[fold == k]) for k in range(K)]
        fl = [logloss(y[fold == k], oof[fold == k]) for k in range(K)]
        cnt = np.zeros(len(names), int)
        for S in kept_by_fold:
            cnt[S] += 1
        rec = dict(tag=tag, rule=rule, meta=dict(C=C, lr_kwargs=kw, transform=tf),
                   oof_auc=round(auc, 5), fold_auc=[round(a, 5) for a in fa], fold_logloss=[round(x, 6) for x in fl],
                   n_kept_fold=[int(len(S)) for S in kept_by_fold],
                   kept_folds={names[i]: int(c) for i, c in enumerate(cnt) if c > 0},
                   full_selected=[names[i] for i in full], sec=round(time.time() - t1))
        if rule == "all":
            base_by_meta[mname] = (auc, fa, fl)
        elif mname in base_by_meta:
            b_auc, b_fa, b_fl = base_by_meta[mname]
            d = [a - b for a, b in zip(fa, b_fa)]
            dl = [a - b for a, b in zip(fl, b_fl)]
            rec.update(vs_base=round(auc - b_auc, 5), vs_base_fold=[round(x, 5) for x in d],
                       vs_base_up=int(sum(x > 0 for x in d)), vs_base_dlogloss=[round(x, 6) for x in dl],
                       vs_base_ll_down=int(sum(x < 0 for x in dl)))
        print(json.dumps({k: v for k, v in rec.items() if k not in ("kept_folds", "full_selected")}, ensure_ascii=False),
              flush=True)
        records.append(rec)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {r["tag"]: {k: r[k] for k in ("oof_auc", "vs_base", "vs_base_fold", "vs_base_up", "n_kept_fold") if k in r}
               for r in records}
    (exp_dir / "metrics.json").write_text(json.dumps(dict(exp_id=cfg["exp_id"], base=cfg["base"], runs=summary),
                                                     indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
