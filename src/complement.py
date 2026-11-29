"""진단: 1단계 멤버가 기준 스택이 틀리는 행을 맞히는지 (OOF끼리, 학습 없음). 사용자 질문 2026-11-29 —
"기존 멤버들이 못 맞추는 거를 얘는 맞추는지".

전체 순위 상관은 두 예측이 얼마나 비슷한지만 말하고, 다른 부분이 맞는 쪽인지는 말하지 않는다. 그래서 기준 스택 점수를 고정한 채로 본다:
- 구간 안 AUC: 기준 OOF를 같은 행 수의 구간 n_bins개로 나누고, 같은 구간 안의 (사기, 정상) 쌍만 놓고 멤버가 바르게 세우는 비율
  (구간마다 쌍 수로 가중). 기준이 거의 같은 점수를 준 행들 사이의 순서라, 멤버에게 기준에 없는 정보가 있어야 0.5를 넘는다.
  기준 자신의 값(구간이 유한해서 남는 몫)을 같이 적는다. fold별로도 낸다.
- 놓친 사기: 기준이 상위 P개(P = 사기 행 수) 밖, P~3P 순위에 둔 사기 중 멤버가 자기 상위 P개에 올리는 비율과,
  같은 순위대의 정상 행을 올리는 비율. 앞이 뒤보다 클수록 멤버가 기준이 놓친 사기를 골라 올린다.
- (--hard) 어려운 행: 기존 멤버(pool) 전부가 맞힌 행(멤버마다 상위 k를 사기로 볼 때)을 빼고 남은 행의 AUC와, 기존 멤버 누구도 못 맞힌 행만의
  AUC(전부 놓친 사기 대 전부 잘못 올린 정상). 어려운 행은 기존 멤버의 실수로 정의되므로 기존 멤버는 불리하고(자기 실수가 다 들어 있다),
  기존 멤버 구성을 바꾸면 그 멤버와 비슷한 후보가 불리해진다. 후보끼리·스택·잡음 기준선과 비교하는 데 쓴다.
- 잡은 쪽 가르기: 기준 상위 P개 안에서 멤버의 AUC(진짜 사기 대 잘못 올라온 정상). 기준 자신의 그 영역 AUC와 비교한다.
- 기준선(__ref__): 기준 OOF의 순위 정규 점수에 무관한 정규 잡음을 더해 기준과의 순위 상관을 ref_corr로 맞춘 가짜 멤버. '기준과 같은 정보 +
  잡음'이 위 지표에서 얼마로 나오는지를 보여 준다 — 구간이 유한하면 기준의 순서가 조금 남아 구간 안 AUC가 0.5를 조금 넘고, 놓친 사기 지표는
  기준의 순서만으로도 1배를 넘는다. 멤버는 이 기준선보다 높아야 기준에 없는 정보를 가진 것이다.
구간 수: 100개로는 구간 안에서도 기준 자신의 순서가 많이 남는다(386 기준 자신 0.584). 1000개부터 기준 자신이 0.499로 0.5에 붙어 기본값을 1000으로 둔다.
모든 값이 바깥 fold 라벨을 쓰는 OOF 진단이다 — 멤버를 고르는 규칙으로 쓰면 그 선택이 OOF를 유리하게 만든다.

config (exp/<exp_id>/config.yaml): base: [exp_id, ...](oof.npy가 있는 스택), members: [exp_id, ...], n_bins: 1000, ref_corr: 0.92
출력: exp/<exp_id>/complement.csv, metrics.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load_target  # noqa: E402
from metric import competition_metric  # noqa: E402


def within_bin_auc(score, base, y, n_bins):
    """기준 순위로 나눈 구간 안에서만 센 (사기, 정상) 쌍의 AUC — 쌍 수 가중."""
    b = np.minimum((rankdata(base, method="ordinal") - 1) * n_bins // len(base), n_bins - 1)
    good = pairs = 0.0
    for k in range(n_bins):
        idx = b == k
        yk = y[idx]
        P, N = int(yk.sum()), int(len(yk) - yk.sum())
        if P == 0 or N == 0:
            continue
        r = rankdata(score[idx])
        good += r[yk == 1].sum() - P * (P + 1) / 2
        pairs += P * N
    return good / pairs


def missed(score, base, y):
    P = int(y.sum())
    rb, rm = rankdata(-base, method="ordinal"), rankdata(-score, method="ordinal")
    band = (rb > P) & (rb <= 3 * P)
    top_m = rm <= P
    fr, nf = band & (y == 1), band & (y == 0)
    flag_b = rb <= P
    caught = competition_metric(y[flag_b], score[flag_b]), competition_metric(y[flag_b], base[flag_b])
    return float(top_m[fr].mean()), float(top_m[nf].mean()), int(fr.sum()), caught


def main(config_path):
    config_path = Path(config_path).resolve()
    exp_dir = config_path.parent
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    y, fold = load_target()
    y = y.astype(np.int64)
    n_bins = int(cfg.get("n_bins", 1000))
    rc = float(cfg.get("ref_corr", 0.92))
    rows, out = [], {}
    for base_id in cfg["base"]:
        base = np.load(ROOT / "exp" / base_id / "oof.npy").astype(np.float64)
        own = within_bin_auc(base, base, y, n_bins)
        out[base_id] = {"own_within_bin_auc": round(own, 5)}
        z = norm.ppf(rankdata(base) / (len(base) + 1))
        ref = z + np.sqrt(1 / rc ** 2 - 1) * np.random.default_rng(0).standard_normal(len(base))
        for mid in ["__ref__"] + list(cfg["members"]):
            m = ref if mid == "__ref__" else np.load(ROOT / "exp" / mid / "oof.npy").astype(np.float64)
            wb = within_bin_auc(m, base, y, n_bins)
            wb_f = [within_bin_auc(m[fold == k], base[fold == k], y[fold == k], n_bins) for k in range(int(fold.max()) + 1)]
            own_f = [within_bin_auc(base[fold == k], base[fold == k], y[fold == k], n_bins) for k in range(int(fold.max()) + 1)]
            up_fr, up_nf, n_fr, (auc_top_m, auc_top_b) = missed(m, base, y)
            rows.append(dict(base=base_id, member=mid, spearman=round(float(spearmanr(m, base).correlation), 4),
                             within_bin_auc=round(wb, 5), within_bin_auc_fold=[round(v, 5) for v in wb_f],
                             base_own_fold=[round(v, 5) for v in own_f],
                             missed_fraud_promoted=round(up_fr, 4), band_normal_promoted=round(up_nf, 4),
                             promote_ratio=round(up_fr / up_nf, 3) if up_nf > 0 else None, n_missed_fraud=n_fr,
                             top_auc_member=round(auc_top_m, 5), top_auc_base=round(auc_top_b, 5)))
            r = rows[-1]
            print(f"{base_id} · {mid}: 상관 {r['spearman']} · 구간 안 AUC {r['within_bin_auc']} (기준 자신 {own:.5f}) · "
                  f"놓친 사기 올림 {r['missed_fraud_promoted']} 대 정상 {r['band_normal_promoted']} (×{r['promote_ratio']}) · "
                  f"상위 안 AUC {r['top_auc_member']} (기준 {r['top_auc_base']})", flush=True)
    pd.DataFrame(rows).to_csv(exp_dir / "complement.csv", index=False)
    out["rows"] = rows
    (exp_dir / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def pool_members(spec):
    """pool: [exp_id, ...] 또는 {from: <스택 config 경로>, drop: [...]} — 스택 config의 members를 쓴다."""
    if isinstance(spec, list):
        return spec
    c = yaml.safe_load((ROOT / spec["from"]).read_text(encoding="utf-8"))
    return [m for m in c["members"] if m not in set(spec.get("drop", []))]


def right(score, y, k):
    """멤버가 자기 상위 k행을 사기로 볼 때 행마다 맞혔는지 (사기는 상위 k 안, 정상은 밖)."""
    top = rankdata(-score, method="ordinal") <= k
    return np.where(y == 1, top, ~top)


def hard_rows_table(cands, pool, stacks, y, fold, k):
    """기존 멤버(pool) 전부가 맞힌 행을 빼고 남은 어려운 행에서 후보·기존 멤버·스택을 나란히 잰다."""
    R = np.stack([right(s, y, k) for s in pool.values()])
    easy = R.all(0)
    none = ~R.any(0)  # 기존 멤버 누구도 못 맞힌 행
    hard = ~easy
    yh, fh = y[hard], fold[hard]
    head = dict(k=int(k), n_rows=len(y), n_hard=int(hard.sum()), hard_fraud=int((hard & (y == 1)).sum()),
                hard_normal=int((hard & (y == 0)).sum()), none_fraud=int((none & (y == 1)).sum()),
                none_normal=int((none & (y == 0)).sum()), all_fraud=int(y.sum()))
    rows = []
    for kind, d in (("stack", stacks), ("pool", pool), ("cand", cands)):
        for name, s in d.items():
            r = right(s, y, k)
            sh = s[hard]
            rows.append(dict(kind=kind, name=name, hard_auc=round(float(competition_metric(yh, sh)), 5),
                             hard_auc_fold=[round(float(competition_metric(yh[fh == j], sh[fh == j])), 5)
                                            for j in range(int(fold.max()) + 1)],
                             hard_fraud_right=round(float(r[hard & (y == 1)].mean()), 4),
                             hard_normal_right=round(float(r[hard & (y == 0)].mean()), 4),
                             none_fraud_right=round(float(r[none & (y == 1)].mean()), 4) if (none & (y == 1)).any() else None,
                             none_normal_right=round(float(r[none & (y == 0)].mean()), 4) if (none & (y == 0)).any() else None,
                             none_auc=round(float(competition_metric(y[none], s[none])), 5),
                             none_auc_fold=[round(float(competition_metric(y[none & (fold == j)], s[none & (fold == j)])), 5)
                                            for j in range(int(fold.max()) + 1)],
                             all_auc=round(float(competition_metric(y, s)), 5)))
    return head, rows


def main_hard(cfg, exp_dir):
    """config hard: {pools: {<이름>: pool spec}, stacks: {<이름>: exp_id}, k_mult: [1, 2]} — 어려운 행 표."""
    y, fold = load_target()
    y = y.astype(np.int64)
    hcfg = cfg["hard"]
    load = lambda m: np.load(ROOT / "exp" / m / "oof.npy").astype(np.float64)  # noqa: E731
    cands = {m: load(m) for m in cfg["members"]}
    stacks = {n: load(e) for n, e in hcfg["stacks"].items()}
    rc = float(cfg.get("ref_corr", 0.92))
    for n, st in stacks.items():  # 기준선: 스택과 같은 정보 + 무관한 잡음 (순위 상관 ref_corr)
        z = norm.ppf(rankdata(st) / (len(st) + 1))
        cands[f"__ref__{n}"] = z + np.sqrt(1 / rc ** 2 - 1) * np.random.default_rng(0).standard_normal(len(st))
    out = []
    for pname, spec in hcfg["pools"].items():
        pool = {m: load(m) for m in pool_members(spec)}
        for km in hcfg.get("k_mult", [1, 2]):
            k = int(round(km * y.sum()))
            head, rows = hard_rows_table({c: v for c, v in cands.items() if c not in pool}, pool, stacks, y, fold, k)
            print(f"== 기존 멤버 {pname}({len(pool)}개) · 문턱 상위 {km}P: {head}", flush=True)
            for r in rows:
                print(f"  {r['kind']:5} {r['name'].split('/')[-1][:28]:>28}: 어려운 행 AUC {r['hard_auc']} {r['hard_auc_fold']} · "
                      f"어려운 사기 맞힘 {r['hard_fraud_right']} · 어려운 정상 맞힘 {r['hard_normal_right']} · "
                      f"아무도 못 맞힌 사기 {r['none_fraud_right']} · 정상 {r['none_normal_right']} · 아무도 못 맞힌 행 AUC {r['none_auc']} {r['none_auc_fold']}", flush=True)
            out.append(dict(pool=pname, pool_members=list(pool), k_mult=km, **head, rows=rows))
    (exp_dir / "hard_rows.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    _cfg_path = Path(sys.argv[1]).resolve()
    _cfg = yaml.safe_load(_cfg_path.read_text(encoding="utf-8"))
    if "hard" in _cfg and "--hard" in sys.argv:
        main_hard(_cfg, _cfg_path.parent)
    else:
        main(sys.argv[1])
