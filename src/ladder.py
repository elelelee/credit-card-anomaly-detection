"""logit 순위 공간에서 기준 파일을 멤버 쪽으로 한 걸음씩 옮긴다 (goodpjw2008 "LM Ladder"의 걸음 탐색을 nested로).

실행: python src/ladder.py exp/<exp_id>/config.yaml
config 키: exp_id, pipeline, base(출발 파일의 exp_id), members(옮겨 갈 멤버 exp_id 목록),
delta(기울기를 잴 이동 크기, 기본 0.02), top_k(한 걸음에 움직일 멤버 수, 기본 20),
etas(걸음 크기 후보 = 옮기는 가중치 절댓값의 합), max_steps(기본 10), mu(objective에 넘기는 public 예측 무게, 기본 0)
산출물: exp/<exp_id>/{oof.npy, pred.npy, metrics.json, steps.json}, sub/<exp_id>.csv

    x(w) = (1 − Σw)·L(base) + Σ_k w_k·L(m_k),   L(v) = logit((rank(v) − 0.5) / n)

L은 AUC가 순서만 본다는 점을 쓴다. 멤버마다 눈금이 다른 확률을 순위로 바꿔 한 눈금에 놓고, logit으로 양 끝을 펴서
상위 구간의 순서 차이가 크게 들어가게 한다. test는 test 안의 순위로 바꾼다. w_k < 0이면 그 멤버에서 멀어진다.

걸음 하나 (적합 fold 행만 본다):
  1. 방향: 멤버마다 ±delta만큼 옮겼을 때 적합 행 AUC의 양쪽 차분 g_k (점, 1점 = 0.00001). 공개 노트북의 'appetite'를
     양쪽으로 잰 것이다. |g| 상위 top_k만 남기고 d = g / Σ|g|. 그래서 η는 그 걸음에서 옮기는 가중치 절댓값의 합이다
  2. 크기: etas의 η마다 x(η·d)의 fold별·합친 변화를 objective()에 넣고 가장 큰 η를 고른다. 그 값이 0 이하면 멈춘다
  3. 받은 걸음의 결과를 L로 다시 순위화해 다음 걸음의 기준으로 쓴다
nested: 바깥 fold f마다 나머지 fold로 걸음들을 고르고, 같은 걸음을 f 행에 적용한다. 이렇게 모은 OOF가 대표 점수다.
제출 파일은 모든 fold로 고른 걸음을 test에 적용한 것이다.
기준 파일이 스택이면 적합 행의 기준 예측은 fold f 라벨도 본 메타에서 나왔다. 이 몫의 낙관은 공개 노트북의 nested와 같다.

모든 멤버가 같은 folds.csv로 학습됐다는 전제다(blend.py와 같음).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, load_target, load_test_ids  # noqa: E402
from metric import competition_metric  # noqa: E402

PT = 1e5  # 1점 = AUC 0.00001


def L(v):
    """logit 순위. 동점은 평균 순위를 받는다."""
    u = (rankdata(v) - 0.5) / len(v)
    return np.log(u / (1 - u))


def U(v):
    """순위 비율 (0, 1). 산출물은 이것으로 저장한다 — logit(U) = L이라 다음 단계에서 그대로 멤버로 쓸 수 있다."""
    return (rankdata(v) - 0.5) / len(v)


def objective(fold_gain, pooled_gain, forecast=None, mu=0.0):
    """후보 걸음 하나의 점수. 클수록 좋고, 후보 중 가장 큰 값이 0 이하면 걸음을 멈춘다.

    fold_gain: 적합 fold별 AUC 변화 (점). nested에서는 4개, 제출용 전체 적합에서는 5개
    pooled_gain: 적합 fold 행을 합쳐 잰 AUC 변화 (점). 대표 점수(전체 OOF AUC)와 같은 방식
    forecast: public 점수 변화 예측 (점). board model이 아직 없어 지금은 항상 None
    mu: forecast에 줄 무게 (config `mu`)
    """
    # TODO(사용자): 5~10줄. 무엇을 "좋은 걸음"으로 볼지 정한다
    raise NotImplementedError("src/ladder.py objective()를 채운다")


def apply(base, M, w):
    """base에서 w({멤버 index: 가중치}) 만큼 옮긴 값. 순위화 전."""
    x = (1.0 - sum(w.values())) * base
    for k, v in w.items():
        x = x + v * M[k]
    return x


def choose_step(base, M, y, groups, cfg):
    """base(전체 행의 L 값)에서 한 걸음을 고른다. groups(적합 fold별 행 index)만 본다. 반환: (w 또는 None, 기록)"""
    rows = np.concatenate(groups)
    yr, br = y[rows], base[rows]
    a0 = roc_auc_score(yr, br)
    a0_f = [roc_auc_score(y[g], base[g]) for g in groups]
    delta = cfg.get("delta", 0.02)
    # 양쪽 차분. 기준이 이미 꼭대기 근처면 한쪽 차분은 어느 멤버 쪽이든 음수(곡률)라 기울기로 쓸 수 없다
    g = np.array([PT * (roc_auc_score(yr, br + delta * (M[k, rows] - br))
                        - roc_auc_score(yr, br - delta * (M[k, rows] - br))) / 2 for k in range(len(M))])
    sel = np.argsort(-np.abs(g))[: cfg.get("top_k", 20)]
    if np.abs(g[sel]).sum() == 0:
        return None, {"stop": "기울기 0"}
    d = g[sel] / np.abs(g[sel]).sum()

    cands, best = [], None
    for eta in cfg.get("etas", [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]):
        w = {int(k): float(eta * v) for k, v in zip(sel, d)}
        x = apply(base, M, w)
        fold_gain = np.array([PT * (roc_auc_score(y[gi], x[gi]) - a) for gi, a in zip(groups, a0_f)])
        pooled = PT * (roc_auc_score(yr, x[rows]) - a0)
        score = float(objective(fold_gain, pooled, None, cfg.get("mu", 0.0)))
        cands.append({"eta": eta, "score": round(score, 3), "pooled": round(pooled, 2),
                      "fold_gain": np.round(fold_gain, 2).tolist()})
        if best is None or score > best[0]:
            best = (score, w)
    rec = {"appetite_top": {int(k): round(float(g[k]), 2) for k in sel[:5]}, "candidates": cands}
    if best[0] <= 0:
        rec["stop"] = "objective ≤ 0"
        return None, rec
    return best[1], rec


def run_ladder(B0, M, y, fold, cfg, fit_folds):
    """B0(기준의 L 값)에서 fit_folds 행으로 걸음을 고른다. 반환: 걸음 목록(각각 {멤버 index: 가중치}), 기록"""
    groups = [np.flatnonzero(fold == k) for k in fit_folds]
    base, steps, recs = B0, [], []
    for _ in range(cfg.get("max_steps", 10)):
        w, rec = choose_step(base, M, y, groups, cfg)
        recs.append(rec)
        if w is None:
            break
        steps.append(w)
        base = L(apply(base, M, w))
    return steps, recs


def replay(B0, M, steps):
    """같은 걸음들을 다른 배열(OOF 전체 행이나 test)에 적용한다."""
    x = B0
    for w in steps:
        x = L(apply(x, M, w))
    return x


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id, members = config_path.parent, cfg["exp_id"], cfg["members"]
    assert exp_dir.name == exp_id

    y, fold = load_target()
    n_folds = int(fold.max()) + 1

    def load(m, part):
        return np.load(ROOT / "exp" / m / f"{part}.npy").astype(np.float64)

    B0, B0t = L(load(cfg["base"], "oof")), L(load(cfg["base"], "pred"))
    M = np.stack([L(load(m, "oof")) for m in members])
    Mt = np.stack([L(load(m, "pred")) for m in members])

    def named(w):
        return {members[k]: round(v, 5) for k, v in sorted(w.items(), key=lambda kv: -abs(kv[1]))}

    def fold_auc(x):
        return np.array([competition_metric(y[fold == k], x[fold == k]) for k in range(n_folds)])

    base_auc, base_fold = competition_metric(y, B0), fold_auc(B0)
    print(f"기준 {cfg['base']}: OOF AUC {base_auc:.5f}, 멤버 {len(members)}개")

    oof, outer = np.empty_like(B0), []
    for f in range(n_folds):
        steps, recs = run_ladder(B0, M, y, fold, cfg, [k for k in range(n_folds) if k != f])
        x = replay(B0, M, steps)
        oof[fold == f] = x[fold == f]
        ch = PT * (competition_metric(y[fold == f], x[fold == f]) - base_fold[f])
        print(f"  바깥 fold {f}: 걸음 {len(steps)}개, 채점 fold 변화 {ch:+.1f}점")
        outer.append({"fold": f, "n_steps": len(steps), "scored_change": round(ch, 2),
                      "steps": [named(w) for w in steps], "records": recs})

    steps, recs = run_ladder(B0, M, y, fold, cfg, list(range(n_folds)))
    insample = replay(B0, M, steps)
    pred = replay(B0t, Mt, steps)

    oof_auc, fa = competition_metric(y, oof), fold_auc(oof)
    nested_fold = PT * (fa - base_fold)
    metrics = dict(
        exp_id=exp_id,
        base=cfg["base"],
        members=members,
        oof_auc=round(oof_auc, 5),
        fold_auc=[round(a, 5) for a in fa],
        fold_std=round(float(np.std(fa)), 5),
        base_oof_auc=round(base_auc, 5),
        nested_change=dict(pooled=round(PT * (oof_auc - base_auc), 2), fold=np.round(nested_fold, 2).tolist(),
                           folds_up=int((nested_fold > 0).sum())),
        full_fit=dict(n_steps=len(steps), insample_change=round(PT * (competition_metric(y, insample) - base_auc), 2),
                      total_moved=round(sum(sum(abs(v) for v in w.values()) for w in steps), 4)),
        outer=outer,
        cfg={k: cfg.get(k) for k in ("delta", "top_k", "etas", "max_steps", "mu")},
    )
    np.save(exp_dir / "oof.npy", U(oof).astype(np.float32))
    np.save(exp_dir / "pred.npy", U(pred).astype(np.float32))
    (exp_dir / "steps.json").write_text(json.dumps({"steps": [named(w) for w in steps], "records": recs},
                                                   indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "sub").mkdir(exist_ok=True)
    pd.DataFrame({"id": load_test_ids(), "is_fraud": U(pred)}).to_csv(ROOT / "sub" / f"{exp_id}.csv", index=False)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"nested OOF AUC {oof_auc:.5f} (기준 대비 {metrics['nested_change']['pooled']:+.1f}점, "
          f"{metrics['nested_change']['folds_up']}/{n_folds} fold 상승) · 제출용 걸음 {len(steps)}개, "
          f"in-sample {metrics['full_fit']['insample_change']:+.1f}점")


if __name__ == "__main__":
    main(sys.argv[1])
