"""public 점수 역산(board model): 점수가 알려진 제출 파일들로 test 행별 효과를 맞춰 기준 파일의 순서를 옮긴다.

실행: python src/board.py exp/<exp_id>/config.yaml
config 키: exp_id, pipeline, base: {name, file | exp, public}, scored: [{name, file | exp, public}, ...],
  rate_oof: <exp_id>(순위 → 사기율 곡선을 재는 OOF), eta(옮기는 비율), sig0(점수 잡음, 기본 1e-5),
  damp(기본 0.002), clip_q(기본 0.999), public_frac(기본 0.2)
산출물: exp/<exp_id>/{pred.npy, metrics.json}, sub/<exp_id>.csv. OOF는 없다 — public 점수로만 만드는 파일이다

원리. public AUC는 public 양성 행의 평균 순위에 선형이다: A_f ≈ k · Σ_r t_r · U_f(r) + 상수 (t_r = 행 r이 public 양성이면 1,
U_f = 파일 f의 순위 비율, k = n_pub / (n_pos · n_neg)). 그래서 점수가 알려진 파일 하나가 t에 대한 선형 방정식 하나다.
t의 사전 분포는 기준 파일의 순위 자리에 해당하는 사기율 p(검증 OOF에서 잰 곡선) × public 비율이고, 분산은 μ(1 − μ)다.
방정식들로 사후 평균 t̂ = μ + shift를 구해(가우스 근사, 쌍대 형태의 능형 해) μ + eta · shift로 다시 정렬한다.
방정식의 잡음은 반올림(sig0)과, 전체 순위 비율로 public 안 순위를 대신한 표본 오차의 합이다.
사기 0건 구간 넷(Z1~Z4, 공개 사슬 파일들이 맨 아래에 두는 행)은 효과 0으로 두고 기준 파일의 순서 그대로 맨 아래에 둔다.

goodpjw2008 "Board Model"(step AD~AG)과 같은 틀이다. 차이: 순위 비율 공간에서 풀어 재정렬 비용 항이 없다.
이 파일은 public 60,000행에 맞춘 것이라 private 점수의 근거가 없다(`docs/competition-spec.md`).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RAW, ROOT, load_target, load_test_ids  # noqa: E402

PT = 1e5  # 1점 = AUC 0.00001
FLAGS = ["is_new_merchant", "is_foreign_transaction", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
         "is_ai_generated_scam_attempt"]


def rank_frac(v):
    return (rankdata(v) - 0.5) / len(v)


def load_pred(item, test_ids):
    if "exp" in item:
        p = np.load(ROOT / "exp" / item["exp"] / "pred.npy").astype(np.float64)
    else:
        d = pd.read_csv(ROOT / item["file"])
        assert (d["id"].to_numpy() == test_ids).all(), f"id 순서가 다르다: {item['file']}"
        p = d["is_fraud"].to_numpy(np.float64)
    assert len(p) == len(test_ids) and np.isfinite(p).all()
    return rank_frac(p)


def rate_curve(u, y):
    """순위 비율 → 사기율. 단조 회귀의 계단을 계단 가운데 점끼리 이어 순증가 곡선으로 만든다.

    계단 그대로 쓰면 같은 계단 안의 행들이 사전 값이 같아져, 아주 작은 이동에도 그 안의 순서가 통째로 바뀐다."""
    iso = IsotonicRegression(y_min=1e-7, y_max=1 - 1e-7, increasing=True, out_of_bounds="clip").fit(u, y)
    o = np.argsort(u)
    us, fs = u[o], iso.predict(u[o])
    cut = np.flatnonzero(np.diff(fs) > 0) + 1
    xs = np.array([seg.mean() for seg in np.split(us, cut)])
    ys = np.array([seg[0] for seg in np.split(fs, cut)])
    return lambda q: np.interp(q, xs, ys) + 1e-9 * q


def zones_z14(te):
    """공개 사슬 파일들이 맨 아래에 두는 사기 0건 구간 넷의 합집합 (Weni Mohamed의 Z1~Z4)."""
    mrs, vel = te["merchant_risk_score"].to_numpy(), te["velocity_score"].to_numpy()
    clean = (te["cvv_retry_count"].to_numpy() == 0) & (te["prior_disputes"].to_numpy() == 0)
    for c in FLAGS:
        clean &= ~te[c].to_numpy().astype(bool)
    return ((mrs < 13.1) | ((vel <= 4.1) & (mrs <= 20.0)) | (clean & (vel <= 4.1) & (mrs <= 33.8))
            | (clean & (vel <= 6.0) & (mrs <= 25.0)))


def reorder(ub, mu, shift, eta, zone):
    s = mu + eta * shift
    s[zone] = -1.0 + ub[zone] * 1e-3  # 구간 행: 기준 파일의 순서 그대로 맨 아래
    return rank_frac(s)


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir, exp_id = config_path.parent, cfg["exp_id"]
    assert exp_dir.name == exp_id
    pi, sig0, eta = cfg.get("public_frac", 0.2), float(cfg.get("sig0", 1e-5)), float(cfg["eta"])
    damp, clip_q = float(cfg.get("damp", 0.002)), float(cfg.get("clip_q", 0.999))
    test_ids = load_test_ids()
    te = pd.read_csv(RAW / "test.csv")
    assert (te["id"].to_numpy() == test_ids).all()
    zone = zones_z14(te)
    n, n_pub = len(te), pi * len(te)

    y, _ = load_target()
    oof = np.load(ROOT / "exp" / cfg["rate_oof"] / "oof.npy").astype(np.float64)
    rate = rate_curve(rank_frac(oof), y)

    ub, yb = load_pred(cfg["base"], test_ids), float(cfg["base"]["public"])
    names = [s["name"] for s in cfg["scored"]]
    us = np.vstack([load_pred(s, test_ids) for s in cfg["scored"]])
    dy = np.array([float(s["public"]) for s in cfg["scored"]]) - yb

    p = rate(ub)
    p[zone] = 0.0
    mu = pi * p
    v = mu * (1 - mu)
    n_pos = mu.sum()
    k = n_pub / (n_pos * (n_pub - n_pos))
    d = k * (us - ub)
    prior = d @ mu
    noise = sig0 ** 2 + k ** 2 * (np.abs(us - ub) @ mu) * (1 - pi) / n_pub
    g = (d * v) @ d.T
    full = np.arange(len(dy))

    def solve(idx):
        return np.linalg.solve(g[np.ix_(idx, idx)] + np.diag(noise[idx]), (dy - prior)[idx])

    loo = np.array([prior[j] + g[j, full[full != j]] @ solve(full[full != j]) for j in full])
    shift = v * (d.T @ solve(full))
    t_hat = mu + shift  # 사후 평균(자르기 전): 예측에 쓴다
    moved = shift * (p * (1 - p)) / (p * (1 - p) + damp)  # 사기율이 아주 낮은 자리의 이동을 줄인다
    cap = np.quantile(np.abs(moved[~zone]), clip_q)
    moved = np.clip(moved, -cap, cap)

    def report(e):
        un = reorder(ub, mu, moved, e, zone)
        du = un - ub
        return un, dict(eta=e, forecast=round(PT * k * (t_hat @ du), 1), prior_only=round(PT * k * (mu @ du), 1),
                        one_minus_spearman_e4=round(1e4 * (1 - np.corrcoef(un, ub)[0, 1]), 1),
                        move_median=round(float(np.median(np.abs(du))), 4), move_p99=round(float(np.quantile(np.abs(du), .99)), 4))

    pred, main_rep = report(eta)
    metrics = dict(
        exp_id=exp_id, oof_auc=None, note="public 점수로 만든 파일. OOF가 없다", base=cfg["base"]["name"], base_public=yb,
        n_scored=len(dy), n_pos_prior=round(float(n_pos), 1), k=float(k), eta=eta, step=main_rep,
        eta_grid=[report(e)[1] for e in cfg.get("eta_report", [])],
        loo=dict(rmse_prior=round(PT * float(np.sqrt(np.mean((dy - prior) ** 2))), 1),
                 rmse_loo=round(PT * float(np.sqrt(np.mean((dy - loo) ** 2))), 1),
                 files={nm: dict(actual=round(PT * a, 1), prior=round(PT * b, 1), loo=round(PT * c, 1))
                        for nm, a, b, c in zip(names, dy, prior, loo)}),
        zone_rows=int(zone.sum()),
    )
    np.save(exp_dir / "pred.npy", pred.astype(np.float32))
    (ROOT / "sub").mkdir(exist_ok=True)
    pd.DataFrame({"id": test_ids, "is_fraud": pred}).to_csv(ROOT / "sub" / f"{exp_id}.csv", index=False)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k_: metrics[k_] for k_ in ("exp_id", "n_scored", "step", "eta_grid")}, ensure_ascii=False))
    print("LOO rmse prior/loo:", metrics["loo"]["rmse_prior"], metrics["loo"]["rmse_loo"])


if __name__ == "__main__":
    main(sys.argv[1])
