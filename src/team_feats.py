"""팀원 노트북(etc/)의 피처를 우리 fold 규칙으로 다시 만든다 — 팀원 모델이 기존 멤버가 틀리는 행을 맞히는지 재기 위해 (2026-11-30, 사용자 요청).

train.py의 target_enc(NestedTE)와 같은 자리에 들어간다: config `team_feats: {parts: [...]}`.
fold_features(k)는 바깥 fold k의 (학습 행, 검증 행, test 행) 열을, full_features()는 test refit용 (train 전체, test) 열을 낸다.
라벨을 쓰는 열은 팀원 노트북과 같은 방식으로 만든다 — 학습 행은 학습 fold 안 cross-fit(llr_sum·v5_targeted) 또는 학습 fold 통계를
그대로(jy_te, 팀원 코드와 같다), 검증·test 행은 학습 fold 전체의 통계. full_features의 train 행은 바깥 5 fold로 cross-fit한다.

parts:
- llr_sum: etc/LLR.ipynb `e03_llr`. DROP8을 뺀 16열마다 값(이산) 또는 학습 fold 분위 48구간의 평활 사기율 log-odds − 사전 log-odds
  (alpha 100)를 더한 열 하나. 학습 행은 안쪽 5-fold(seed 59) cross-fit
- v5_targeted: etc/fraud_advanced_v5_neural_colab.ipynb `e50_targeted`. 업종별 클래스 조건부 밀도비(risk·amount 1차원, risk×amount 2차원
  평활 히스토그램), velocity의 클래스별 spline 회귀 잔차·근사 가우스 log 밀도비, 해외거래×IP 결합 log 밀도비. 학습 행은 안쪽 5-fold
  (seed 42 + 팀원의 1부터 센 fold 번호) cross-fit. 팀원 코드를 그대로 옮겼다
- jy: etc/딥러닝_대회2 (1).ipynb 셀 6의 입력(가지치기 전). 비율 4개(train+test 그대로), 범주 5개 + cvv_retry_count의 빈도(train+test),
  같은 6열의 평활 평균 target encoding(smoothing 10, 학습 fold 통계를 학습 행에도 그대로 — 팀원 코드와 같다)
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import logit
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

PARTS = ("llr_sum", "v5_targeted", "jy")
DROP8 = ["card_age_months", "account_balance_usd", "distance_from_home_km", "time_of_day_hour", "day_of_week",
         "card_type", "channel", "device_type"]
FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
         "is_ai_generated_scam_attempt"]


# ------------------------------------------------------------------ llr_sum (etc/LLR.ipynb 셀 14)

def _bucket_codes(frames, col, discrete):
    a = frames[0]
    if discrete or a[col].nunique() <= 100:
        levels = pd.Index(a[col].astype(str).unique())
        return [levels.get_indexer(f[col].astype(str)) for f in frames], len(levels)
    edges = np.unique(np.quantile(a[col].to_numpy(float), np.linspace(0, 1, 49)))[1:-1]
    return [np.searchsorted(edges, f[col].to_numpy(float), side="right") for f in frames], len(edges) + 1


def _llr_lookup(codes, labels, n_bins, alpha=100):
    prior = float(np.mean(labels))
    ok = codes >= 0
    count = np.bincount(codes[ok], minlength=n_bins)
    fraud = np.bincount(codes[ok], weights=labels[ok], minlength=n_bins)
    return logit((fraud + alpha * prior) / (count + alpha)) - logit(prior)


def _apply(codes, table):
    out = np.zeros(len(codes), np.float32)
    ok = codes >= 0
    out[ok] = table[codes[ok]]
    return out


def llr_sum(a, others, labels, cat_like, inner_seed=59):
    """a: 학습 행, others: 학습 fold 통계로 바꿀 프레임들. 학습 행은 안쪽 5-fold cross-fit."""
    cols = [c for c in a.columns if c not in DROP8]
    splits = list(StratifiedKFold(5, shuffle=True, random_state=inner_seed).split(a, labels))
    sums = [np.zeros(len(f), np.float32) for f in (a, *others)]
    for col in cols:
        codes, n_bins = _bucket_codes((a, *others), col, col in cat_like)
        for ti, vi in splits:
            sums[0][vi] += _apply(codes[0][vi], _llr_lookup(codes[0][ti], labels[ti], n_bins))
        table = _llr_lookup(codes[0], labels, n_bins)
        for j in range(1, len(sums)):
            sums[j] += _apply(codes[j], table)
    return [pd.DataFrame({"llr_sum": s}) for s in sums]


# ------------------------------------------------------------------ v5_targeted (etc/fraud_advanced_v5_neural_colab.ipynb 셀 9·11)

DENS_BINS, JOINT_BINS, SMOOTH = 48, 20, 1.3
RISK, AMOUNT, MERCHANT = "merchant_risk_score", "amount_usd", "merchant_category"
COUNT, HOURS, VELOCITY = "txn_count_last_24h", "hours_since_last_txn", "velocity_score"
FOREIGN, IP = "is_foreign_transaction", "ip_country_mismatch"


def _logratio(p, q):
    return np.clip(np.log(np.maximum(p, 1e-12)) - np.log(np.maximum(q, 1e-12)), -12, 12)


def _category_codes(frames, col):
    vocab = pd.Index(frames[0][col].astype(str).unique())
    return [vocab.get_indexer(f[col].astype(str)) for f in frames], len(vocab)


def _axis_coords(frames, col, bins, logged=False):
    vals = [np.log1p(np.maximum(f[col].to_numpy(float), 0)) if logged else f[col].to_numpy(float) for f in frames]
    lo, hi = np.quantile(vals[0], [.001, .999])
    hi = max(hi, lo + 1e-6)
    return [np.clip((v - lo) / (hi - lo) * bins - .5, 0, bins - 1) for v in vals]


def _smooth_mass(count, prior=None, alpha=0):
    a = gaussian_filter(count.astype(float), SMOOTH, mode="reflect")
    a += (alpha * prior if prior is not None else .05)
    return a / a.sum()


def _evaluate_mass(m, coords):
    return map_coordinates(m, np.vstack(coords), order=1, mode="nearest", prefilter=False)


def _conditional_density(frames, labels, cols, bins):
    cats, ncat = _category_codes(frames, MERCHANT)
    coords = [_axis_coords(frames, col, bins, col == AMOUNT) for col in cols]
    shape = (bins,) * len(cols)
    idx = np.ravel_multi_index(tuple(np.rint(v[0]).astype(int) for v in coords), shape)
    total = int(np.prod(shape))
    global_mass, group_mass = [], []
    for cl in (0, 1):
        mask = labels == cl
        gm = _smooth_mass(np.bincount(idx[mask], minlength=total).reshape(shape))
        global_mass.append(gm)
        group = []
        for j in range(ncat):
            sub = mask & (cats[0] == j)
            count = np.bincount(idx[sub], minlength=total).reshape(shape)
            group.append(_smooth_mass(count, gm, alpha=100 if len(cols) == 1 else 300))
        group_mass.append(group)
    output = []
    for k, f in enumerate(frames[1:], 1):
        xs = [v[k] for v in coords]
        den, percent = [], None
        for cl in (0, 1):
            p = _evaluate_mass(global_mass[cl], xs)
            if cl == 0 and len(cols) == 1:
                percent = np.interp(xs[0], np.arange(bins), np.cumsum(global_mass[0]))
            for j in range(ncat):
                m = cats[k] == j
                if m.any():
                    p[m] = _evaluate_mass(group_mass[cl][j], [v[m] for v in xs])
                    if cl == 0 and percent is not None:
                        percent[m] = np.interp(xs[0][m], np.arange(bins), np.cumsum(group_mass[0][j]))
            den.append(p)
        result = [_logratio(den[1], den[0])]
        if percent is not None:
            result.extend([percent, np.log(np.maximum(den[0], 1e-12))])
        output.append(result)
    return output


def _merchant_features(frames, labels):
    out = [{} for _ in frames[1:]]
    for col, prefix in [(RISK, "risk"), (AMOUNT, "amount")]:
        for d, values in zip(out, _conditional_density(frames, labels, [col], DENS_BINS)):
            for suffix, v in zip(["llr", "normal_cdf", "normal_logmass"], values):
                d[f"m_{prefix}_{suffix}"] = v
    for d, values in zip(out, _conditional_density(frames, labels, [RISK, AMOUNT], JOINT_BINS)):
        d["j_risk_amount_llr"] = values[0]
        d["j_dependence_llr"] = values[0] - d["m_risk_llr"] - d["m_amount_llr"]
    return out


def _velocity_features(frames, labels):
    h = [np.log1p(np.maximum(f[HOURS].to_numpy(float), 0)).reshape(-1, 1) for f in frames]
    cap = max(1., np.quantile(frames[0][COUNT], .999))
    counts = [np.clip(f[COUNT].to_numpy(float), 0, cap) / cap for f in frames]
    spl = SplineTransformer(n_knots=7, degree=3, knots="quantile", include_bias=False, extrapolation="constant")
    spl.fit(h[0])
    designs = []
    for hh, cc in zip(h, counts):
        s = spl.transform(hh)
        col = cc[:, None]
        designs.append(np.column_stack([cc, cc ** 2, s, s * col, s * col ** 2]))
    v = [f[VELOCITY].to_numpy(float) for f in frames]
    out = [{} for _ in frames[1:]]
    logs = []
    for cl in (0, 1):
        mask = labels == cl
        reg = Ridge(alpha=5.).fit(designs[0][mask], v[0][mask])
        residual = v[0][mask] - reg.predict(designs[0][mask])
        scale_model = Ridge(alpha=20.).fit(designs[0][mask], np.log(residual ** 2 + 1.))
        rawscale = np.exp(.5 * scale_model.predict(designs[0][mask]))
        factor = np.clip(np.sqrt(np.mean((residual / rawscale) ** 2)), .5, 5.)
        cl_logs = []
        for k, d in enumerate(out, 1):
            mu = reg.predict(designs[k])
            sigma = np.clip(factor * np.exp(.5 * scale_model.predict(designs[k])), 1., 100.)
            r = v[k] - mu
            z = np.clip(r / sigma, -12, 12)
            d[f"v_mean_{cl}"], d[f"v_resid_{cl}"], d[f"v_z_{cl}"], d[f"v_scale_{cl}"] = mu, r, z, sigma
            cl_logs.append(-.5 * z ** 2 - np.log(sigma))
        logs.append(cl_logs)
    lo, hi = np.min(v[0]), np.max(v[0])
    for k, d in enumerate(out, 1):
        d["v_llr_gaussian"] = np.clip(logs[1][k - 1] - logs[0][k - 1], -12, 12)
        d["v_at_lower"] = (v[k] <= lo).astype(float)
        d["v_at_upper"] = (v[k] >= hi).astype(float)
    return out


def _geo_features(frames, labels):
    def code(f):
        return 2 * f[FOREIGN].to_numpy(int) + f[IP].to_numpy(int)

    idx = code(frames[0])
    masses = []
    for cl in (0, 1):
        count = np.bincount(idx[labels == cl], minlength=4) + 2.
        masses.append(count / count.sum())
    cond = [p.reshape(2, 2) / p.reshape(2, 2).sum(axis=1, keepdims=True) for p in masses]
    return [{"g_joint_llr": _logratio(masses[1][code(f)], masses[0][code(f)]),
             "g_cond_llr": _logratio(cond[1].ravel()[code(f)], cond[0].ravel()[code(f)])} for f in frames[1:]]


def _generate(frames, labels):
    out = _merchant_features(frames, labels)
    for extra in [_velocity_features(frames, labels), _geo_features(frames, labels)]:
        for d, e in zip(out, extra):
            d.update(e)
    return [pd.DataFrame(d, dtype=np.float32).replace([np.inf, -np.inf], np.nan).fillna(0.) for d in out]


def v5_targeted(a, others, labels, inner_seed):
    """학습 행은 안쪽 5-fold cross-fit, others는 학습 행 전체 통계 (팀원 crossfit과 같다)."""
    rest = _generate((a, *others), labels)
    train_f = pd.DataFrame(np.nan, index=np.arange(len(a)), columns=rest[0].columns, dtype=np.float32)
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=inner_seed).split(a, labels):
        f, = _generate((a.iloc[ti], a.iloc[vi]), labels[ti])
        train_f.iloc[vi] = f.to_numpy()
    assert np.isfinite(train_f.to_numpy()).all()
    return [train_f, *rest]


# ------------------------------------------------------------------ jy (etc/딥러닝_대회2 (1).ipynb 셀 6)

def jy_static(both, cat_cols):
    f = pd.DataFrame(index=both.index)
    f["amount_to_balance_ratio"] = both["amount_usd"] / (both["account_balance_usd"] + 1.0)
    f["implied_speed_kmh"] = both["distance_from_home_km"] / (both["hours_since_last_txn"] + 0.01)
    f["security_flag_sum"] = both[FLAGS].sum(axis=1)
    f["dispute_per_month"] = both["prior_disputes"] / (both["card_age_months"] + 1.0)
    for c in list(cat_cols) + ["cvv_retry_count"]:
        s = both[c].astype(str)
        f[f"{c}_freq"] = s.map(s.value_counts()).astype(float)
    return f.astype(np.float32).reset_index(drop=True)


def jy_te(a, others, labels, cat_cols, smoothing=10):
    g = float(labels.mean())
    out = [pd.DataFrame(index=np.arange(len(f))) for f in (a, *others)]
    for c in list(cat_cols) + ["cvv_retry_count"]:
        keys = a[c].astype(str).to_numpy()
        stats = pd.DataFrame({"k": keys, "y": labels}).groupby("k")["y"].agg(["count", "mean"])
        te_map = (stats["count"] * stats["mean"] + smoothing * g) / (stats["count"] + smoothing)
        for o, f in zip(out, (a, *others)):
            o[f"{c}_te"] = f[c].astype(str).map(te_map).astype(float).fillna(g).to_numpy(np.float32)
    return out


# ------------------------------------------------------------------ train.py 연결

class TeamFeats:
    """NestedTE와 같은 자리(train.py의 te)에 들어가는 객체."""

    def __init__(self, both, y, fold, cfg, cat_cols):
        parts = list(cfg.get("parts") or [])
        bad = set(parts) - set(PARTS)
        if bad or not parts:
            raise ValueError(f"team_feats parts는 {PARTS} 중에서 고른다: {parts}")
        self.parts, self.n = parts, len(y)
        self.y, self.fold, self.K = np.asarray(y), np.asarray(fold), int(np.max(fold)) + 1
        self.both = both.reset_index(drop=True)
        self.cat_cols = list(cat_cols)
        self.cat_like = set(cat_cols) | set(FLAGS)
        self.static = jy_static(self.both, self.cat_cols) if "jy" in parts else None
        self.columns = None
        self.screen_columns, self.joint_columns, self.tau, self.jm = [], [], {}, None
        self.extra_groups = {}
        # 열 이름은 첫 fold를 만들 때 정해진다. train.py가 col_group을 적을 때 쓰므로 여기서 이름만 먼저 정한다
        names = []
        if "llr_sum" in parts:
            names.append("llr_sum")
        if "v5_targeted" in parts:
            names += [f"m_{p}_{s}" for p in ("risk", "amount") for s in ("llr", "normal_cdf", "normal_logmass")]
            names += ["j_risk_amount_llr", "j_dependence_llr"]
            names += [f"v_{s}_{cl}" for cl in (0, 1) for s in ("mean", "resid", "z", "scale")]
            names += ["v_llr_gaussian", "v_at_lower", "v_at_upper", "g_joint_llr", "g_cond_llr"]
        if "jy" in parts:
            names += list(self.static.columns) + [f"{c}_te" for c in self.cat_cols + ["cvv_retry_count"]]
        self.columns = names
        self.extra_groups = {c: "team" for c in names}

    def _make(self, tr_rows, other_rows, k_seed):
        """tr_rows: 학습 행(라벨 사용), other_rows: 그 통계로 바꿀 행 묶음들(검증·test)."""
        a = self.both.iloc[tr_rows].reset_index(drop=True)
        others = [self.both.iloc[r].reset_index(drop=True) for r in other_rows]
        lab = self.y[tr_rows]
        blocks = []
        if "llr_sum" in self.parts:
            blocks.append(llr_sum(a, others, lab, self.cat_like))
        if "v5_targeted" in self.parts:
            blocks.append(v5_targeted(a, others, lab, inner_seed=42 + k_seed))
        if "jy" in self.parts:
            st = [self.static.iloc[r].reset_index(drop=True) for r in (tr_rows, *other_rows)]
            blocks.append(st)
            blocks.append(jy_te(a, others, lab, self.cat_cols))
        frames = [pd.concat([b[i] for b in blocks], axis=1) for i in range(1 + len(other_rows))]
        return [f[self.columns].astype(np.float32) for f in frames]

    def fold_features(self, k, keep=None):
        tr = np.where(self.fold != k)[0]
        va = np.where(self.fold == k)[0]
        te = np.arange(self.n, len(self.both))
        out = self._make(tr, [va, te], k + 1)  # 팀원 seed: 42 + (1부터 센 fold 번호)
        return out if keep is None else [f[[c for c in f.columns if c in keep]] for f in out]

    def full_features(self, keep=None):
        """test refit용. train 행은 바깥 fold로 cross-fit(자기 fold를 뺀 4개 fold의 통계), test는 train 전체 통계."""
        tr_all = np.empty((self.n, len(self.columns)), np.float32)
        for j in range(self.K):
            rows_j = np.where(self.fold == j)[0]
            _, f_j = self._make(np.where(self.fold != j)[0], [rows_j], j + 1)
            tr_all[rows_j] = f_j.to_numpy()
        _, f_te = self._make(np.arange(self.n), [np.arange(self.n, len(self.both))], 0)
        out = [pd.DataFrame(tr_all, columns=self.columns), f_te]
        return out if keep is None else [f[[c for c in f.columns if c in keep]] for f in out]
