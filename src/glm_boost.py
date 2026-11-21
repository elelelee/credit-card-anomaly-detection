"""값·자릿수·GPT-2 토큰 키 GLM과 그 GLM에서 시작하는 얕은 LightGBM 멤버 (01-gbdt, CPU).

실행: python src/glm_boost.py exp/<exp_id>/config.yaml
방법은 megayak의 공개 노트북 "S6E11 | Fast Per-Value + Digit Encodings | Shallow-Tree Stack"(Apache 2.0, v17,
data/raw/public/kernel__megayak__s6e11-per-value-digit-te-shallow-tree-stack/source)을 우리 규칙으로 옮긴 것이다.

키(각각 범주로 보고 fold 밖 사기율로 바꾼다, train+test로 코드를 정한다 — 라벨 미사용):
- v_<열>: 24개 열의 값 그대로 / FLOATS 6개의 cents(소수 두 자리)·int(정수부)·ten(정수부/10)·dec(소수 한 자리까지)·
  l1·l2(정수부 길이 + 앞 1·2자리) / GPT-2 토큰 키 t1·t2·tl·tn(CSV에 쓰인 문자열을 " " + 값으로 자른 첫·둘째·마지막 토큰과 개수)
- 비가산 조합 키(GLM·부스팅 전용): 공개 노트북이 열 쌍 276개에서 고른 후보 13개 중, 바깥 fold의 학습 행으로 잰 G 통계가
  1.2 × 자유도를 넘는 것만 쓴다(nested — 공개 쪽은 train 전체로 골랐다)
- gen: 소수 토큰의 사기율을 같은 무리의 열끼리 공유한 값(필드 사기율을 그 공유 사기율 쪽으로 당긴다)과 (마지막 정수 토큰, 소수) 키
target encoding: m-추정(평활 smooth, 기본 20). 바깥 fold의 학습 행은 안쪽 5-fold로, 검증·test 행은 학습 행 전체로 계산한다.

멤버(config members):
- glm: [logit(TE) 표준화 (조합 키·gen 포함), bool 6, 범주 원-핫] → LR(C, newton-cholesky, 수렴). 학습 행 전체로 맞춘다
- glm_cnt: glm + 키마다 train+test 값 빈도의 log(표준화)
- boost / boost_c: glm / glm_cnt의 logit을 init_score로 둔 LightGBM(잎 4). 입력은 원본 30열(범주 코드, cents 포함) + TE 전부 + 키 빈도.
  nested 멈춤: 학습 행의 es_holdout(기본 0.1)을 사기 비율을 맞춰 떼고, 시작점 GLM도 나머지 행으로만 맞춘 것을 쓴다.
  멈춤 기준은 holdout logloss. 점수를 매기는 fold는 예측에만 쓴다
- boost_raw: glm_cnt에서 시작, 입력은 원본 30열 + 원본 수치 13개의 값 빈도 + 키 빈도
test 예측은 fold 모델 5개의 평균이다(확률). config seeds(개수만 쓴다): seed i마다 안쪽 TE 분할·holdout 분할·LightGBM 난수를
바꿔 확률을 평균한다(OOF·test 모두). seed 0은 seeds를 주지 않았을 때와 같다. 산출물: exp/<exp_id>/<멤버>/{oof.npy, pred.npy, metrics.json}, 부스팅은 curves.npz·curves.png도,
exp/<exp_id>/metrics.json(멤버 요약·fold별 조합 키)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curves as curves_mod  # noqa: E402
from data import RAW, ROOT, TARGET, load_folds, load_test_ids  # noqa: E402
from metric import competition_metric  # noqa: E402

CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
         "is_ai_generated_scam_attempt"]
NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
        "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
        "merchant_risk_score", "prior_disputes"]
FEATS = NUMS + FLAGS + CATS
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score",
          "merchant_risk_score"]
POOL2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
POOL1 = ["velocity_score", "merchant_risk_score"]
JOINT = [("j_category_risk", ("merchant_category", "merchant_risk_score")),
         ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
         ("j_category_amount", ("merchant_category", "q:amount_usd")),
         ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
         ("j_category_age", ("merchant_category", "customer_age")),
         ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
         ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
         ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
         ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
         ("j_scam_velocity", ("is_ai_generated_scam_attempt", "q:velocity_score")),
         ("j_age_cardage", ("customer_age", "card_age_months")),
         ("j_hour_weekday", ("time_of_day_hour", "day_of_week")),
         ("j_txn_age", ("txn_count_last_24h", "customer_age"))]


def lgt(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Data:
    """키 행렬(train+test), 키 빈도, 원본 보기, gen 무리를 한 번 만든다. 라벨은 쓰지 않는다."""

    def __init__(self):
        from tokenizers import Tokenizer

        folds = load_folds()
        tr = pd.read_csv(RAW / "train.csv")
        te = pd.read_csv(RAW / "test.csv")
        tr = folds.merge(tr, on="id", how="left", validate="one_to_one")
        te = te.set_index("id").loc[load_test_ids()].reset_index()
        self.y = tr[TARGET].astype(int).to_numpy()
        self.fold = tr["fold"].to_numpy()
        self.ntr, self.nte = len(tr), len(te)
        for df in (tr, te):
            df[FLAGS] = df[FLAGS].astype("int8")
        full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
        # CSV에 쓰인 문자열 그대로 (0.8과 0.80을 구분한다). train은 folds.csv 순서로 맞춘다
        str_tr = pd.read_csv(RAW / "train.csv", usecols=["id"] + FLOATS, dtype=str)
        str_tr["id"] = str_tr["id"].astype(np.int64)
        str_tr = folds[["id"]].merge(str_tr, on="id", how="left")
        str_te = pd.read_csv(RAW / "test.csv", usecols=["id"] + FLOATS, dtype=str)
        str_te["id"] = str_te["id"].astype(np.int64)
        str_te = str_te.set_index("id").loc[load_test_ids()].reset_index()
        STR = pd.concat([str_tr[FLOATS], str_te[FLOATS]], ignore_index=True)

        K = {}
        for c in FEATS:
            K[f"v_{c}"] = full[c].astype(str).values if c in CATS else full[c].values
        for c in FLOATS:
            x = full[c].values
            K[f"cents_{c}"] = (np.round(x * 100) % 100).astype(np.int64)
            K[f"int_{c}"] = np.floor(x).astype(np.int64)
            K[f"ten_{c}"] = np.floor(x / 10).astype(np.int64)
            K[f"dec_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)
        for c in FLOATS:
            i = pd.Series(np.floor(full[c].values).astype(np.int64)).astype(str)
            K[f"l1_{c}"] = (i.str.len() * 10 + i.str[0].astype(int)).values
            K[f"l2_{c}"] = (i.str.len() * 100 + i.str[:2].astype(int)).values
        gpt2 = Tokenizer.from_file(str(RAW / "pretrained" / "gpt2" / "tokenizer.json"))
        TOK = {}
        for c in FLOATS:
            p = TOK[c] = STR[c].map({v: gpt2.encode(" " + v).tokens for v in STR[c].unique()})
            K[f"t1_{c}"] = p.str[0].values
            K[f"t2_{c}"] = p.map(lambda t: t[1] if len(t) > 1 else "").values
            K[f"tl_{c}"] = p.str[-1].values
            K[f"tn_{c}"] = p.str.len().values
        self.base_names = list(K)
        codes = [pd.factorize(pd.Series(K[n]))[0].astype(np.int32) for n in self.base_names]
        del K
        # 조합 키 후보 13개 (사용 여부는 fold마다 G 검정으로)
        self.joint_names = [n for n, _ in JOINT]
        self.joint_parts = {}
        for name, cols in JOINT:
            parts = [pd.factorize(pd.qcut(full[c[2:]], 10, labels=False, duplicates="drop") if c.startswith("q:")
                                  else full[c])[0] for c in cols]
            k = np.zeros(len(full), np.int64)
            for u in parts:
                k = k * (u.max() + 1) + u
            codes.append(pd.factorize(k)[0].astype(np.int32))
            self.joint_parts[name] = [u.astype(np.int32) for u in parts]
        self.names = self.base_names + self.joint_names
        self.KMAT = np.column_stack(codes)
        self.NCAT = np.array([c.max() + 1 for c in codes])
        del codes
        self.KCNT = np.column_stack([np.bincount(self.KMAT[:, j])[self.KMAT[:, j]]
                                     for j in range(self.KMAT.shape[1])]).astype(np.float32)
        # 원본 보기: 수치 13 + bool 6 + 범주 코드 5 + cents 6
        RAWD = full[NUMS + FLAGS].copy()
        for c in CATS:
            RAWD[c] = pd.factorize(full[c], sort=True)[0].astype(np.int16)
        for c in FLOATS:
            RAWD[f"cents_{c}"] = (np.round(full[c].values * 100) % 100).astype(np.int16)
        self.raw_cols = list(RAWD.columns)
        self.RAWV = RAWD.values.astype(np.float32)
        self.cat_idx = [self.raw_cols.index(c) for c in CATS]
        self.CNT = np.column_stack([full[c].map(full[c].value_counts()).values for c in NUMS]).astype(np.float32)
        onehot = pd.get_dummies(full[CATS].astype(str), dtype=np.float32).values
        self.BASE = np.hstack([full[FLAGS].values.astype(np.float32), onehot])
        # gen: 소수 토큰 무리 (POOL2의 소수 두 자리·소수 첫째 자리, POOL1의 소수·마지막 정수 토큰)
        dec = lambda c: STR[c].str.split(".").str[1].astype(str)  # noqa: E731
        lit = lambda c: TOK[c].map(lambda t: t[t.index(".") - 1] if "." in t else t[-1])  # noqa: E731
        self.GROUPS = []
        for mem, fn in [(POOL2, dec), (POOL2, lambda c: dec(c).str[0]), (POOL1, dec), (POOL1, lit)]:
            v = pd.concat([fn(c) for c in mem], ignore_index=True)
            self.GROUPS.append(pd.factorize(v)[0].astype(np.int32).reshape(len(mem), -1).T.copy())
        self.MARKOV = [pd.factorize(lit(c) + "|" + dec(c))[0].astype(np.int32) for c in POOL2]

    def joint_keep(self, rows, ratio=1.2):
        """조합 키 후보 중 rows(학습 행)에서 가산 예측과 G 통계가 ratio × 자유도를 넘는 것 (in-sample, 학습 행만)."""
        y = self.y[rows].astype(np.float64)
        prior_l = lgt(np.array([y.mean()]))[0]
        keep, stats = [], {}
        for j, name in enumerate(self.joint_names):
            parts = self.joint_parts[name]
            k = self.KMAT[rows, len(self.base_names) + j]
            add = np.full(len(rows), -(len(parts) - 1) * prior_l)
            dof = 0
            for u in parts:
                ur = u[rows]
                add += lgt(np.bincount(ur, weights=y) / np.maximum(np.bincount(ur), 1))[ur]
                dof += ur.max()
            s, n = np.bincount(k, weights=y), np.bincount(k)
            r = np.bincount(k, weights=1 / (1 + np.exp(-add))) / np.maximum(n, 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = (np.where(s > 0, s * np.log(s / (n * r)), 0) + np.where(n > s, (n - s) * np.log((n - s) / (n * (1 - r))), 0))
            G, df = 2 * np.nansum(g), (n > 0).sum() - 1 - dof
            stats[name] = (round(float(G), 1), int(df))
            if G > ratio * df:
                keep.append(name)
        return keep, stats


def te_rate(k, t, ncat, prior, smooth):
    s = np.bincount(k, weights=t, minlength=ncat)
    n = np.bincount(k, minlength=ncat)
    return (s + prior * smooth) / (n + smooth)


def te_fold(D, a, others, cols, smooth, inner=5, seed=0):
    """학습 행 a는 안쪽 5-fold로, others(행 번호 배열 목록)는 a 전체로 계산한 사기율. cols: 키 열 번호."""
    ya = D.y[a].astype(np.float64)
    Ka = D.KMAT[a][:, cols]
    Ea = np.zeros(Ka.shape, np.float32)
    Eo = [np.zeros((len(o), len(cols)), np.float32) for o in others]
    inner_f = list(StratifiedKFold(inner, shuffle=True, random_state=seed).split(np.zeros(len(a)), ya))
    for jj, j in enumerate(cols):
        for i, o in inner_f:
            Ea[o, jj] = te_rate(Ka[i, jj], ya[i], D.NCAT[j], ya[i].mean(), smooth)[Ka[o, jj]]
        r = te_rate(Ka[:, jj], ya, D.NCAT[j], ya.mean(), smooth)
        for E, o in zip(Eo, others):
            E[:, jj] = r[D.KMAT[o, j]]
    return Ea, Eo


def gen_encode(D, i, o, m0=50.0, m1=2000.0, m2=200.0):
    yi = D.y[i].astype(np.float64)
    prior, cols, field0 = yi.mean(), [], []
    for g, C in enumerate(D.GROUPS):
        ncat = int(C.max()) + 1
        s = [np.bincount(C[i, j], weights=yi, minlength=ncat) for j in range(C.shape[1])]
        n = [np.bincount(C[i, j], minlength=ncat) for j in range(C.shape[1])]
        pool = (sum(s) + prior * m0) / (sum(n) + m0)
        for j in range(C.shape[1]):
            h = ((s[j] + m1 * pool) / (n[j] + m1))[C[o, j]]
            cols.append(h)
            if g == 0:
                field0.append(h)
    for j, M in enumerate(D.MARKOV):
        ncat = int(M.max()) + 1
        s, n = np.bincount(M[i], weights=yi, minlength=ncat), np.bincount(M[i], minlength=ncat)
        cols.append((s[M[o]] + m2 * field0[j]) / (n[M[o]] + m2))
    return np.column_stack(cols).astype(np.float32)


def gen_fold(D, a, others, inner=5, seed=0):
    Ga = None
    for i, o in StratifiedKFold(inner, shuffle=True, random_state=seed).split(np.zeros(len(a)), D.y[a]):
        E = gen_encode(D, a[i], a[o])
        Ga = np.zeros((len(a), E.shape[1]), np.float32) if Ga is None else Ga
        Ga[o] = E
    E = gen_encode(D, a, np.concatenate(others))
    out, s = [], 0
    for o in others:
        out.append(E[s:s + len(o)])
        s += len(o)
    return Ga, out


def glm_fit(Za, ya, Zo, C):
    """표준화한 설계 행렬로 수렴한 LR. 반환: (학습 행 logit, [others logit])."""
    sc = StandardScaler().fit(Za)
    m = LogisticRegression(C=C, max_iter=200, tol=1e-7, solver="newton-cholesky").fit(sc.transform(Za), ya)
    return m.decision_function(sc.transform(Za)), [m.decision_function(sc.transform(Z)) for Z in Zo]


def design(D, E, G, rows, with_cnt, logc):
    """GLM 설계 행렬: logit(TE)·logit(gen) + bool·원-핫 (+ 표준화하지 않은 log 빈도 — glm_fit이 함께 표준화한다)."""
    parts = [lgt(E), lgt(G), D.BASE[rows]]
    if with_cnt:
        parts.append(logc[rows])
    return np.hstack(parts)


def boost_view(D, view, rows, E, jcols):
    """부스팅 입력. joint: 원본 30열 + TE(그 fold가 쓰는 키 jcols) + 그 키들의 값 빈도. raw: 원본 30열 + 수치 값 빈도 + 키 빈도"""
    if view == "raw":
        return np.hstack([D.RAWV[rows], D.CNT[rows], D.KCNT[rows]])
    return np.hstack([D.RAWV[rows], E, D.KCNT[rows][:, jcols]])


def fit_booster(p, Xf, yf, zf, Xh, yh, zh, seed):
    import lightgbm as lgb

    rec = {}  # 곡선은 holdout만 남긴다(학습 행 전체의 반복별 AUC는 학습 시간을 두 배로 늘린다)
    m = lgb.LGBMClassifier(**p["lgbm"], random_state=seed)
    m.fit(Xf, yf, init_score=zf, eval_set=[(Xh, yh)], eval_init_score=[zh],
          eval_metric=["binary_logloss", "auc"], categorical_feature=p["cat_idx"],
          callbacks=[lgb.early_stopping(p.get("early_stopping_rounds", 300), first_metric_only=True, verbose=False),
                     lgb.record_evaluation(rec)])
    return m, m.best_iteration_, rec


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir = config_path.parent
    members = cfg["members"]
    smooth, C, hold = float(cfg.get("smooth", 20.0)), float(cfg.get("C", 0.3)), float(cfg["es_holdout"])
    t0 = time.time()
    D = Data()
    y, fold, ntr, nte = D.y, D.fold, D.ntr, D.nte
    K = int(fold.max()) + 1
    nb = len(D.base_names)
    logc = np.log1p(D.KCNT)
    print(f"[{time.time() - t0:5.0f}s] 키 {nb}개 + 조합 후보 {len(D.joint_names)}개, 원본 보기 {len(D.raw_cols)}열", flush=True)
    test = np.arange(ntr, ntr + nte)
    lp = dict(cfg.get("lgbm", {}))
    lgbm = dict(n_estimators=20000, learning_rate=0.02, num_leaves=4, min_child_samples=100, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255, verbose=-1,
                n_jobs=int(cfg.get("n_jobs", 12)))
    lgbm.update(lp)
    bp = dict(lgbm=lgbm, cat_idx=D.cat_idx, early_stopping_rounds=int(cfg.get("early_stopping_rounds", 300)))
    S = len(cfg.get("seeds", [42]))  # seed i: 안쪽 TE 분할 seed i, holdout 분할·LightGBM 난수도 i마다 다르다. 확률을 평균한다
    oof = {m: np.zeros(ntr) for m in members}  # seed 평균 확률
    oof_seed = {m: np.zeros((S, ntr)) for m in members}
    pred = {m: np.zeros(nte) for m in members}
    info = {m: {"fold_auc": [], "iters": [], "glm_start_auc": []} for m in members}
    fold_curves = {m: [] for m in members if m.startswith("boost")}
    joint_log = []
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    boosters = [m for m in members if m.startswith("boost")]
    starts = {m: cfg.get("start", {}).get(m, "glm_cnt" if m in ("boost_c", "boost_raw") else "glm") for m in boosters}
    for k in range(K):
        a, b = np.where(fold != k)[0], np.where(fold == k)[0]
        keep, stats = D.joint_keep(a)
        jcols = list(range(nb)) + [nb + D.joint_names.index(n) for n in keep]
        joint_log.append({"fold": k, "kept": keep, "G_df": stats})
        for si in range(S):
            Ea, (Eb, Et) = te_fold(D, a, [b, test], jcols, smooth, seed=si)
            Ga, (Gb, Gt) = gen_fold(D, a, [b, test], seed=si)
            for gname, with_cnt in (("glm", False), ("glm_cnt", True)):
                if gname not in members:
                    continue
                Xa = design(D, Ea, Ga, a, with_cnt, logc)
                _, (zb, zt) = glm_fit(Xa, y[a], [design(D, Eb, Gb, b, with_cnt, logc), design(D, Et, Gt, test, with_cnt, logc)], C)
                del Xa
                oof_seed[gname][si, b] = sig(zb)
                pred[gname] += sig(zt) / (K * S)
                print(f"[{time.time() - t0:5.0f}s] fold {k} seed {si} {gname}: AUC {competition_metric(y[b], zb):.5f} "
                      f"(조합 키 {len(keep)}개: {keep})", flush=True)
            if boosters:
                # nested 멈춤: 학습 행에서 사기 비율을 맞춰 hold만큼 떼고, 시작점 GLM도 나머지(fit) 행으로만 다시 맞춘다
                pos_f, pos_h = next(StratifiedKFold(int(round(1 / hold)), shuffle=True, random_state=100 + k + 1000 * si)
                                    .split(np.zeros(len(a)), y[a]))
                fz = {}
                for gname, with_cnt in (("glm", False), ("glm_cnt", True)):
                    if gname not in starts.values():
                        continue
                    Xa = design(D, Ea, Ga, a, with_cnt, logc)
                    zf, (zh, zb, zt) = glm_fit(Xa[pos_f], y[a][pos_f], [Xa[pos_h], design(D, Eb, Gb, b, with_cnt, logc),
                                                                           design(D, Et, Gt, test, with_cnt, logc)], C)
                    fz[gname] = (zf, zh, zb, zt)
                    del Xa
                for m in boosters:
                    gname = starts[m]
                    view = "raw" if m == "boost_raw" else "joint"
                    zf, zh, zb, zt = fz[gname]
                    Xa = boost_view(D, view, a, Ea, jcols)
                    model, it, rec = fit_booster(bp, Xa[pos_f], y[a][pos_f], zf, Xa[pos_h], y[a][pos_h], zh, seed=42 + k + 1000 * si)
                    del Xa
                    ob = zb + model.predict(boost_view(D, view, b, Eb, jcols), raw_score=True)
                    ot = zt + model.predict(boost_view(D, view, test, Et, jcols), raw_score=True)
                    oof_seed[m][si, b] = sig(ob)
                    pred[m] += sig(ot) / (K * S)
                    info[m]["iters"].append(int(it))
                    if si == 0:
                        info[m]["glm_start_auc"].append(round(competition_metric(y[b], zb), 5))
                        v = rec["valid_0"]
                        fold_curves[m].append({"valid_logloss": curves_mod._xy(v["binary_logloss"]),
                                               "valid_auc": curves_mod._xy(v["auc"])})
                    print(f"[{time.time() - t0:5.0f}s] fold {k} seed {si} {m} (시작 {gname}, {view}): GLM "
                          f"{competition_metric(y[b], zb):.5f} → {competition_metric(y[b], ob):.5f} ({it} trees)", flush=True)
            del Ea, Eb, Et, Ga, Gb, Gt
        for m in members:
            oof[m][b] = oof_seed[m][:, b].mean(0)
            info[m]["fold_auc"].append(round(competition_metric(y[b], oof[m][b]), 5))
    summary = {}
    for m in members:
        d = exp_dir / m
        d.mkdir(exist_ok=True)
        p_oof = oof[m].astype(np.float32)
        np.save(d / "oof.npy", p_oof)
        np.save(d / "pred.npy", pred[m].astype(np.float32))
        auc = competition_metric(y, oof[m])
        fa = info[m]["fold_auc"]
        met = {"exp_id": f"{cfg['exp_id']}/{m}", "oof_auc": round(auc, 5), "fold_auc": fa,
               "fold_std": round(float(np.std(fa)), 5), "oof_logloss": round(logloss(y, p_oof), 6),
               "minutes": round((time.time() - t0) / 60, 1),
               "seeds": [{"seed": si, "oof_auc": round(competition_metric(y, oof_seed[m][si]), 5)} for si in range(S)]}
        if m.startswith("boost"):
            met.update(iters=info[m]["iters"], glm_start_auc=info[m]["glm_start_auc"],
                       es_holdout={"frac": hold, "metric": "logloss"})
            curves_mod.save(fold_curves[m], d / "curves.npz")
            curves_mod.plot(fold_curves[m], info[m]["iters"][::S], f"{cfg['exp_id']}/{m} · seed 0 · stop on inner holdout logloss · "
                            f"OOF AUC {auc:.5f}", d / "curves.png")
        (d / "metrics.json").write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[m] = {k_: met[k_] for k_ in ("oof_auc", "fold_auc", "oof_logloss", "seeds")}
        print(f"{m}: OOF AUC {auc:.5f} · fold {fa} · seed별 {[x['oof_auc'] for x in met['seeds']]}", flush=True)
    (exp_dir / "metrics.json").write_text(json.dumps({"exp_id": cfg["exp_id"], "members": summary, "joint_keys": joint_log,
                                                      "keys": D.base_names, "minutes": round((time.time() - t0) / 60, 1)},
                                                     ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
