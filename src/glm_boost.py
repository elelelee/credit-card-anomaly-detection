"""값·자릿수·GPT-2 토큰 키 GLM과 그 GLM에서 시작하는 얕은 LightGBM 멤버 (01-gbdt, CPU).

실행: python src/glm_boost.py exp/<exp_id>/config.yaml
방법은 megayak의 공개 노트북 "S6E11 | Fast Per-Value + Digit Encodings | Shallow-Tree Stack"(Apache 2.0, v17,
data/raw/public/kernel__megayak__s6e11-per-value-digit-te-shallow-tree-stack/source)을 우리 규칙으로 옮긴 것이다.

키(각각 범주로 보고 fold 밖 사기율로 바꾼다, train+test로 코드를 정한다 — 라벨 미사용):
- v_<열>: 24개 열의 값 그대로 / FLOATS 6개의 cents(소수 두 자리)·int(정수부)·ten(정수부/10)·dec(소수 한 자리까지)·
  l1·l2(정수부 길이 + 앞 1·2자리) / GPT-2 토큰 키 t1·t2·tl·tn(CSV에 쓰인 문자열을 " " + 값으로 자른 첫·둘째·마지막 토큰과 개수)
- 비가산 조합 키(GLM·부스팅 전용): 공개 노트북이 열 쌍 276개에서 고른 후보 13개 중, 바깥 fold의 학습 행으로 잰 G 통계가
  1.2 × 자유도를 넘는 것만 쓴다(nested — 공개 쪽은 train 전체로 골랐다)
- config joint_scan: {top: K, ratio: r}면 원본 24열의 모든 쌍(위 13개와 겹치는 쌍 제외, 소수 열과 수준 64개 초과 열은 십분위)을
  후보로 더하고, 바깥 fold마다 학습 행에서 G > r × 자유도인 쌍을 z = (G − 자유도) / √(2 자유도) 순으로 K개까지 쓴다(nested)
- config extra_keys: [digits]면 연속형 6개의 자릿수 하나씩(일·십의 자리, 소수 첫째·둘째 자리) 24개 키를 더한다
- config te_keys: [] 또는 [numparts]면 예전 target encoding 멤버의 키(src/features.py te_keys — 범주 2·3중 조합, bool 패턴, 자릿수 조합,
  분위 구간 2차원 지도 등 기본 141개 + 그 묶음)를 o_<이름>으로 기본 키에 더한다. 위 키와 행을 똑같이 나누는 키는 뺀다
- config te_keys_select: {top: K, lam: λ}면 예전 키를 전부 쓰지 않고, 바깥 fold마다 학습 행 안에서 예전 키를 뺀 GLM의 잔차에
  대한 안쪽 5-fold 밖 logloss 감소(src/key_screen.py와 같은 2차 근사)가 0보다 큰 키를 K개까지 고른다(nested, select_old_keys).
  고른 키만 GLM 설계 행렬과 트리 입력에 들어간다. glm·boost·boost_xgb·boost_cat·mlp 멤버와만 쓴다
- config feature_groups: [ratio, freq, ...]면 src/features.py의 그 피처 그룹(라벨 미사용)을 트리 입력(joint·raw 보기)에 붙인다.
  config feature_into(기본 [tree]): [glm]이면 시작점 GLM의 설계 행렬에만, [tree, glm]이면 둘 다에 넣는다(GLM 쪽은 결측을
  열 중앙값으로 채우고 양 끝 0.1%를 자른다). base 보기·MLP 입력에는 넣지 않는다
- gen: 소수 토큰의 사기율을 같은 무리의 열끼리 공유한 값(필드 사기율을 그 공유 사기율 쪽으로 당긴다)과 (마지막 정수 토큰, 소수) 키
target encoding: m-추정(평활 smooth, 기본 20). 바깥 fold의 학습 행은 안쪽 5-fold로, 검증·test 행은 학습 행 전체로 계산한다.
  config smooth_tree를 주면 트리·MLP 입력의 TE만 그 평활로 다시 계산한다(같은 안쪽 분할). 시작점 GLM은 smooth 그대로다

멤버(config members):
- glm: [logit(TE) 표준화 (조합 키·gen 포함), bool 6, 범주 원-핫] → LR(C, newton-cholesky, 수렴). 학습 행 전체로 맞춘다
- glm_cnt: glm + 키마다 train+test 값 빈도의 log(표준화)
- glm_oh: glm_cnt의 설계 행렬 + 그 fold가 쓰는 모든 키의 수준별 원-핫(학습 행에 oh.min_count번 이상 나온 수준만). 수준 효과를 키마다 따로
  센 사기율(TE)로만 받지 않고 한 모형 안에서 함께 맞춘다(공개 쪽 joint GLM·glm-ohk의 방식). 원-핫 계수의 L2는 oh.C(기본 0.005),
  나머지 열은 C 그대로. 설계 행렬이 넓어(수준 수십만 개) sklearn 대신 torch L-BFGS(전체 배치)로 푼다(glm_oh_fit)
- boost_oh: glm_oh의 logit에서 시작하는 LightGBM(잎 4), 입력은 boost와 같다
- boost / boost_c: glm / glm_cnt의 logit을 init_score로 둔 LightGBM(잎 4). 입력은 원본 30열(범주 코드, cents 포함) + TE 전부 + 키 빈도.
  nested 멈춤: 학습 행의 es_holdout(기본 0.1)을 사기 비율을 맞춰 떼고, 시작점 GLM도 나머지 행으로만 맞춘 것을 쓴다.
  멈춤 기준은 holdout logloss. 점수를 매기는 fold는 예측에만 쓴다
- boost_raw: glm_cnt에서 시작, 입력은 원본 30열 + 원본 수치 13개의 값 빈도 + 키 빈도
- boost_xgb: glm에서 시작하는 깊이 2 XGBoost(CPU, base_margin), 입력은 boost와 같다
- lgb_te: 시작 없는 잎 4개 LightGBM(lr 0.03), 입력은 원본 30열 + 기본 키 84개의 TE와 값 빈도
- boost_cat: glm에서 시작하는 CatBoost(GPU, 깊이 4, lr 0.05, l2 3 — 227에서 가장 나은 설정, Pool baseline), 입력은 boost와 같다
- mlp / mlp_c: glm / glm_cnt의 logit에서 시작하는 MLP(GPU, 출력 = GLM logit + MLP(x), 마지막 층 0으로 시작). 입력은 logit(TE) +
  키 값 빈도 log + bool·범주 원-핫 + 원본 수치 13개, 학습 행으로 표준화. epoch는 holdout logloss로 고른다(config mlp: width·dropout·lr 등)
config refit: true면 트리 멤버를 holdout으로 정한 트리 수 ÷(1 − es_holdout)개로 학습 행 전체에 다시 학습하고(시작점 GLM도 학습 행
전체로), 검증·test 예측은 그 모델로 낸다(train.py의 refit과 같은 방식). test 예측은 fold 모델 5개의 평균이다(확률). config seeds(개수만 쓴다): seed i마다 안쪽 TE 분할·holdout 분할·LightGBM 난수를
바꿔 확률을 평균한다(OOF·test 모두). seed 0은 seeds를 주지 않았을 때와 같다. 산출물: exp/<exp_id>/<멤버>/{oof.npy, pred.npy, metrics.json}, 부스팅은 curves.npz·curves.png도,
exp/<exp_id>/metrics.json(멤버 요약·fold별 조합 키)
config full_fit: {ref: {멤버: <exp_id>/<멤버>}} — 전체 train refit (5-fold는 다시 돌리지 않는다). 참조 실험이 fold마다 학습 행 안
holdout으로 고른 트리 수의 seed별 중앙값을 train 전체 행 비율만큼 늘려(참조가 refit이면 ×K/(K−1), 아니면 ×K/(K−1)/(1−es_holdout))
train 전체로 한 번 학습하고 test만 예측한다. TE·gen은 train 전체(안쪽 5-fold cross-fit), 시작점 GLM도 train 전체로 맞춘다.
oof.npy는 참조 멤버의 것을 그대로 옮긴다(OOF는 fold 모델로만 낼 수 있다) — 스택이 같은 OOF로 가중치를 정하고 test만 바뀐다.
seeds는 참조와 같게 둔다(seed i의 트리 수는 참조 seed i의 fold 값 중앙값)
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

    def __init__(self, extra_keys=(), feature_groups=(), feature_into=("tree",), joint_scan=None, te_key_groups=None):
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
        if "digits" in extra_keys:  # 자릿수 하나씩(일·십의 자리, 소수 첫째·둘째 자리). 기존 키는 자릿수를 묶어서만 본다
            for c in FLOATS:
                x = full[c].values
                K[f"d1_{c}"] = (np.floor(x) % 10).astype(np.int64)
                K[f"d10_{c}"] = (np.floor(x / 10) % 10).astype(np.int64)
                K[f"dd1_{c}"] = (np.floor(x * 10 + 1e-6) % 10).astype(np.int64)
                K[f"dd2_{c}"] = (np.round(x * 100) % 10).astype(np.int64)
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
        # config te_keys: 예전 target encoding 멤버의 키(src/features.py te_keys — 기본 141개 + 묶음)를 기본 키로 더한다.
        # 행을 나누는 방식이 위 키와 같은 것(범주·정수 단독, 값 그대로, cents 등)은 뺀다: 같은 행 순서에서 factorize 코드가 같으면
        # 같은 분할이다. 행 순서는 load_features와 같다(folds.csv 순서 train, test id 순서)
        self.dup_te_keys = []
        if te_key_groups is not None:
            import hashlib

            from data import load_features
            from features import te_keys

            Xtr, _, _, Xte, _ = load_features("train")
            both = pd.concat([Xtr, Xte], ignore_index=True)
            del Xtr, Xte
            seen = {hashlib.sha1(c.tobytes()).digest() for c in codes}
            for name, code in te_keys(both, tuple(te_key_groups)):
                c = pd.factorize(code)[0].astype(np.int32)
                h = hashlib.sha1(c.tobytes()).digest()
                if h in seen:
                    self.dup_te_keys.append(name)
                    continue
                seen.add(h)
                codes.append(c)
                self.base_names.append(f"o_{name}")
            del both
        # 조합 키 후보 13개 (사용 여부는 fold마다 G 검정으로)
        self.joint_names = [n for n, _ in JOINT]
        self.joint_parts = {}
        # config joint_scan: 원본 24열의 모든 쌍(JOINT에 있는 쌍은 빼고)을 후보로 더한다. 소수 열과 수준이 64개를 넘는 열은
        # 십분위로, 나머지는 값 그대로 쪼갠다. 어느 쌍을 쓸지는 fold마다 학습 행의 G 검정으로 고른다(joint_keep, nested)
        self.scan_names = []
        cand = list(JOINT)
        if joint_scan:
            used = {frozenset(c.removeprefix("q:") for c in cols) for _, cols in JOINT}
            part = {c: (f"q:{c}" if c in FLOATS or full[c].nunique() > 64 else c) for c in FEATS}
            for i, c1 in enumerate(FEATS):
                for c2 in FEATS[i + 1:]:
                    if frozenset((c1, c2)) in used:
                        continue
                    name = f"s_{c1}__{c2}"
                    self.scan_names.append(name)
                    cand.append((name, (part[c1], part[c2])))
        for name, cols in cand:
            parts = [pd.factorize(pd.qcut(full[c[2:]], 10, labels=False, duplicates="drop") if c.startswith("q:")
                                  else full[c])[0] for c in cols]
            k = np.zeros(len(full), np.int64)
            for u in parts:
                k = k * (u.max() + 1) + u
            codes.append(pd.factorize(k)[0].astype(np.int32))
            self.joint_parts[name] = [u.astype(np.int32) for u in parts]
        self.names = self.base_names + self.joint_names + self.scan_names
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
        # config feature_groups: src/features.py의 피처 그룹(라벨을 보지 않는다)을 트리 입력(joint·raw 보기) 뒤에 붙인다.
        # 범주 열은 코드(수치)로 넣는다. 행 순서는 load_features와 같다(folds.csv 순서 train, test id 순서)
        self.FEAT, self.feat_cols = None, []
        if feature_groups:
            from data import load_features
            from features import add_features

            Xtr, _, _, Xte, cat_cols = load_features("train")
            raw_cols = set(Xtr.columns)
            Xtr, Xte, _ = add_features(Xtr, Xte, cat_cols, ["raw"] + list(feature_groups))
            self.feat_cols = [c for c in Xtr.columns if c not in raw_cols]
            F = pd.concat([Xtr[self.feat_cols], Xte[self.feat_cols]], ignore_index=True)
            del Xtr, Xte
            for c in F.columns:
                if not pd.api.types.is_numeric_dtype(F[c]):
                    F[c] = pd.factorize(F[c])[0]
            self.FEAT = F.to_numpy(np.float32)
            del F
        # feature_into에 glm이 있으면 같은 열을 GLM 설계 행렬에도 넣는다: 결측은 열 중앙값, 양 끝 0.1%는 잘라 LR 표준화가 극단값에
        # 끌리지 않게 한다(train+test 전체로 정한다 — 라벨 미사용). tree가 없으면 트리 입력에는 붙이지 않는다
        self.FEAT_GLM = None
        if self.FEAT is not None and "glm" in feature_into:
            G = self.FEAT.copy()
            med = np.nanmedian(G, axis=0)
            G = np.where(np.isnan(G), med, G)
            lo, hi = np.nanquantile(G, 0.001, axis=0), np.nanquantile(G, 0.999, axis=0)
            self.FEAT_GLM = np.nan_to_num(np.clip(G, lo, hi), nan=0.0).astype(np.float32)  # 전부 결측인 열은 0
            del G
        if self.FEAT is not None and "tree" not in feature_into:
            self.FEAT = None

    def _joint_g(self, name, rows, y, prior_l):
        """조합 키 하나의 G 통계(두 열의 가산 예측 대비)와 자유도. rows(학습 행)만 본다."""
        parts = self.joint_parts[name]
        k = self.KMAT[rows, self.names.index(name)]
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
        return 2 * float(np.nansum(g)), int((n > 0).sum() - 1 - dof)

    def joint_keep(self, rows, ratio=1.2, scan=None):
        """조합 키 후보 중 rows(학습 행)에서 가산 예측과 G 통계가 ratio × 자유도를 넘는 것 (in-sample, 학습 행만).
        scan({top, ratio}): 모든 쌍 후보(scan_names) 중 G > ratio × 자유도인 것을 z = (G − 자유도) / √(2 자유도) 순으로 top개까지 더한다"""
        y = self.y[rows].astype(np.float64)
        prior_l = lgt(np.array([y.mean()]))[0]
        keep, stats = [], {}
        for name in self.joint_names:
            G, df = self._joint_g(name, rows, y, prior_l)
            stats[name] = (round(G, 1), df)
            if G > ratio * df:
                keep.append(name)
        if scan and self.scan_names:
            z = {}
            for name in self.scan_names:
                G, df = self._joint_g(name, rows, y, prior_l)
                if df > 0 and G > float(scan.get("ratio", 1.5)) * df:
                    z[name] = ((G - df) / np.sqrt(2 * df), round(G, 1), df)
            top = sorted(z, key=lambda n: -z[n][0])[: int(scan.get("top", 20))]
            keep += top
            stats.update({n: (z[n][1], z[n][2], round(float(z[n][0]), 1)) for n in top})
            stats["_scan_passed"] = len(z)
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


def glm_oh_fit(D, jcols, rows_f, Xf, yf, others, C, oh):
    """glm_oh: 표준화한 설계 행렬 Xf(glm_cnt와 같다) + 키 수준 원-핫의 로지스틱 회귀. others: [(행 번호, 설계 행렬), ...].
    목적함수는 sklearn과 같은 꼴(½‖w‖²/C + Σ logloss)이고 원-핫 계수만 C 대신 oh.C를 쓴다. 절편은 규제하지 않는다.
    학습 행에 min_count번 미만 나온 수준은 계수 0(0번 칸)으로 묶는다. 반환: (학습 행 logit, [others logit])."""
    import torch

    C_oh, min_count = float(oh.get("C", 0.005)), int(oh.get("min_count", 5))
    dev = torch.device(oh.get("device", "cpu"))
    off = np.concatenate([[0], np.cumsum(D.NCAT[jcols])]).astype(np.int64)
    remap = np.zeros(off[-1] + 1, np.int32)  # 전역 수준 번호(+1) → 칸 번호. 0은 버리는 칸
    n_slot = 1
    for jj, j in enumerate(jcols):
        cnt = np.bincount(D.KMAT[rows_f, j], minlength=D.NCAT[j])
        ok = np.flatnonzero(cnt >= min_count)
        remap[1 + off[jj] + ok] = np.arange(n_slot, n_slot + len(ok))
        n_slot += len(ok)

    def index(rows):
        return torch.as_tensor(np.column_stack([remap[1 + off[jj] + D.KMAT[rows, j]] for jj, j in enumerate(jcols)]), device=dev)

    sc = StandardScaler().fit(Xf)
    dense = lambda X: torch.as_tensor(sc.transform(X).astype(np.float32), device=dev)  # noqa: E731
    Xd, I = dense(Xf), index(rows_f)
    y = torch.as_tensor(yf.astype(np.float32), device=dev)
    n = len(yf)
    wd = torch.zeros(Xd.shape[1], device=dev, requires_grad=True)
    wo = torch.zeros(n_slot, device=dev, requires_grad=True)
    b = torch.full((1,), float(np.log(yf.mean() / (1 - yf.mean()))), device=dev, requires_grad=True)
    live = torch.ones(n_slot, device=dev)
    live[0] = 0.0

    def margin(Xd_, I_):
        z = Xd_ @ wd + b
        w = wo * live
        for jj in range(I_.shape[1]):
            z = z + w[I_[:, jj].long()]
        return z

    opt = torch.optim.LBFGS([wd, wo, b], lr=1, max_iter=int(oh.get("max_iter", 300)), history_size=20,
                            tolerance_grad=1e-8, tolerance_change=1e-11, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(margin(Xd, I), y, reduction="sum")
                + 0.5 * (wd * wd).sum() / C + 0.5 * (wo * wo * live).sum() / C_oh) / n
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        zf = margin(Xd, I).cpu().numpy().astype(np.float64)
        zo = [margin(dense(X), index(r)).cpu().numpy().astype(np.float64) for r, X in others]
        nz = int((wo.abs() > 1e-4).sum())
    print(f"    glm_oh: 원-핫 칸 {n_slot - 1} (|계수| > 1e-4 {nz}) · L-BFGS {opt.state[opt._params[0]]['n_iter']}회", flush=True)
    return zf, zo


def design(D, E, G, rows, with_cnt, logc):
    """GLM 설계 행렬: logit(TE)·logit(gen) + bool·원-핫 (+ 표준화하지 않은 log 빈도 — glm_fit이 함께 표준화한다)."""
    parts = [lgt(E), lgt(G), D.BASE[rows]]
    if with_cnt:
        parts.append(logc[rows])
    if D.FEAT_GLM is not None:
        parts.append(D.FEAT_GLM[rows])
    return np.hstack(parts)


def select_old_keys(D, a, Ea, Ga, jcols, C, sel, seed, logc):
    """config te_keys_select: 예전 키(o_*)를 바깥 fold의 학습 행 a 안에서만 고른다 (nested).

    예전 키를 뺀 GLM을 a에 맞춰 행마다 잔차 g = y − p, 곡률 h = p(1 − p)를 구하고, 키마다 안쪽 5-fold(te_fold와 같은 분할)로
    '다른 안쪽 fold에서 구한 보정을 남은 fold에 적용했을 때 줄어드는 logloss의 2차 근사'를 잰다(src/key_screen.py _score, λ = lam).
    점수가 0보다 큰 키를 점수 순으로 top개까지 쓴다. 반환: (jcols 안에서 남길 위치, {고른 키: 점수}, 0을 넘은 키 수)
    """
    from key_screen import _score

    y = D.y[a]
    is_old = np.array([D.names[j].startswith("o_") for j in jcols])
    base = np.where(~is_old)[0]
    za, _ = glm_fit(design(D, Ea[:, base], Ga, a, False, logc), y, [], C)
    p = 1 / (1 + np.exp(-za))
    g, h = y - p, p * (1 - p)
    inner = np.zeros(len(a), np.int64)
    for i, (_, o) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(a)), y)):
        inner[o] = i
    scores = {c: _score(D.KMAT[a, jcols[c]].astype(np.int64), int(D.NCAT[jcols[c]]), g, h, inner, 5,
                        float(sel.get("lam", 1.0)))[0] for c in np.where(is_old)[0]}
    passed = [c for c in scores if scores[c] > 0]
    ranked = sorted(passed, key=lambda c: -scores[c])[:int(sel.get("top", 30))]
    return sorted(list(base) + ranked), {D.names[jcols[c]]: round(float(scores[c]), 2) for c in ranked}, len(passed)


def boost_view(D, view, rows, E, jcols):
    """트리 입력. joint: 원본 30열 + TE(그 fold가 쓰는 키 jcols) + 그 키들의 값 빈도. raw: 원본 30열 + 수치 값 빈도 + 키 빈도.
    base: 원본 30열 + 기본 키 84개의 TE와 값 빈도(조합 키 없음 — 공개 쪽 lgb_te20, 시작 없는 트리에는 조합 키가 손해였다)"""
    extra = [D.FEAT[rows]] if D.FEAT is not None and view in ("raw", "joint") else []
    if view == "raw":
        return np.hstack([D.RAWV[rows], D.CNT[rows], D.KCNT[rows]] + extra)
    if view == "base":
        nb = len(D.base_names)
        return np.hstack([D.RAWV[rows], E[:, :nb], D.KCNT[rows][:, :nb]])
    return np.hstack([D.RAWV[rows], E, D.KCNT[rows][:, jcols]] + extra)


def raw_margin(model, X, it):
    """트리 몫의 logit(시작점 제외). LightGBM은 멈춘 best iteration, XGBoost는 0..it 범위, CatBoost는 best model로 예측한다."""
    if hasattr(model, "booster_"):  # LightGBM
        return model.predict(X, raw_score=True)
    if type(model).__name__ == "CatBoostClassifier":  # baseline 없는 Pool이라 트리 몫만 (boost_from_average 끔)
        from catboost import Pool

        return model.predict(Pool(X), prediction_type="RawFormulaVal")
    import xgboost as xgb

    # base_margin 0을 줘야 base_score가 더해지지 않는다(학습 때 base_margin을 줬으므로 base_score는 쓰이지 않았다).
    # 2026-11-22 첫 257 실행은 이것 없이 예측해 모든 행에 base_score(약 −4.07)가 한 번 더 더해졌다(AUC 같음, logloss 0.087)
    return model.get_booster().predict(xgb.DMatrix(X, base_margin=np.zeros(len(X))), output_margin=True, iteration_range=(0, it))


GLMS = {"glm": False, "glm_cnt": True, "glm_oh": True}  # GLM 멤버 → 설계 행렬에 키 빈도 log를 넣는지


CAT = dict(learning_rate=0.05, depth=4, l2_leaf_reg=3.0, boost_from_average=False, task_type="GPU")  # 227에서 가장 나은 설정


def fit_booster_cat(p, Xf, yf, zf, Xh, yh, zh, seed):
    """GLM 시작 CatBoost(GPU, Pool baseline = 시작점 logit). 멈춤은 holdout Logloss(매 iteration)."""
    from catboost import CatBoostClassifier, Pool

    m = CatBoostClassifier(iterations=20000, **CAT, random_seed=seed, eval_metric="Logloss", custom_metric=["AUC"],
                           metric_period=1, od_type="Iter", od_wait=p.get("early_stopping_rounds", 300),
                           use_best_model=True, verbose=0)
    m.fit(Pool(Xf, yf, baseline=zf), eval_set=Pool(Xh, yh, baseline=zh))
    ev = m.get_evals_result()["validation"]
    return m, int(m.best_iteration_) + 1, {"valid_0": {"binary_logloss": ev["Logloss"], "auc": ev.get("AUC", ev["Logloss"])}}


def refit_booster(p, lib, X, y, z, n_trees, seed):
    """멈춤 없이 n_trees개로 학습 (refit). 설정은 fit_booster(_xgb·_cat)와 같다."""
    if lib == "cat":
        from catboost import CatBoostClassifier, Pool

        m = CatBoostClassifier(iterations=n_trees, **CAT, random_seed=seed, verbose=0)
        return m.fit(Pool(X, y, baseline=z))
    if lib == "lgb":
        import lightgbm as lgb

        m = lgb.LGBMClassifier(**dict(p["lgbm"], n_estimators=n_trees), random_state=seed)
        return m.fit(X, y, init_score=z, categorical_feature=p["cat_idx"])
    import xgboost as xgb

    m = xgb.XGBClassifier(n_estimators=n_trees, learning_rate=0.02, max_depth=2, subsample=0.8, colsample_bytree=0.5,
                          min_child_weight=5, reg_lambda=1.0, max_bin=256, tree_method="hist", n_jobs=p["lgbm"]["n_jobs"],
                          random_state=seed)
    return m.fit(X, y, base_margin=z, verbose=False)


def fit_booster_xgb(p, Xf, yf, zf, Xh, yh, zh, seed):
    """깊이 2 XGBoost(CPU hist), base_margin = 시작점 logit. 멈춤은 holdout logloss(eval_metric 마지막 항목)."""
    import xgboost as xgb

    m = xgb.XGBClassifier(n_estimators=20000, learning_rate=0.02, max_depth=2, subsample=0.8, colsample_bytree=0.5,
                          min_child_weight=5, reg_lambda=1.0, max_bin=256, tree_method="hist", eval_metric=["auc", "logloss"],
                          early_stopping_rounds=p.get("early_stopping_rounds", 300), n_jobs=p["lgbm"]["n_jobs"], random_state=seed)
    m.fit(Xf, yf, base_margin=zf, eval_set=[(Xh, yh)], base_margin_eval_set=[zh], verbose=False)
    ev = m.evals_result()["validation_0"]
    return m, int(m.best_iteration) + 1, {"valid_0": {"binary_logloss": ev["logloss"], "auc": ev["auc"]}}


def nn_view(D, rows, E, jcols, logc):
    """MLP 입력(표준화 전): logit(TE) + 키 값 빈도 log + bool·범주 원-핫 + 원본 수치 13개."""
    return np.hstack([lgt(E), logc[rows][:, jcols], D.BASE[rows], D.RAWV[rows][:, :len(NUMS)]]).astype(np.float32)


class GlmMLP:
    """출력 = 시작점 logit + MLP(x). 마지막 층을 0으로 시작해 첫 예측이 시작점과 같다 (공개 gpjbank gbn의 방식)."""

    def __init__(self, d, width, dropout, seed):
        import torch

        torch.manual_seed(seed)
        w2 = max(16, width // 2)
        self.net = torch.nn.Sequential(torch.nn.Linear(d, width), torch.nn.SiLU(), torch.nn.Dropout(dropout),
                                       torch.nn.Linear(width, w2), torch.nn.SiLU(), torch.nn.Dropout(dropout),
                                       torch.nn.Linear(w2, 1))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.dev)

    def margin(self, X, bs=65536):
        import torch

        self.net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                out.append(self.net(torch.as_tensor(X[s:s + bs], device=self.dev)).float().cpu().numpy()[:, 0])
        return np.concatenate(out)


def train_mlp(p, Xf, yf, zf, epochs, seed, Xh=None, yh=None, zh=None):
    """시작점 logit(zf) 위에 MLP를 BCE로 학습한다. Xh가 있으면 epoch마다 holdout logloss를 재고 가장 낮은 epoch의
    가중치를 남긴다(patience). 반환 (모델, best epoch, 기록)."""
    import copy

    import torch

    q = p["mlp"]
    m = GlmMLP(Xf.shape[1], q.get("width", 512), q.get("dropout", 0.1), seed)
    opt = torch.optim.AdamW(m.net.parameters(), lr=q.get("lr", 1e-3), weight_decay=q.get("weight_decay", 1e-4))
    X_t = torch.as_tensor(Xf, device=m.dev)
    y_t = torch.as_tensor(yf.astype(np.float32), device=m.dev)
    z_t = torch.as_tensor(zf.astype(np.float32), device=m.dev)
    g = torch.Generator(device=m.dev).manual_seed(seed)
    bs = q.get("batch_size", 4096)
    best, best_ep, best_state, bad, rec = np.inf, 0, None, 0, {"valid_logloss": [], "valid_auc": []}
    for ep in range(1, epochs + 1):
        m.net.train()
        perm = torch.randperm(len(Xf), device=m.dev, generator=g)
        for s in range(0, len(Xf), bs):
            i = perm[s:s + bs]
            out = z_t[i] + m.net(X_t[i])[:, 0]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y_t[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if Xh is None:
            continue
        zz = zh + m.margin(Xh)
        ll = logloss(yh, 1 / (1 + np.exp(-zz)))
        rec["valid_logloss"].append(ll)
        rec["valid_auc"].append(competition_metric(yh, zz))
        if ll < best - 1e-7:
            best, best_ep, best_state, bad = ll, ep, copy.deepcopy(m.net.state_dict()), 0
        else:
            bad += 1
            if bad >= q.get("patience", 3):
                break
    if best_state is not None:
        m.net.load_state_dict(best_state)
    return m, (best_ep if Xh is not None else epochs), rec


def fit_booster(p, Xf, yf, zf, Xh, yh, zh, seed):
    import lightgbm as lgb

    rec = {}  # 곡선은 holdout만 남긴다(학습 행 전체의 반복별 AUC는 학습 시간을 두 배로 늘린다)
    m = lgb.LGBMClassifier(**p["lgbm"], random_state=seed)
    m.fit(Xf, yf, init_score=zf, eval_set=[(Xh, yh)], eval_init_score=[zh],
          eval_metric=["binary_logloss", "auc"], categorical_feature=p["cat_idx"],
          callbacks=[lgb.early_stopping(p.get("early_stopping_rounds", 300), first_metric_only=True, verbose=False),
                     lgb.record_evaluation(rec)])
    return m, m.best_iteration_, rec


def run_full_fit(cfg, exp_dir, D, members, smooth, smooth_tree, C, hold, bp, SPEC, starts, logc, logc_glm, t0,
                 out_name="metrics.json"):
    """config full_fit: 참조 실험의 fold별 트리 수로 train 전체 refit. test 예측만 새로 내고 OOF는 참조 것을 옮긴다."""
    from scipy.stats import spearmanr

    ref = cfg["full_fit"]["ref"]
    missing = set(members) - set(ref)
    if missing:
        raise ValueError(f"full_fit.ref에 참조가 없는 멤버: {sorted(missing)}")
    y, ntr, nte = D.y, D.ntr, D.nte
    K = int(D.fold.max()) + 1
    S = len(cfg.get("seeds", [42]))
    a, test = np.arange(ntr), np.arange(ntr, ntr + nte)
    keep, stats = D.joint_keep(a, scan=cfg.get("joint_scan"))
    jcols = list(range(len(D.base_names))) + [D.names.index(n) for n in keep]
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    plan = {}  # 부스팅 멤버 → seed별 트리 수
    for m in members:
        if m not in SPEC:
            continue
        if SPEC[m][2] == "mlp":
            raise ValueError("full_fit은 트리 멤버와 GLM만 지원한다 (mlp는 epoch 수 규칙을 따로 정해야 한다)")
        rexp, rmem = ref[m].split("/", 1)
        rcfg = yaml.safe_load((ROOT / "exp" / rexp / "config.yaml").read_text(encoding="utf-8"))
        rmet = json.loads((ROOT / "exp" / rexp / rmem / "metrics.json").read_text(encoding="utf-8"))
        s_ref = len(rcfg.get("seeds", [42]))
        if s_ref != S:
            raise ValueError(f"{m}: seeds 수가 참조({s_ref})와 다르다({S})")
        its = np.array(rmet["iters"])  # fold k, seed i 순서(k*S + i)
        scale = K / (K - 1) if rcfg.get("refit") else K / (K - 1) / (1 - float(rcfg["es_holdout"]))
        plan[m] = [int(round(float(np.median(its[si::S])) * scale)) for si in range(S)]
        print(f"[{time.time() - t0:5.0f}s] {m}: 참조 {ref[m]} 트리 수 seed별 중앙값 × {scale:.3f} → {plan[m]}", flush=True)
    pred = {m: np.zeros(nte) for m in members}
    for si in range(S):
        Ea, (Et,) = te_fold(D, a, [test], jcols, smooth, seed=si)
        Ga, (Gt,) = gen_fold(D, a, [test], seed=si)
        z = {}
        for gname, with_cnt in GLMS.items():
            if gname not in members and gname not in starts.values():
                continue
            Xa = design(D, Ea, Ga, a, with_cnt, logc_glm)
            if gname == "glm_oh":
                za, (zt,) = glm_oh_fit(D, jcols, a, Xa, y, [(test, design(D, Et, Gt, test, True, logc_glm))], C, dict(cfg.get("oh") or {}))
            else:
                za, (zt,) = glm_fit(Xa, y, [design(D, Et, Gt, test, with_cnt, logc_glm)], C)
            del Xa
            z[gname] = (za, zt)
            if gname in members:
                pred[gname] += sig(zt) / S
        if smooth_tree != smooth:
            del Ea, Et
            Ea, (Et,) = te_fold(D, a, [test], jcols, smooth_tree, seed=si)
        bag = int(cfg["full_fit"].get("bag", 1))  # TE 분할 seed마다 트리 난수 seed bag개 (모델 하나는 fold 평균보다 나쁠 수 있다 — 319)
        for m in plan:
            gname, view, lib = SPEC[m]
            za, zt = z[gname] if gname else (np.zeros(ntr), np.zeros(nte))
            pm = dict(bp, lgbm=dict(bp["lgbm"], learning_rate=0.03)) if gname is None else bp
            Xa = boost_view(D, view, a, Ea, jcols)
            Xt = boost_view(D, view, test, Et, jcols)
            for bi in range(bag):
                model = refit_booster(pm, lib, Xa, y, za, plan[m][si], seed=42 + K + 1000 * si + 100 * bi)
                pred[m] += sig(zt + raw_margin(model, Xt, plan[m][si])) / (S * bag)
                print(f"[{time.time() - t0:5.0f}s] seed {si} bag {bi} {m}: train 전체 {plan[m][si]} trees", flush=True)
            del Xa, Xt
        del Ea, Et, Ga, Gt
    summary = {}
    for m in members:
        rexp, rmem = ref[m].split("/", 1)
        src = ROOT / "exp" / rexp / rmem
        d = exp_dir / m
        d.mkdir(exist_ok=True)
        oof = np.load(src / "oof.npy")
        old = np.load(src / "pred.npy").astype(np.float64)  # 참조의 fold 평균 test (test_refit이면 자기 자신이라 덮어쓰기 전에 읽는다)
        np.save(d / "oof.npy", oof)
        np.save(d / "pred.npy", pred[m].astype(np.float32))
        q = [0.01, 0.1, 0.5, 0.9, 0.99, 0.999]
        met = {"exp_id": f"{cfg['exp_id']}/{m}", "full_fit_ref": ref[m], "oof_auc": round(competition_metric(y, oof), 5),
               "oof_copied_from": ref[m], "trees": plan.get(m),
               "test_spearman_vs_ref": round(float(spearmanr(pred[m], old).correlation), 5),
               "test_logit_quantiles": {"full": [round(float(v), 3) for v in np.quantile(lgt(pred[m]), q)],
                                        "ref_fold_avg": [round(float(v), 3) for v in np.quantile(lgt(old), q)],
                                        "oof": [round(float(v), 3) for v in np.quantile(lgt(oof.astype(np.float64)), q)], "q": q},
               "minutes": round((time.time() - t0) / 60, 1)}
        (d / out_name).write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[m] = {k_: met[k_] for k_ in ("oof_auc", "trees", "test_spearman_vs_ref")}
        print(f"{m}: test Spearman(참조 fold 평균) {met['test_spearman_vs_ref']} · logit 분위 full {met['test_logit_quantiles']['full']}"
              f" / 참조 {met['test_logit_quantiles']['ref_fold_avg']}", flush=True)
    (exp_dir / out_name).write_text(json.dumps({"exp_id": cfg["exp_id"], "full_fit": summary, "joint_keys_kept": keep,
                                                "minutes": round((time.time() - t0) / 60, 1)},
                                               ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir = config_path.parent
    members = cfg["members"]
    if not cfg.get("full_fit") and "test_refit" not in cfg:  # 2026-11-25 규칙 (src/train.py와 같다, 319)
        raise ValueError("config에 test_refit을 적어야 한다. 새 실험은 test_refit: true — fold 학습(OOF) 뒤 train 전체로 다시 학습해 "
                         "test를 낸다(TE 분할 seed마다 트리 seed K개 — 모델 수를 fold 평균에 맞춘다). 이전 실험 재현·mlp 멤버는 false")
    smooth, C, hold = float(cfg.get("smooth", 20.0)), float(cfg.get("C", 0.3)), float(cfg["es_holdout"])
    smooth_tree = float(cfg.get("smooth_tree", smooth))  # 트리·MLP 입력 TE의 평활. 없으면 GLM과 같다(308: 하나로 묶으면 둘이 엇갈린다)
    t0 = time.time()
    scan = cfg.get("joint_scan")
    D = Data(extra_keys=tuple(cfg.get("extra_keys", [])), feature_groups=tuple(cfg.get("feature_groups", [])),
             feature_into=tuple(cfg.get("feature_into", ["tree"])), joint_scan=scan, te_key_groups=cfg.get("te_keys"))
    y, fold, ntr, nte = D.y, D.fold, D.ntr, D.nte
    K = int(fold.max()) + 1
    nb = len(D.base_names)
    logc = np.log1p(D.KCNT)
    # glm_cnt의 빈도 열은 기본 키 + 조합 후보 13개만(쌍 탐색 후보는 넣지 않는다 — 쌍 탐색 전과 같은 설계 행렬). MLP는 jcols로 고른다
    logc_glm = logc[:, :nb + len(D.joint_names)]
    print(f"[{time.time() - t0:5.0f}s] 키 {nb}개 + 조합 후보 {len(D.joint_names)}개 + 쌍 탐색 후보 {len(D.scan_names)}개, "
          f"원본 보기 {len(D.raw_cols)}열, 붙인 피처 {len(D.feat_cols)}열", flush=True)
    if D.dup_te_keys:
        print(f"te_keys 중 기존 키와 같은 분할이라 뺀 것 {len(D.dup_te_keys)}개: {D.dup_te_keys}", flush=True)
    test = np.arange(ntr, ntr + nte)
    lp = dict(cfg.get("lgbm", {}))
    lgbm = dict(n_estimators=20000, learning_rate=0.02, num_leaves=4, min_child_samples=100, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255, verbose=-1,
                n_jobs=int(cfg.get("n_jobs", 12)))
    lgbm.update(lp)
    bp = dict(lgbm=lgbm, cat_idx=D.cat_idx, early_stopping_rounds=int(cfg.get("early_stopping_rounds", 300)),
              mlp=dict(cfg.get("mlp", {})))
    S = len(cfg.get("seeds", [42]))  # seed i: 안쪽 TE 분할 seed i, holdout 분할·LightGBM 난수도 i마다 다르다. 확률을 평균한다
    oof = {m: np.zeros(ntr) for m in members}  # seed 평균 확률
    oof_seed = {m: np.zeros((S, ntr)) for m in members}
    pred = {m: np.zeros(nte) for m in members}
    info = {m: {"fold_auc": [], "iters": [], "glm_start_auc": []} for m in members}
    fold_curves = {m: [] for m in members if m in ("boost", "boost_c", "boost_raw", "boost_xgb", "lgb_te", "mlp", "mlp_c", "boost_cat", "boost_oh")}
    joint_log = []
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    # 트리 멤버: 이름 → (시작점 GLM 또는 None, 입력 보기, 라이브러리)
    SPEC = {"boost": ("glm", "joint", "lgb"), "boost_c": ("glm_cnt", "joint", "lgb"), "boost_raw": ("glm_cnt", "raw", "lgb"),
            "boost_xgb": ("glm", "joint", "xgb"), "lgb_te": (None, "base", "lgb"),
            "mlp": ("glm", "nn", "mlp"), "mlp_c": ("glm_cnt", "nn", "mlp"), "boost_cat": ("glm", "joint", "cat"),
            "boost_oh": ("glm_oh", "joint", "lgb")}
    boosters = [m for m in members if m in SPEC]
    starts = {m: SPEC[m][0] for m in boosters}
    oh_cfg = dict(cfg.get("oh") or {})  # glm_oh: {C: 원-핫 계수의 L2, min_count: 수준을 남길 최소 학습 행 수, device: cpu|cuda}
    sel_cfg = cfg.get("te_keys_select")
    if sel_cfg:
        if not D.base_names or not any(n.startswith("o_") for n in D.base_names):
            raise ValueError("te_keys_select에는 te_keys가 필요하다")
        bad = set(members) & {"glm_cnt", "boost_c", "boost_raw", "lgb_te", "mlp_c"}
        if bad:  # 이 멤버들은 키 빈도 전부나 기본 키 위치(:nb)를 쓴다 — 고른 키와 어긋난다
            raise ValueError(f"te_keys_select와 함께 쓸 수 없는 멤버: {sorted(bad)}")
    if cfg.get("full_fit"):
        if sel_cfg:
            raise ValueError("full_fit은 te_keys_select를 아직 지원하지 않는다")
        return run_full_fit(cfg, exp_dir, D, members, smooth, smooth_tree, C, hold, bp, SPEC, starts, logc, logc_glm, t0)
    for k in range(K):
        a, b = np.where(fold != k)[0], np.where(fold == k)[0]
        keep, stats = D.joint_keep(a, scan=scan)
        jcols_all = list(range(nb)) + [D.names.index(n) for n in keep]
        joint_log.append({"fold": k, "kept": keep, "G_df": stats})
        for si in range(S):
            jcols = jcols_all
            Ea, (Eb, Et) = te_fold(D, a, [b, test], jcols, smooth, seed=si)
            Ga, (Gb, Gt) = gen_fold(D, a, [b, test], seed=si)
            if sel_cfg:  # 예전 키를 학습 행 안에서 골라 남긴다 (select_old_keys)
                pos, picked, n_pass = select_old_keys(D, a, Ea, Ga, jcols, C, sel_cfg, si, logc_glm)
                jcols = [jcols[c] for c in pos]
                Ea, Eb, Et = Ea[:, pos], Eb[:, pos], Et[:, pos]
                joint_log[-1].setdefault("old_keys", []).append({"seed": si, "passed": n_pass, "picked": picked})
                print(f"[{time.time() - t0:5.0f}s] fold {k} seed {si} 예전 키: 0 초과 {n_pass}개 중 {len(picked)}개 "
                      f"{list(picked)[:10]}", flush=True)
            refit = bool(cfg.get("refit", False))
            full_z = {}  # 학습 행 전체로 맞춘 GLM의 (학습 행, 검증, test) logit — GLM 멤버와 refit 부스팅의 시작점
            need_full = {g for g in GLMS if g in members or (refit and g in starts.values())}
            for gname, with_cnt in GLMS.items():
                if gname not in need_full:
                    continue
                Xa = design(D, Ea, Ga, a, with_cnt, logc_glm)
                if gname == "glm_oh":
                    za, (zb, zt) = glm_oh_fit(D, jcols, a, Xa, y[a], [(b, design(D, Eb, Gb, b, True, logc_glm)),
                                                                     (test, design(D, Et, Gt, test, True, logc_glm))], C, oh_cfg)
                else:
                    za, (zb, zt) = glm_fit(Xa, y[a], [design(D, Eb, Gb, b, with_cnt, logc_glm), design(D, Et, Gt, test, with_cnt, logc_glm)], C)
                del Xa
                full_z[gname] = (za, zb, zt)
                if gname not in members:
                    continue
                oof_seed[gname][si, b] = sig(zb)
                pred[gname] += sig(zt) / (K * S)
                print(f"[{time.time() - t0:5.0f}s] fold {k} seed {si} {gname}: AUC {competition_metric(y[b], zb):.5f} "
                      f"(조합 키 {len(keep)}개: {keep})", flush=True)
            if boosters:
                # nested 멈춤: 학습 행에서 사기 비율을 맞춰 hold만큼 떼고, 시작점 GLM도 나머지(fit) 행으로만 다시 맞춘다
                pos_f, pos_h = next(StratifiedKFold(int(round(1 / hold)), shuffle=True, random_state=100 + k + 1000 * si)
                                    .split(np.zeros(len(a)), y[a]))
                fz = {}
                for gname, with_cnt in GLMS.items():
                    if gname not in starts.values():
                        continue
                    Xa = design(D, Ea, Ga, a, with_cnt, logc_glm)
                    if gname == "glm_oh":
                        zf, (zh, zb, zt) = glm_oh_fit(D, jcols, a[pos_f], Xa[pos_f], y[a][pos_f],
                                                      [(a[pos_h], Xa[pos_h]), (b, design(D, Eb, Gb, b, True, logc_glm)),
                                                       (test, design(D, Et, Gt, test, True, logc_glm))], C, oh_cfg)
                    else:
                        zf, (zh, zb, zt) = glm_fit(Xa[pos_f], y[a][pos_f], [Xa[pos_h], design(D, Eb, Gb, b, with_cnt, logc_glm),
                                                                               design(D, Et, Gt, test, with_cnt, logc_glm)], C)
                    fz[gname] = (zf, zh, zb, zt)
                    del Xa
                if smooth_tree != smooth:  # 시작점 GLM은 smooth로 다 맞췄다. 트리·MLP 입력의 TE만 smooth_tree로 다시 (같은 안쪽 분할 seed)
                    del Ea, Eb, Et
                    Ea, (Eb, Et) = te_fold(D, a, [b, test], jcols, smooth_tree, seed=si)
                for m in boosters:
                    gname, view, lib = SPEC[m]
                    if gname is None:  # GLM 시작 없음: 0에서 시작
                        zf, zh, zb, zt = (np.zeros(len(pos_f)), np.zeros(len(pos_h)), np.zeros(len(b)), np.zeros(nte))
                    else:
                        zf, zh, zb, zt = fz[gname]
                    if lib == "mlp":  # GPU MLP: 학습 행(fit)으로 표준화, holdout logloss로 epoch를 고른다
                        from sklearn.preprocessing import StandardScaler as _SS

                        Xa = nn_view(D, a, Ea, jcols, logc)
                        sc = _SS().fit(Xa[pos_f])
                        Xa = sc.transform(Xa).astype(np.float32)
                        Xb = sc.transform(nn_view(D, b, Eb, jcols, logc)).astype(np.float32)
                        Xt = sc.transform(nn_view(D, test, Et, jcols, logc)).astype(np.float32)
                        model, it, rec = train_mlp(bp, Xa[pos_f], y[a][pos_f], zf, bp["mlp"].get("max_epochs", 30),
                                                   seed=42 + k + 1000 * si, Xh=Xa[pos_h], yh=y[a][pos_h], zh=zh)
                        if refit:  # 학습 행 전체로 같은 epoch 수만큼 처음부터 다시 (시작점은 학습 행 전체 GLM)
                            za_f, zb, zt = full_z[gname]
                            model, _, _ = train_mlp(bp, Xa, y[a], za_f, it, seed=42 + k + 1000 * si)
                        del Xa
                        ob, ot = zb + model.margin(Xb), zt + model.margin(Xt)
                        rec = {"valid_0": {"binary_logloss": rec["valid_logloss"], "auc": rec["valid_auc"]}}
                        oof_seed[m][si, b] = sig(ob)
                        pred[m] += sig(ot) / (K * S)
                        info[m]["iters"].append(int(it))
                        if si == 0:
                            info[m]["glm_start_auc"].append(round(competition_metric(y[b], zb), 5))
                            fold_curves[m].append({"valid_logloss": curves_mod._xy(rec["valid_0"]["binary_logloss"]),
                                                   "valid_auc": curves_mod._xy(rec["valid_0"]["auc"])})
                        print(f"[{time.time() - t0:5.0f}s] fold {k} seed {si} {m} (시작 {gname}, mlp): GLM "
                              f"{competition_metric(y[b], zb):.5f} → {competition_metric(y[b], ob):.5f} (epoch {it})", flush=True)
                        continue
                    Xa = boost_view(D, view, a, Ea, jcols)
                    fit = {"lgb": fit_booster, "xgb": fit_booster_xgb, "cat": fit_booster_cat}[lib]
                    pm = dict(bp, lgbm=dict(bp["lgbm"], learning_rate=0.03)) if gname is None else bp  # 공개 쪽: 시작 없는 트리는 lr 0.03
                    model, it, rec = fit(pm, Xa[pos_f], y[a][pos_f], zf, Xa[pos_h], y[a][pos_h], zh, seed=42 + k + 1000 * si)
                    del Xa
                    if refit:
                        # 학습 fold 전체 refit: holdout으로 정한 트리 수를 ÷(1 − hold)로 늘려 멈춤 없이 학습 행 전체로 다시 학습.
                        # 시작점도 학습 행 전체로 맞춘 GLM(full_z). 검증·test 예측은 refit 모델로만 낸다
                        n_re = int(round(it / (1 - hold)))
                        za_f, zb, zt = full_z[gname] if gname else (np.zeros(len(a)), np.zeros(len(b)), np.zeros(nte))
                        Xa = boost_view(D, view, a, Ea, jcols)
                        model = refit_booster(pm, lib, Xa, y[a], za_f, n_re, seed=42 + k + 1000 * si)
                        del Xa
                        it = n_re
                    ob = zb + raw_margin(model, boost_view(D, view, b, Eb, jcols), it)
                    ot = zt + raw_margin(model, boost_view(D, view, test, Et, jcols), it)
                    oof_seed[m][si, b] = sig(ob)
                    pred[m] += sig(ot) / (K * S)
                    info[m]["iters"].append(int(it))
                    if si == 0:
                        info[m]["glm_start_auc"].append(round(competition_metric(y[b], zb), 5) if gname else None)
                        v = rec["valid_0"]
                        fold_curves[m].append({"valid_logloss": curves_mod._xy(v["binary_logloss"]),
                                               "valid_auc": curves_mod._xy(v["auc"])})
                    g_auc = f"{competition_metric(y[b], zb):.5f}" if gname else "-"
                    print(f"[{time.time() - t0:5.0f}s] fold {k} seed {si} {m} (시작 {gname}, {view}, {lib}): GLM "
                          f"{g_auc} → {competition_metric(y[b], ob):.5f} ({it} trees)", flush=True)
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
        if m in SPEC:
            met.update(iters=info[m]["iters"], glm_start_auc=info[m]["glm_start_auc"],
                       es_holdout={"frac": hold, "metric": "logloss"})
            curves_mod.save(fold_curves[m], d / "curves.npz")
            curves_mod.plot(fold_curves[m], info[m]["iters"][::S], f"{cfg['exp_id']}/{m} · seed 0 · stop on inner holdout logloss · "
                            f"OOF AUC {auc:.5f}", d / "curves.png")
        (d / "metrics.json").write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[m] = {k_: met[k_] for k_ in ("oof_auc", "fold_auc", "oof_logloss", "seeds")}
        print(f"{m}: OOF AUC {auc:.5f} · fold {fa} · seed별 {[x['oof_auc'] for x in met['seeds']]}", flush=True)
    refit_summary = None
    if cfg.get("test_refit"):  # fold 평균 test는 <멤버>/pred_foldavg.npy로 남기고 pred.npy를 train 전체 refit 예측으로 바꾼다
        import shutil

        for m in members:
            shutil.copy(exp_dir / m / "pred.npy", exp_dir / m / "pred_foldavg.npy")
        rcfg = {**cfg, "full_fit": {"ref": {m: f"{cfg['exp_id']}/{m}" for m in members}, "bag": K}}
        (exp_dir / "metrics.json").write_text(json.dumps({"exp_id": cfg["exp_id"], "members": summary}, ensure_ascii=False),
                                              encoding="utf-8")  # run_full_fit이 참조 config·멤버 metrics를 디스크에서 읽는다
        refit_summary = run_full_fit(rcfg, exp_dir, D, members, smooth, smooth_tree, C, hold, bp, SPEC, starts, logc, logc_glm,
                                     time.time(), out_name="metrics_refit.json")
    (exp_dir / "metrics.json").write_text(json.dumps({"exp_id": cfg["exp_id"], "members": summary, "test_refit": refit_summary,
                                                      "joint_keys": joint_log,
                                                      "keys": D.base_names, "feature_cols": D.feat_cols, "dup_te_keys": D.dup_te_keys,
                                                      "minutes": round((time.time() - t0) / 60, 1)},
                                                     ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
