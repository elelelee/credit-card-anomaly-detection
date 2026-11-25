"""파생 피처 그룹. config.yaml의 `features` 목록으로 고른다 (예: [raw, ratio, freq]).

`raw`는 원본 24개 그대로이고 항상 포함된다. 나머지 그룹은 원본 위에 열을 덧붙인다.
이 파일의 그룹은 대회 타깃을 보지 않는다 (train+test 합집합의 값·빈도만 쓴다). `orig` 그룹만 원본 데이터셋의
타깃을 쓰는데, 대회 행의 타깃이 아니므로 fold 누출이 없다.
대회 타깃을 쓰는 target encoding은 fold마다 다시 계산해야 하므로 여기 두지 않고 `src/target_enc.py`에 둔다.
그쪽이 쓰는 그룹 키(범주·자릿수·구간 조합)는 이 파일의 `te_keys`가 만든다.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from data import ROOT, RAW

PROC = ROOT / "data" / "processed"

BOOL_COLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
             "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
FREQ_COLS = ["amount_usd", "account_balance_usd", "distance_from_home_km", "hours_since_last_txn",
             "velocity_score", "merchant_risk_score"]
# 소수 자릿수 (EDA.md `소수 자릿수`). 컬럼 → 자리 이름과 10의 지수(1: 소수 첫째 자리, -1: 십의 자리)
DIGIT_COLS = {"hours_since_last_txn": ("dec1", 1), "amount_usd": ("dec1", 1),
              "distance_from_home_km": ("dec1", 1), "account_balance_usd": ("tens", -1)}

CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
CENT2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]  # 소수 2자리
SCORE1 = ["velocity_score", "merchant_risk_score"]  # 소수 1자리
CONT = CENT2 + SCORE1
INT_COLS = ["txn_count_last_24h", "cvv_retry_count", "prior_disputes", "customer_age", "card_age_months",
            "time_of_day_hour", "day_of_week"]
RAW24 = CONT + INT_COLS + CATS + BOOL_COLS
S = {"amount_usd": "amt", "hours_since_last_txn": "hrs", "distance_from_home_km": "dist",
     "account_balance_usd": "bal", "velocity_score": "vel", "merchant_risk_score": "mrisk",
     "txn_count_last_24h": "txn", "cvv_retry_count": "cvv", "prior_disputes": "disp", "customer_age": "age",
     "card_age_months": "cardage", "time_of_day_hour": "hour", "day_of_week": "dow",
     "merchant_category": "mcat", "card_type": "card", "auth_method": "auth", "channel": "chan",
     "device_type": "dev"}
INV_S = {v: k for k, v in S.items()}
# 자릿수 위치: 값을 최소 단위 정수(센트, 0.1점, 1)로 바꾼 뒤의 자리 번호. 이름의 m2는 10^-2 자리, p1은 10^1 자리
DIGIT_POS = {"amount_usd": [0, 1, 2, 3, 4], "hours_since_last_txn": [0, 1, 2, 3],
             "distance_from_home_km": [0, 1, 2, 3], "account_balance_usd": [0, 1, 2, 3, 4, 5, 6],
             "velocity_score": [0, 1, 2], "merchant_risk_score": [0, 1, 2],
             "customer_age": [0, 1], "card_age_months": [0, 1]}
KEY4 = ["hrs_dg_m1", "amt_dg_m1", "dist_dg_m1", "bal_dg_p1"]  # `digit` 그룹의 4개와 같은 자리


# ---------------------------------------------------------------- 공용 부품

def _units(df, c):
    """값을 최소 단위 정수로. 소수 2자리는 센트, 소수 1자리 점수는 0.1점 단위. float32 오차는 반올림으로 사라진다."""
    x = df[c].to_numpy(np.float64)
    if c in CENT2:
        return np.round(x * 100).astype(np.int64)
    if c in SCORE1:
        return np.round(x * 10).astype(np.int64)
    return np.round(x).astype(np.int64)


def _digit_name(c, p):
    e = p - (2 if c in CENT2 else 1 if c in SCORE1 else 0)
    return f"{S[c]}_dg_{'m' if e < 0 else 'p'}{abs(e)}"


def _qbin(x, q):
    """train+test 분위수 q구간 번호. 같은 값이 몰린 경계는 합친다."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)[1:-1]))
    return np.searchsorted(edges, x, side="right").astype(np.int32)


class _Parts(dict):
    """조합 키를 만들 때 쓰는 정수 코드 부품. 이름으로 꺼낼 때 처음 한 번만 계산한다.

    mcat 등 범주 약칭 · txn 등 정수 약칭 · boolpat(bool 6개의 2진 패턴) · <약칭>_dg_<자리> ·
    <약칭>_frac2(소수 두 자리 00~99) · q<구간 수>_<약칭>(분위수 구간) · x_<약칭>(값 그대로)
    키 선별(src/key_screen.py)용: <약칭>_mod<k>(최소 단위 정수를 k로 나눈 나머지) · <약칭>_lead(맨 앞 숫자) ·
    <약칭>_ndig(자릿수 개수) · <약칭>_adj<p>(p번째 자리부터 두 자리) · dd_<자릿수>__<자릿수>(두 자릿수의 차를 10으로 나눈 나머지) ·
    bool 컬럼 이름 · id_mod<k> · prevsame_<약칭>, preveq_<자릿수>(id 순서로 바로 앞 행과 값이 같은가) · prevsame_cnt
    ids: train+test 행의 id. id_*와 prev* 부품에만 필요하다.
    """

    def __init__(self, df, ids=None):
        super().__init__()
        self.df = df
        self.ids = None if ids is None else np.asarray(ids, dtype=np.int64)

    def _prev_equal(self, a):
        order = np.argsort(self.ids)
        s = a[order]
        out = np.zeros(len(a), dtype=np.int32)
        out[order[1:]] = s[1:] == s[:-1]
        return out

    def __missing__(self, name):
        df = self.df
        if name == "boolpat":
            v = sum(df[b].to_numpy(np.int32) << i for i, b in enumerate(BOOL_COLS))
        elif name in BOOL_COLS:
            v = df[name].to_numpy()
        elif name.startswith("id_mod"):
            v = self.ids % int(name[6:])
        elif name == "prevsame_cnt":
            v = sum(self[f"prevsame_{S[c]}"] for c in CATS)
        elif name.startswith("prevsame_") or name.startswith("preveq_"):
            v = self._prev_equal(self[name.split("_", 1)[1]])
        elif name.startswith("dd_"):
            a, b = name[3:].split("__")
            v = (self[a] - self[b]) % 10
        elif "_mod" in name:
            s, k = name.split("_mod")
            v = _units(df, INV_S[s]) % int(k)
        elif name.endswith("_lead") or name.endswith("_ndig"):
            u = _units(df, INV_S[name[:-5]])
            nd = np.floor(np.log10(np.maximum(u, 1))).astype(np.int64)
            v = u // 10 ** nd if name.endswith("_lead") else nd + 1
        elif "_adj" in name:
            s, k = name.split("_adj")
            v = (_units(df, INV_S[s]) // 10 ** int(k)) % 100
        elif "_dg_" in name:
            s, place = name.split("_dg_")
            c = INV_S[s]
            e = int(place[1:]) * (-1 if place[0] == "m" else 1)
            p = e + (2 if c in CENT2 else 1 if c in SCORE1 else 0)
            v = (_units(df, c) // 10 ** p) % 10
        elif name.endswith("_frac2"):
            v = _units(df, INV_S[name[:-6]]) % 100
        elif name.endswith(("_int", "_tens", "_t1", "_lead2")):   # 수를 글로 썼을 때의 조각 (numparts 키)
            s, kind = name.rsplit("_", 1)
            c = INV_S[s]
            u = _units(df, c)
            ip = u // (100 if c in CENT2 else 10 if c in SCORE1 else 1)   # 정수부
            if kind == "int":
                v = ip
            elif kind == "tens":       # 정수부에서 일의 자리를 뗀 것
                v = ip // 10
            elif kind == "t1":         # 소수 첫째 자리까지의 값 (소수 2자리 컬럼용)
                v = u // 10
            else:                      # 최소 단위 정수의 앞 두 자리
                nd = np.floor(np.log10(np.maximum(u, 1))).astype(np.int64)
                v = u // 10 ** np.maximum(nd - 1, 0)
        elif name.startswith("x_"):
            v = np.unique(_units(df, INV_S[name[2:]]), return_inverse=True)[1]
        elif name[0] == "q" and name[1].isdigit():
            q, s = name[1:].split("_", 1)
            v = _qbin(df[INV_S[s]].to_numpy(np.float64), int(q))
        elif INV_S[name] in CATS:
            v = df[INV_S[name]].cat.codes.to_numpy()
        else:
            v = _units(df, INV_S[name])
        self[name] = v = np.asarray(v).astype(np.int32)
        return v

    def combo(self, names):
        """부품 여러 개를 하나의 정수 코드로 (혼합 기수)."""
        code = np.zeros(len(self.df), dtype=np.int64)
        for nm in names:
            a = self[nm]
            code = code * (int(a.max()) + 1) + a
        return code


def _frame(d, index):
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in d.items()}, index=index)


_cache_calls = []  # _cached를 부른 이름. feature_sources가 '저장된 값을 쓰는 그룹'을 가려내는 데 쓴다


def _cached(name, df, build):
    """느린 그룹(모델·군집 기반)은 data/processed/에 저장해 두고 다시 쓴다. 행 수가 다르면 따로 저장한다."""
    _cache_calls.append(name)
    path = PROC / f"fe_{name}_{len(df)}.npz"  # parquet은 Smart App Control이 pyarrow DLL을 막아 쓰지 못한다
    if path.exists():
        z = np.load(path)
        return pd.DataFrame(z["values"], columns=list(z["columns"]), index=df.index)
    f = build()
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez(path, values=f.to_numpy(np.float32), columns=np.array(f.columns, dtype=str))
    return f


# ---------------------------------------------------------------- 기존 그룹 (007~012, 039가 쓴다. 바꾸지 않는다)

def _ratio(df, cat_cols):
    """도메인 비율·곱. 트리가 여러 분할로 근사해야 하는 관계를 열 하나로 준다."""
    f = pd.DataFrame(index=df.index)
    f["amt_to_balance"] = df["amount_usd"] / df["account_balance_usd"]
    f["amt_per_txn"] = df["amount_usd"] / (df["txn_count_last_24h"] + 1)
    f["dist_per_hour"] = df["distance_from_home_km"] / (df["hours_since_last_txn"] + 0.01)
    f["txn_per_hour"] = df["txn_count_last_24h"] / (df["hours_since_last_txn"] + 0.01)
    f["card_age_to_customer_age"] = df["card_age_months"] / (df["customer_age"] * 12)
    f["velocity_x_merchant_risk"] = df["velocity_score"] * df["merchant_risk_score"]
    f["risk_flag_count"] = (df[BOOL_COLS].sum(axis=1) + (df["cvv_retry_count"] > 0)
                            + (df["prior_disputes"] > 0))
    return f.astype(np.float32), []


def _freq(df, cat_cols):
    """연속형 값의 등장 횟수 (train+test). 합성 데이터에서 드문 값에 사기가 몰리는지 본다."""
    f = pd.DataFrame(index=df.index)
    for c in FREQ_COLS:
        f[f"{c}_cnt"] = df[c].map(df[c].value_counts()).astype(np.float32)
    return f, []


def _catcombo(df, cat_cols):
    """문자열 범주 5개의 두 개씩 조합 10개를 새 범주로."""
    f = pd.DataFrame(index=df.index)
    new = []
    for a, b in combinations(cat_cols, 2):
        name = f"{a}__{b}"
        f[name] = (df[a].astype(str) + "|" + df[b].astype(str)).astype("category")
        new.append(name)
    return f, new


def _digit(df, cat_cols):
    """고정 위치 자릿수(0~9). 값 크기와 무관한 합성 흔적이라 트리가 원값 분할로는 잡기 어렵다.

    값은 소수 2자리라 센트 단위 정수로 바꾼 뒤 자리를 뽑는다. float32로 읽은 값도 반올림으로 복원된다
    (잔고 최대 약 10만에서 float32 오차 < 0.004 < 0.005).
    """
    f = pd.DataFrame(index=df.index)
    for c, (name, k) in DIGIT_COLS.items():
        cents = np.round(df[c].to_numpy(np.float64) * 100).astype(np.int64)
        f[f"{c}_{name}"] = ((cents // 10 ** (2 - k)) % 10).astype(np.float32)
    return f, []


# ---------------------------------------------------------------- 자릿수

def _digit_all(df, cat_cols):
    """`digit`의 4개를 뺀 나머지 모든 자리 숫자 26개 (센트 자리부터 만의 자리까지, 점수·나이·카드 나이 포함)."""
    p = _Parts(df)
    names = [_digit_name(c, k) for c, ks in DIGIT_POS.items() for k in ks]
    return _frame({n: p[n] for n in names if n not in KEY4}, df.index), []


def _digitx(df, cat_cols):
    """자릿수에서 파생한 값. 숫자를 고르는 기준에 타깃을 쓰지 않는다 (어느 숫자가 위험한지는 target encoding이 배운다)."""
    p = _Parts(df)
    f = {}
    for c in CENT2:
        s, u = S[c], _units(df, c)
        f[f"{s}_frac2"] = u % 100                                    # 소수 두 자리 00~99
        f[f"{s}_cents0"] = u % 10 == 0                               # 센트 자리 0
        f[f"{s}_whole"] = u % 100 == 0                               # 소수부 .00
        f[f"{s}_rep"] = u % 10 == (u // 10) % 10                     # 소수 두 자리가 같은 숫자
        f[f"{s}_dgsum"] = sum((u // 10 ** k) % 10 for k in range(8))  # 모든 자리 숫자의 합
        f[f"{s}_tz"] = sum(u % 10 ** k == 0 for k in range(1, 7))     # 끝에 붙은 0의 개수
    ub = _units(df, "account_balance_usd")
    f["bal_int2"] = (ub // 100) % 100    # 잔고 정수부 끝 두 자리
    f["bal_int3"] = (ub // 100) % 1000   # 잔고 정수부 끝 세 자리
    k4 = np.stack([p[n] for n in KEY4], axis=1)
    srt = np.sort(k4, axis=1)
    f["k4_sum"], f["k4_max"], f["k4_min"] = k4.sum(1), k4.max(1), k4.min(1)
    f["k4_nuniq"] = 1 + (np.diff(srt, axis=1) != 0).sum(1)
    f["k4_eqpairs"] = sum(k4[:, i] == k4[:, j] for i, j in combinations(range(4), 2))
    f["k4_even"] = (k4 % 2 == 0).sum(1)
    f["k4_ge5"] = (k4 >= 5).sum(1)
    cents = np.stack([p[_digit_name(c, 0)] for c in CENT2], axis=1)
    dec1 = np.stack([p[_digit_name(c, 1)] for c in CENT2], axis=1)
    f["cents_sum"] = cents.sum(1)
    f["frac_sum"] = cents.sum(1) + dec1.sum(1)
    f["cents0_cnt"] = (cents == 0).sum(1)
    f["whole_cnt"] = ((cents == 0) & (dec1 == 0)).sum(1)
    return _frame(f, df.index), []


# ---------------------------------------------------------------- 산술·순환·경계

def _arith(df, cat_cols):
    """수치 7개의 모든 쌍 곱·비율(`ratio`에 이미 있는 쌍 제외)과 횟수 변수와의 곱."""
    cols = ["amount_usd", "account_balance_usd", "distance_from_home_km", "hours_since_last_txn",
            "velocity_score", "merchant_risk_score", "txn_count_last_24h"]
    eps = {"hours_since_last_txn": 0.01, "distance_from_home_km": 0.01, "velocity_score": 0.1,
           "merchant_risk_score": 0.1, "txn_count_last_24h": 1.0, "account_balance_usd": 0.0}
    x = {c: df[c].to_numpy(np.float64) for c in cols + ["cvv_retry_count", "prior_disputes", "customer_age",
                                                        "card_age_months"]}
    in_ratio = {("amount_usd", "account_balance_usd"), ("distance_from_home_km", "hours_since_last_txn"),
                ("hours_since_last_txn", "txn_count_last_24h"), ("amount_usd", "txn_count_last_24h")}
    f = {}
    for a, b in combinations(cols, 2):
        if (a, b) != ("velocity_score", "merchant_risk_score"):
            f[f"{S[a]}_x_{S[b]}"] = x[a] * x[b]
        if (a, b) not in in_ratio:
            f[f"{S[a]}_div_{S[b]}"] = x[a] / (x[b] + eps[b])
    for k in ["cvv_retry_count", "prior_disputes"]:
        for c in ["amount_usd", "velocity_score", "merchant_risk_score", "distance_from_home_km",
                  "txn_count_last_24h"]:
            f[f"{S[k]}_x_{S[c]}"] = x[k] * x[c]
    f["bal_minus_amt"] = x["account_balance_usd"] - x["amount_usd"]
    f["amt_gt_bal"] = x["amount_usd"] > x["account_balance_usd"]
    f["cvv_plus_disp"] = x["cvv_retry_count"] + x["prior_disputes"]
    f["age_at_card_open"] = x["customer_age"] - x["card_age_months"] / 12
    return _frame(f, df.index), []


def _cyc(df, cat_cols):
    """시각·요일의 순환 표현과 주간 시각(0~167)."""
    h = df["time_of_day_hour"].to_numpy(np.float64)
    d = df["day_of_week"].to_numpy(np.float64)
    hw = d * 24 + h
    f = {"hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
         "dow_sin": np.sin(2 * np.pi * d / 7), "dow_cos": np.cos(2 * np.pi * d / 7),
         "hourweek": hw, "hourweek_sin": np.sin(2 * np.pi * hw / 168), "hourweek_cos": np.cos(2 * np.pi * hw / 168),
         "hour_block6": h // 6, "is_night": h < 6}
    return _frame(f, df.index), []


def _flag(df, cat_cols):
    """경계값 몰림(EDA.md `경계값 몰림`) 지시변수와 bool·횟수 조합 코드."""
    p = _Parts(df)
    f = {"vel_is0": df["velocity_score"] == 0, "mrisk_is0": df["merchant_risk_score"] == 0,
         "mrisk_is100": df["merchant_risk_score"] == 100,
         "hrs_is_min": _units(df, "hours_since_last_txn") == 1, "amt_is_min": _units(df, "amount_usd") == 100,
         "cvv_pos": df["cvv_retry_count"] > 0, "cvv_ge2": df["cvv_retry_count"] >= 2,
         "disp_pos": df["prior_disputes"] > 0, "txn_is0": df["txn_count_last_24h"] == 0,
         "boolpat": p["boolpat"], "cvv_disp": p.combo(["cvv", "disp"]),
         "cvv_boolpat": p.combo(["cvv", "boolpat"])}
    f["boundary_cnt"] = sum(np.asarray(f[k], dtype=np.int32) for k in
                            ["vel_is0", "mrisk_is0", "mrisk_is100", "hrs_is_min", "amt_is_min", "txn_is0"])
    return _frame(f, df.index), []


# ---------------------------------------------------------------- 조합 빈도

def _count_keys():
    keys = {}
    cats = [S[c] for c in CATS]
    cont = [S[c] for c in CONT]
    for r in (2, 3):
        for names in combinations(cats, r):
            keys["_".join(names)] = list(names)
    keys["cat5"] = cats
    keys["boolpat"] = ["boolpat"]
    keys["hour_dow"] = ["hour", "dow"]
    keys["k4"] = KEY4
    for c in CENT2:
        keys[f"{S[c]}_frac2"] = [f"{S[c]}_frac2"]
    keys["age_cardage"] = ["age", "cardage"]
    keys["cvv_disp_boolpat"] = ["cvv", "disp", "boolpat"]
    for a, b in combinations(cont, 2):           # 10×10 구간의 2차원 밀도
        keys[f"q10{a}_q10{b}"] = [f"q10_{a}", f"q10_{b}"]
    for a, b in [("hrs", "dist"), ("vel", "mrisk")]:   # 값 그대로의 쌍
        keys[f"x{a}_x{b}"] = [f"x_{a}", f"x_{b}"]
    keys["xvel_txn"] = ["x_vel", "txn"]
    keys["xmrisk_mcat"] = ["x_mrisk", "mcat"]
    keys["xamt_mcat"] = ["x_amt", "mcat"]
    for c in cats:
        keys[f"{c}_hour"] = [c, "hour"]
    return keys


def _count(df, cat_cols):
    """조합 키의 등장 횟수 (train+test). 범주 조합을 category 열 대신 숫자 하나로 준다 (`009`의 대안)."""
    p = _Parts(df)
    f = {}
    for name, parts in _count_keys().items():
        _, inv, cnt = np.unique(p.combo(parts), return_inverse=True, return_counts=True)
        f[f"cnt_{name}"] = cnt[inv]
    return _frame(f, df.index), []


# ---------------------------------------------------------------- 원본 데이터 참조

def _load_orig(df):
    og = pd.read_csv(RAW / "original" / "credit_card_fraud_2026.csv")
    y = og["is_fraud"].to_numpy(np.float64)
    o = pd.DataFrame(index=og.index)
    for c in RAW24:
        if c in CATS:
            o[c] = pd.Categorical(og[c], categories=df[c].cat.categories)
        elif c in BOOL_COLS:
            o[c] = og[c].astype(np.int8)
        else:
            o[c] = og[c].astype(np.float32)
    return o, y


def _orig(df, cat_cols):
    """원본 데이터셋(20,000행)을 기준표로 쓴다. 블로그의 'orig_price' 기법.

    값이 원본에 있는가 · 원본에서 그 값(수준)의 사기율 · 대회/원본 밀도 비 · 원본만으로 학습한 모델의 예측 ·
    원본 행처럼 보이는 정도(대회 대 원본 구분 모델의 fold 밖 확률).
    """
    import lightgbm as lgb

    def build():
        o, yo = _load_orig(df)
        prior = yo.mean()
        f = {}
        for c in CONT:                                   # 값 그대로를 키로
            s, u, uo = S[c], _units(df, c), _units(o, c)
            g = pd.DataFrame({"u": uo, "y": yo}).groupby("u")["y"].agg(["sum", "count"])
            n = pd.Series(u).map(g["count"]).to_numpy()
            sm = pd.Series(u).map(g["sum"]).to_numpy()
            f[f"orig_has_{s}"] = ~np.isnan(n)
            f[f"orig_cnt_{s}"] = np.nan_to_num(n)
            f[f"orig_te_x{s}"] = (sm + prior * 5) / (n + 5)   # 원본에 없는 값은 NaN으로 둔다
            edges = np.unique(np.quantile(df[c].to_numpy(np.float64), np.linspace(0, 1, 51)[1:-1]))
            b, bo = np.searchsorted(edges, df[c].to_numpy(np.float64), side="right"), \
                np.searchsorted(edges, o[c].to_numpy(np.float64), side="right")
            share = np.bincount(b, minlength=len(edges) + 1) / len(b)
            share_o = np.bincount(bo, minlength=len(edges) + 1) / len(bo)
            f[f"orig_dens_{s}"] = np.log((share + 1e-4) / (share_o + 1e-4))[b]

        def level_te(code, code_o, n_levels, m=20):
            ok = code_o >= 0
            sm = np.bincount(code_o[ok], weights=yo[ok], minlength=n_levels)
            n = np.bincount(code_o[ok], minlength=n_levels)
            return ((sm + prior * m) / (n + m))[code]

        def codes(frame, c):
            return frame[c].cat.codes.to_numpy(np.int64) if c in CATS else _units(frame, c)

        for c in CATS + INT_COLS + BOOL_COLS:            # 수준별 원본 사기율
            a, ao = codes(df, c), codes(o, c)
            f[f"orig_te_{S.get(c, c)}"] = level_te(a, ao, int(max(a.max(), ao.max())) + 1)
        for c1, c2 in combinations(CATS, 2):
            L = len(df[c2].cat.categories)
            a = codes(df, c1) * L + codes(df, c2)
            ao = np.where((codes(o, c1) >= 0) & (codes(o, c2) >= 0), codes(o, c1) * L + codes(o, c2), -1)
            f[f"orig_te_{S[c1]}_{S[c2]}"] = level_te(a, ao, len(df[c1].cat.categories) * L)

        params = dict(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=50, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.7, n_jobs=8, verbose=-1, random_state=0)
        m = lgb.LGBMClassifier(**params).fit(o[RAW24], yo)
        f["orig_model_pred"] = m.predict_proba(df[RAW24])[:, 1]
        # 대회 행 대 원본 행 구분. 대회 행은 5개 묶음으로 나눠 자기 묶음을 빼고 학습한 모델로 예측한다
        rng = np.random.default_rng(0)
        part = rng.integers(0, 5, len(df))
        like = np.zeros(len(df))
        for j in range(5):
            tr = np.where(part != j)[0]
            tr = rng.choice(tr, 100_000, replace=False)
            Xa = pd.concat([df[RAW24].iloc[tr], o[RAW24]], ignore_index=True)
            ya = np.r_[np.zeros(len(tr)), np.ones(len(o))]
            like[part == j] = lgb.LGBMClassifier(**params).fit(Xa, ya).predict_proba(df[RAW24].iloc[part == j])[:, 1]
        f["orig_likeness"] = like
        return _frame(f, df.index)

    return _cached("orig_v1", df, build), []


# ---------------------------------------------------------------- 그룹 통계

def _grpstat(df, cat_cols, min_eta2=0.002, max_pairs=12):
    """groupby(키)[값]의 평균과 그 안에서의 상대 위치 (z 점수, 평균 대비 비, 그룹 내 순위).

    이 데이터는 대부분의 컬럼이 서로 독립이라(EDA.md `변수 간 관계`) 모든 (키, 값) 쌍을 만들면 키를 다시 쓴 열만 늘어난다.
    그래서 키가 값의 분산을 설명하는 비율(eta², 타깃 미사용)이 min_eta2를 넘는 쌍만 남긴다.
    """
    p = _Parts(df)
    keys = [S[c] for c in CATS + INT_COLS] + ["boolpat"] + [f"q20_{S[c]}" for c in CONT]
    scored = []
    for c in CONT:
        x = df[c].to_numpy(np.float64)
        for k in keys:
            if k.endswith("_" + S[c]):
                continue
            n = np.bincount(p[k])
            mean = np.bincount(p[k], weights=x) / np.maximum(n, 1)
            eta2 = (n * (mean - x.mean()) ** 2).sum() / len(x) / x.var()
            if eta2 >= min_eta2:
                scored.append((eta2, k, c))
    f = {}
    for eta2, k, c in sorted(scored, reverse=True)[:max_pairs]:
        x, g = df[c].to_numpy(np.float64), p[k]
        n = np.maximum(np.bincount(g), 1)
        g_mean = np.bincount(g, weights=x) / n
        g_std = np.sqrt(np.maximum(np.bincount(g, weights=x * x) / n - g_mean ** 2, 0))
        mean, std = g_mean[g], g_std[g]
        name = f"{S[c]}_by_{k}"
        f[f"gmean_{name}"] = mean
        f[f"gz_{name}"] = (x - mean) / np.where(std > 0, std, np.nan)
        f[f"gratio_{name}"] = x / np.where(mean > 0, mean, np.nan)
        f[f"grank_{name}"] = pd.Series(x).groupby(g).rank(pct=True).to_numpy()
        print(f"  grpstat: {name} eta2 {eta2:.4f}", flush=True)
    return _frame(f, df.index), []


# ---------------------------------------------------------------- 모델 기반 (타깃 미사용)

def _resid(df, cat_cols):
    """다른 23개 피처로 한 피처를 예측한 값과 실제 값의 차이. 다른 피처로 설명되지 않는 부분만 남긴다.

    velocity_score는 거래 횟수·경과 시간과, merchant_risk_score는 업종과 묶여 있어(EDA.md `서로 연결된 변수`)
    원값 분할로는 '묶인 관계에서 벗어난 정도'를 보기 어렵다. 전체 행을 5묶음으로 나눠 자기 묶음을 뺀 모델로 예측한다.
    """
    import lightgbm as lgb

    reg = ["velocity_score", "merchant_risk_score", "amount_usd"]
    binary = ["ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]

    def build():
        rng = np.random.default_rng(0)
        part = rng.integers(0, 5, len(df))
        f = {}
        for c in reg + binary:
            X = df[[r for r in RAW24 if r != c]]
            t = df[c].to_numpy(np.float64)
            if c == "amount_usd":
                t = np.log1p(t)
            pred = np.zeros(len(df))
            for j in range(5):
                tr = rng.choice(np.where(part != j)[0], 250_000, replace=False)
                kw = dict(n_estimators=200, learning_rate=0.1, num_leaves=31, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, n_jobs=8, verbose=-1, random_state=0)
                if c in reg:
                    pred[part == j] = lgb.LGBMRegressor(**kw).fit(X.iloc[tr], t[tr]).predict(X.iloc[part == j])
                else:
                    pred[part == j] = lgb.LGBMClassifier(**kw).fit(X.iloc[tr], t[tr]).predict_proba(
                        X.iloc[part == j])[:, 1]
            s = S.get(c, c)
            f[f"pred_{s}"] = pred
            f[f"resid_{s}"] = t - pred
            print(f"  resid: {c} 설명력 corr {np.corrcoef(t, pred)[0, 1]:.4f}", flush=True)
        return _frame(f, df.index)

    return _cached("resid_v1", df, build), []


def _unsup(df, cat_cols):
    """비지도 표현: PCA 성분, k-means 중심까지의 거리, Mahalanobis 거리, Isolation Forest 이상 점수."""
    def build():
        # 저장된 값(data/processed)을 읽을 때는 이 라이브러리들이 필요 없다. 새로 만들 때만 불러온다
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.decomposition import PCA
        from sklearn.ensemble import IsolationForest

        Z = {}
        for c in CONT + ["txn_count_last_24h", "cvv_retry_count", "prior_disputes", "customer_age",
                         "card_age_months"] + BOOL_COLS:
            x = df[c].to_numpy(np.float64)
            if c in CENT2:
                x = np.log1p(x)
            Z[c] = (x - x.mean()) / x.std()
        Z = np.stack(list(Z.values()), axis=1)
        f = {}
        pca = PCA(n_components=Z.shape[1], random_state=0).fit(Z)
        comp = pca.transform(Z)
        for i in range(6):
            f[f"pca_{i}"] = comp[:, i]
        f["mahalanobis"] = np.sqrt((comp ** 2 / pca.explained_variance_).sum(1))
        km = MiniBatchKMeans(n_clusters=12, random_state=0, n_init=3, batch_size=10_000).fit(Z)
        dist = km.transform(Z)
        for i in range(12):
            f[f"km_dist_{i}"] = dist[:, i]
        f["km_cluster"] = dist.argmin(1)
        f["km_dist_min"] = dist.min(1)
        iso = IsolationForest(n_estimators=100, max_samples=2048, n_jobs=8, random_state=0).fit(Z)
        f["iso_score"] = iso.score_samples(Z)
        return _frame(f, df.index)

    return _cached("unsup_v1", df, build), []


# ---------------------------------------------------------------- 행 통계

def _rowstat(df, cat_cols):
    """연속형 6개를 train+test 순위(0~1)로 바꾼 뒤의 행별 통계와 순위 쌍의 합·차, 값 빈도의 행별 요약."""
    from scipy.stats import rankdata

    R = np.stack([rankdata(df[c].to_numpy(np.float64)) / len(df) for c in CONT], axis=1)
    srt = np.sort(R, axis=1)
    f = {"rk_mean": R.mean(1), "rk_max": R.max(1), "rk_min": R.min(1), "rk_std": R.std(1),
         "rk_top2": srt[:, -2:].sum(1), "rk_gt90": (R > 0.9).sum(1), "rk_gt99": (R > 0.99).sum(1),
         "rk_lt10": (R < 0.1).sum(1), "rk_lt01": (R < 0.01).sum(1)}
    risk = [CONT.index(c) for c in ["amount_usd", "distance_from_home_km", "velocity_score", "merchant_risk_score"]]
    f["rk_risk_gt95"] = (R[:, risk] > 0.95).sum(1) + (rankdata(df["txn_count_last_24h"]) / len(df) > 0.95)
    for i, j in combinations(range(len(CONT)), 2):
        a, b = S[CONT[i]], S[CONT[j]]
        f[f"rk_{a}_plus_{b}"] = R[:, i] + R[:, j]
        f[f"rk_{a}_minus_{b}"] = R[:, i] - R[:, j]
    cnt = np.stack([df[c].map(df[c].value_counts()).to_numpy(np.float64) for c in CONT], axis=1)
    f["valcnt_min"] = cnt.min(1)
    f["valcnt_unique"] = (cnt == 1).sum(1)
    return _frame(f, df.index), []


def _noise(df, cat_cols):
    """정보가 없는 난수 열 5개. 피처 선택에서 '이보다 중요도가 낮으면 잡음'이라는 기준선으로만 쓴다."""
    rng = np.random.default_rng(0)
    return _frame({f"noise_{i}": rng.standard_normal(len(df)) for i in range(5)}, df.index), []


# ---------------------------------------------------------------- 주기 표현 (sin·cos)

def _fourier(df, cat_cols):
    """`cyc`(시각·요일)가 다루지 않는 세 가지 주기 표현. 타깃을 쓰지 않는다.

    1) 자릿수 위상 `<약칭>_ph<주기>_{s,c}<h>`: 소수 2자리 4개의 값을 주기 1.00(소수부), 0.10(센트 자리)로 감은 각도와
       잔고를 주기 100.00으로 감은 각도. 자릿수 0~9는 순서가 있는 숫자가 아니라 원 위의 위치라, 깊이 3 트리가
       숫자 열에서 {0, 4} 대 {6}을 가르려면 분할이 여러 번 필요하다(`040`). sin·cos 조화 h개는 그 원 위의 매끄러운 함수다.
    2) 분위수 위치의 조화 `rkf_<약칭>_{s,c}<k>`: 연속형 6개의 train+test 순위 r(0~1)에 대한 sin·cos(2πkr), k = 1, 2, 4.
       분할 한 번으로 가운데 띠(양 끝이 아닌 구간)를 떼어 낼 수 있게 한다.
    3) 정수 주기: 카드 나이의 12개월 주기, 고객 나이의 10년 주기.
    """
    from scipy.stats import rankdata

    f = {}

    def waves(name, theta, harmonics):
        for h in harmonics:
            f[f"{name}_s{h}"] = np.sin(2 * np.pi * h * theta)
            f[f"{name}_c{h}"] = np.cos(2 * np.pi * h * theta)

    for c in CENT2:
        u = _units(df, c)
        waves(f"{S[c]}_ph1", (u % 100) / 100.0, (1, 2, 3))    # 소수부: 첫째 자리가 큰 위치, 센트가 그 안의 위치
        waves(f"{S[c]}_phc", (u % 10) / 10.0, (1,))           # 센트 자리만
    waves("bal_ph100", (_units(df, "account_balance_usd") % 10000) / 10000.0, (1, 2, 3))   # 십의 자리가 큰 위치
    for c in CONT:
        waves(f"rkf_{S[c]}", rankdata(df[c].to_numpy(np.float64)) / len(df), (1, 2, 4))
    waves("cardage_ph12", (df["card_age_months"].to_numpy(np.float64) % 12) / 12.0, (1,))
    waves("age_ph10", (df["customer_age"].to_numpy(np.float64) % 10) / 10.0, (1,))
    return _frame(f, df.index), []


# ---------------------------------------------------------------- 임베딩 (타깃 미사용)

def _cooc_embed(codes, blocks, d, min_share=1e-4):
    """토큰(열 × 수준) 지시변수의 '서로 다른 블록 사이' 상관 행렬을 고유분해한 행 임베딩 (n, d).

    codes: 열마다의 정수 코드 배열. blocks: 열마다의 블록 번호 — 같은 블록(같은 원본 컬럼에서 나온 열) 사이의 상관은 0으로 지운다.
    한 열 안의 수준들은 서로 배타적이라 그 상관이 행렬을 지배하는데, 보고 싶은 것은 열 사이에 함께 움직이는 구조이기 때문이다.
    행의 임베딩은 그 행이 가진 토큰들의 적재값(고유벡터 / 토큰 표준편차) 합이다.
    """
    n = len(codes[0])
    L = [int(c.max()) + 1 for c in codes]
    off = np.r_[0, np.cumsum(L)]
    mu = np.concatenate([np.bincount(c, minlength=l) / n for c, l in zip(codes, L)])
    sd = np.sqrt(mu * (1 - mu))
    ok = mu >= min_share                      # 드문 수준은 표준편차가 작아 적재값이 폭주한다
    C = np.zeros((off[-1], off[-1]))
    for a, b in combinations(range(len(codes)), 2):
        if blocks[a] == blocks[b]:
            continue
        joint = np.bincount(codes[a].astype(np.int64) * L[b] + codes[b], minlength=L[a] * L[b]).reshape(L[a], L[b]) / n
        ia, ib = slice(off[a], off[a + 1]), slice(off[b], off[b + 1])
        blk = (joint - np.outer(mu[ia], mu[ib])) / np.maximum(np.outer(sd[ia], sd[ib]), 1e-12)
        blk[~ok[ia]] = 0
        blk[:, ~ok[ib]] = 0
        C[ia, ib], C[ib, ia] = blk, blk.T
    val, vec = np.linalg.eigh(C)
    top = np.argsort(val)[::-1][:d]
    W = np.where(ok[:, None], vec[:, top] / np.maximum(sd, 1e-12)[:, None], 0.0)
    emb = np.zeros((n, d))
    for i, c in enumerate(codes):
        emb += W[off[i] + c]
    return emb, val[top]


def _dae_embed(df, d=16, epochs=8, swap=0.15, seed=0):
    """잡음 제거 오토인코더의 병목 d차원과 행별 복원 오차. 입력의 15%를 다른 행의 값으로 바꿔 넣고 원래 값을 복원시킨다.

    바뀐 칸은 나머지 열에서 추측해야 하므로, 병목은 '열 사이 관계'를 담는 쪽으로 학습된다(그냥 오토인코더는 값을 베끼면 된다).
    수치 13개는 순위 → 정규 점수, bool은 ±1, 범주는 원-핫. 바꿔 넣는 단위는 컬럼(범주는 원-핫 묶음 전체)이다.
    """
    import torch
    from scipy.stats import norm, rankdata

    cols, gid = [], []
    for g, c in enumerate(CONT + INT_COLS):
        r = rankdata(df[c].to_numpy(np.float64)) / (len(df) + 1)
        cols.append(norm.ppf(r)[:, None])
        gid.append(g)
    for c in BOOL_COLS:
        cols.append((df[c].to_numpy(np.float64) * 2 - 1)[:, None])
        gid.append(len(gid))
    g = len(gid)
    for c in CATS:
        oh = np.eye(len(df[c].cat.categories))[df[c].cat.codes.to_numpy()]
        cols.append((oh - oh.mean(0)) / oh.std(0))
        gid += [g] * oh.shape[1]
        g += 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    X = torch.tensor(np.hstack(cols), dtype=torch.float32, device=dev)
    gid = torch.tensor(gid, device=dev)
    D, n = X.shape[1], len(X)
    enc = torch.nn.Sequential(torch.nn.Linear(D, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, d)).to(dev)
    dec = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.ReLU(), torch.nn.Linear(64, 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, D)).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    gen = torch.Generator(device=dev).manual_seed(seed)
    for ep in range(epochs):
        perm, tot = torch.randperm(n, device=dev, generator=gen), 0.0
        for i in range(0, n, 2048):
            xb = X[perm[i:i + 2048]]
            other = X[torch.randint(0, n, (len(xb),), device=dev, generator=gen)]
            mask = (torch.rand(len(xb), g, device=dev, generator=gen) < swap)[:, gid]
            loss = ((dec(enc(torch.where(mask, other, xb))) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        print(f"  emb: dae epoch {ep + 1}/{epochs} 복원 오차 {tot / n:.4f}", flush=True)
    z, err = [], []
    with torch.no_grad():
        for i in range(0, n, 100_000):
            zb = enc(X[i:i + 100_000])
            z.append(zb.cpu().numpy())
            err.append(((dec(zb) - X[i:i + 100_000]) ** 2).mean(1).cpu().numpy())
    return np.concatenate(z), np.concatenate(err)


def _emb(df, cat_cols):
    """타깃을 보지 않는 임베딩 세 가지. train+test 전체로 한 번 학습하므로 fold 누출이 없고 좌표축이 모든 행에서 같다.

    - `dae_<i>`, `dae_err`: 잡음 제거 오토인코더의 병목 16차원과 복원 오차
    - `tok_<i>`: 범주 5·정수 7·bool 6·연속형 10구간 6의 열 사이 동시 등장 임베딩 8차원
    - `dg_<i>`: 자릿수 30자리의 컬럼 사이 동시 등장 임베딩 6차원. 세 컬럼의 자릿수를 함께 움직이는 행 단위 숨은 상태
      (EDA.md `소수 자릿수`)가 있다면 라벨 없이 이 축에 나타난다
    타깃으로 학습한 신경망의 은닉층은 쓰지 않는다 — fold마다 따로 학습한 신경망끼리는 좌표축이 맞지 않아 nested로 만들 수 없다.
    """
    def build():
        p = _Parts(df)
        f = {}
        z, err = _dae_embed(df)
        f.update({f"dae_{i}": z[:, i] for i in range(z.shape[1])})
        f["dae_err"] = err
        tok = [S[c] for c in CATS + INT_COLS] + list(BOOL_COLS) + [f"q10_{S[c]}" for c in CONT]
        e, val = _cooc_embed([p[t] for t in tok], list(range(len(tok))), 8)
        print(f"  emb: tok 고유값 {np.round(val, 4).tolist()}", flush=True)
        f.update({f"tok_{i}": e[:, i] for i in range(8)})
        dg = [(_digit_name(c, k), b) for b, (c, ks) in enumerate(DIGIT_POS.items()) for k in ks]
        e, val = _cooc_embed([p[nm] for nm, _ in dg], [b for _, b in dg], 6)
        print(f"  emb: dg 고유값 {np.round(val, 4).tolist()}", flush=True)
        f.update({f"dg_{i}": e[:, i] for i in range(6)})
        return _frame(f, df.index)

    return _cached("emb_v1", df, build), []


# ---------------------------------------------------------------- 동시 등장 lift · 값 격자 · 잠재 계층 · 놀람도 (149~)

def _pmi(df, cat_cols):
    """조합 키의 동시 등장 lift: log(실제 결합 빈도 / 각 부품이 독립일 때 기대되는 결합 빈도).

    `count`는 결합 빈도 자체라 흔한 수준끼리의 조합이면 무조건 크다. 여기서는 주변 빈도를 나눠 '함께 나오는 정도'만 남긴다.
    부품이 셋 이상이면 전체가 독립일 때의 기대 빈도와 비교한다. 타깃을 쓰지 않는다.
    """
    p = _Parts(df)
    n = len(df)
    f = {}
    for name, parts in _count_keys().items():
        if len(parts) < 2:
            continue
        _, inv, cnt = np.unique(p.combo(parts), return_inverse=True, return_counts=True)
        log_exp = np.full(n, np.log(n))
        for nm in parts:
            log_exp += np.log(np.bincount(p[nm])[p[nm]] / n)
        f[f"pmi_{name}"] = np.log(cnt[inv]) - log_exp
    return _frame(f, df.index), []


def _gap(df, cat_cols):
    """연속형 6개의 값 격자(최소 단위 정수) 위에서 본 이웃 구조. 타깃을 쓰지 않는다.

    대회 값은 원본 값을 재사용하므로(EDA.md `소수 자릿수`) 값마다 등장 횟수가 이웃 값과 크게 다를 수 있다.
    `freq`는 등장 횟수 자체라 분포의 꼬리 여부와 섞인다. 여기서는 주변 창과 비교한 상대값을 준다.
    - gap_prev / gap_next: 바로 아래·위 고유값까지의 거리(단위 수)
    - spike<w>: 자기 값의 등장 횟수 / 창(±w 단위) 안 고유값들의 평균 등장 횟수. 1보다 크면 주변보다 솟은 값
    - occ<w>: 창 안 격자점 중 실제로 나온 값의 비율
    """
    f = {}
    for c in CONT:
        s, u = S[c], _units(df, c)
        vals, inv, cnt = np.unique(u, return_inverse=True, return_counts=True)
        gaps = np.diff(vals).astype(np.float64)
        f[f"gap_prev_{s}"] = np.r_[np.nan, gaps][inv]
        f[f"gap_next_{s}"] = np.r_[gaps, np.nan][inv]
        csum = np.r_[0, np.cumsum(cnt)]
        for w in (5, 50):
            lo, hi = np.searchsorted(vals, vals - w, side="left"), np.searchsorted(vals, vals + w, side="right")
            f[f"spike{w}_{s}"] = (cnt / ((csum[hi] - csum[lo]) / (hi - lo)))[inv]
            f[f"occ{w}_{s}"] = ((hi - lo) / (2 * w + 1))[inv]
    return _frame(f, df.index), []


def _lca(codes, K, n_iter=5000, n_init=8, seed=0):
    """범주형 변수 여러 개의 잠재 계층 모형(조건부 독립 혼합)을 EM으로 맞춘다. (사후 확률 (n, K), 행별 로그 가능도)."""
    # 사후 확률은 숫자 조합의 함수라, 행이 아니라 조합 칸(최대 10^4개)과 그 행 수로 EM을 돈다. 그래서 수렴할 때까지 돌릴 수 있다
    V = len(codes)
    L = [int(c.max()) + 1 for c in codes]
    cell, inv, w = np.unique(np.stack(codes, axis=1), axis=0, return_inverse=True, return_counts=True)
    inv, w = inv.ravel(), w.astype(np.float64)
    best = None
    for init in range(n_init):
        rng = np.random.default_rng(seed + init)
        post = rng.dirichlet(np.ones(K) * 5, size=len(cell))
        prev = -np.inf
        for _ in range(n_iter):
            pw = post * w[:, None]
            ll = np.tile(np.log(pw.sum(0) / w.sum()), (len(cell), 1))
            for v in range(V):
                th = np.stack([np.bincount(cell[:, v], weights=pw[:, k], minlength=L[v]) for k in range(K)], axis=1) + 1.0
                ll += np.log(th / th.sum(0))[cell[:, v]]
            mx = ll.max(1, keepdims=True)
            row = mx[:, 0] + np.log(np.exp(ll - mx).sum(1))
            post = np.exp(ll - row[:, None])
            tot = float((row * w).sum())
            if tot - prev < 1e-7:
                break
            prev = tot
        if best is None or tot > best[2]:
            best = (post, row, tot)
    order = np.argsort((best[0] * w[:, None]).sum(0))[::-1]   # 계층 번호는 비중이 큰 순으로 고정한다
    return best[0][:, order][inv], best[1][inv]


def _latent(df, cat_cols):
    """소수 자리 숫자만으로 맞춘 잠재 계층 모형의 사후 확률과 독립 대비 로그 가능도 비. 타깃을 쓰지 않는다.

    hours·amount·distance의 소수 첫째 자리는 라벨을 거치지 않고도 서로 약하게 묶여 있다(EDA.md `소수 자릿수`의 행 단위 숨은 상태).
    `emb`의 `dg_*`는 앞자리 숫자를 통해 들어온 값 크기의 상관이 축을 차지해 그 상태를 못 잡았다(`091`). 여기서는 값 크기와
    무관한 자리만, 컬럼마다 한 자리씩 넣어 컬럼 사이 의존만 남긴다.
    - k4: `digit` 그룹의 네 자리(K = 2, 3) · d3: 그중 서로 묶인 세 컬럼만(K = 2) · c4: 센트 자리 넷(K = 2)
    """
    def build():
        p = _Parts(df)
        sets = {"k4": KEY4, "d3": KEY4[:3], "c4": [_digit_name(c, 0) for c in CENT2]}
        f = {}
        for name, keys in sets.items():
            codes = [p[k].astype(np.int64) for k in keys]
            indep = sum(np.log(np.bincount(c) / len(c))[c] for c in codes)
            for K in ((2, 3) if name == "k4" else (2,)):
                post, row = _lca(codes, K)
                for k in range(K - 1):
                    f[f"lca_{name}_K{K}_p{k}"] = post[:, k]
                f[f"lca_{name}_K{K}_lift"] = row - indep
                print(f"  latent: {name} K={K} 계층 비중 {np.round(post.mean(0), 3).tolist()} · "
                      f"행 평균 로그 가능도 이득 {np.mean(row - indep):.5f}", flush=True)
        return _frame(f, df.index)

    return _cached("latent_v1", df, build), []   # EM이 수렴까지 약 6분 걸려 저장해 둔다


def _resid2(df, cat_cols):
    """`resid`가 다루지 않은 나머지 컬럼의 '다른 23개로 설명되지 않는 부분'과 범주의 놀람도. 타깃을 쓰지 않는다.

    수치 8개는 예측값과 잔차, bool 3개는 예측 확률과 잔차, 범주 5개는 관측된 수준의 −log 예측 확률(놀람도).
    행 전체의 놀람도 합(`surp_sum`)과 표준화 잔차 제곱합(`resid2_ss`)은 '컬럼 사이 관계에서 벗어난 정도'의 요약이다.
    전체 행을 5묶음으로 나눠 자기 묶음을 뺀 모델로 예측한다(`resid`와 같은 방식).
    """
    import lightgbm as lgb

    reg = ["hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "txn_count_last_24h",
           "cvv_retry_count", "prior_disputes", "customer_age", "card_age_months"]
    binary = ["is_foreign_transaction", "is_new_merchant", "used_vpn"]

    def build():
        rng = np.random.default_rng(1)
        part = rng.integers(0, 5, len(df))
        kw = dict(n_estimators=120, learning_rate=0.1, num_leaves=31, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, n_jobs=8, verbose=-1, random_state=0)
        f, ss, surp = {}, np.zeros(len(df)), np.zeros(len(df))
        for c in reg + binary + CATS:
            X = df[[r for r in RAW24 if r != c]]
            if c in CATS:
                t = df[c].cat.codes.to_numpy()
            else:
                t = df[c].to_numpy(np.float64)
                t = np.log1p(t) if c in CENT2 else t
            out = np.zeros(len(df))
            for j in range(5):
                tr = rng.choice(np.where(part != j)[0], 200_000, replace=False)
                te = part == j
                if c in reg:
                    out[te] = lgb.LGBMRegressor(**kw).fit(X.iloc[tr], t[tr]).predict(X.iloc[te])
                elif c in binary:
                    out[te] = lgb.LGBMClassifier(**kw).fit(X.iloc[tr], t[tr]).predict_proba(X.iloc[te])[:, 1]
                else:
                    m = lgb.LGBMClassifier(**{**kw, "n_estimators": 60}).fit(X.iloc[tr], t[tr])
                    pr = m.predict_proba(X.iloc[te])
                    col = np.searchsorted(m.classes_, t[te])
                    out[te] = -np.log(np.clip(pr[np.arange(te.sum()), col], 1e-9, 1))
            s = S.get(c, c)
            if c in CATS:
                f[f"surp_{s}"] = out
                surp += out
                print(f"  resid2: {c} 평균 놀람도 {out.mean():.4f}", flush=True)
            else:
                f[f"pred2_{s}"] = out
                f[f"resid2_{s}"] = t - out
                ss += ((t - out) / (t - out).std()) ** 2
                if c in binary:
                    surp += -np.log(np.clip(np.where(t > 0, out, 1 - out), 1e-9, 1))
                print(f"  resid2: {c} 설명력 corr {np.corrcoef(t, out)[0, 1]:.4f}", flush=True)
        f["surp_sum"], f["resid2_ss"] = surp, ss
        return _frame(f, df.index)

    return _cached("resid2_v1", df, build), []


def _dae_inputs(df):
    """DAE 입력 행렬과 열 → 원본 컬럼 번호. 수치 13개는 순위 → 정규 점수, bool은 ±1, 범주는 표준화한 원-핫(`_dae_embed`와 같은 표현)."""
    from scipy.stats import norm, rankdata

    cols, gid, names = [], [], []
    for c in CONT + INT_COLS:
        cols.append(norm.ppf(rankdata(df[c].to_numpy(np.float64)) / (len(df) + 1))[:, None])
        gid.append(len(names))
        names.append(c)
    for c in BOOL_COLS:
        cols.append((df[c].to_numpy(np.float64) * 2 - 1)[:, None])
        gid.append(len(names))
        names.append(c)
    for c in CATS:
        oh = np.eye(len(df[c].cat.categories))[df[c].cat.codes.to_numpy()]
        cols.append((oh - oh.mean(0)) / oh.std(0))
        gid += [len(names)] * oh.shape[1]
        names.append(c)
    return np.hstack(cols).astype(np.float32), np.array(gid), names


def _daew(df, cat_cols, width=1024, epochs=30, swap=0.15, n_pc=32, seed=0):
    """병목이 없는 넓은 잡음 제거 오토인코더의 표현. 타깃을 쓰지 않고 train+test로 한 번 학습한다.

    `emb`의 `dae_*`는 병목 16차원이라 열 사이 관계 대부분을 눌러 버렸다(`091`). 여기서는 은닉층을 입력(54)보다 훨씬 넓게
    (width × 3층) 두고 좁히지 않는다. 입력 칸의 15%를 다른 행의 값으로 바꿔 넣고 원래 값을 복원시키는 것은 같다.
    - `dw_pc<i>`: 세 은닉층 활성값(3 × width 차원)을 이은 것의 주성분 n_pc개. 활성값 전체는 100만 행에 12GB라 열로 둘 수 없다
    - `dwe_<컬럼>`: 입력을 그대로 넣었을 때 그 컬럼의 복원 오차
    - `dwm_<컬럼>`: 그 컬럼만 다른 행의 값으로 가리고 나머지로 복원했을 때의 오차 — '나머지 23개로 이 값을 얼마나 못 맞히는가'
    - `dw_err`, `dwm_sum`: 위 둘의 행 합
    """
    def build():
        import torch

        Xn, gid, names = _dae_inputs(df)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(seed)
        gen = torch.Generator(device=dev).manual_seed(seed)
        X = torch.tensor(Xn, device=dev)
        gid_t = torch.tensor(gid, device=dev)
        D, n, G = X.shape[1], len(X), len(names)
        layers = torch.nn.ModuleList([torch.nn.Linear(D if i == 0 else width, width) for i in range(3)]).to(dev)
        out = torch.nn.Linear(width, D).to(dev)

        def hidden(x):
            hs = []
            for lin in layers:
                x = torch.relu(lin(x))
                hs.append(x)
            return hs

        params = list(layers.parameters()) + list(out.parameters())
        opt = torch.optim.Adam(params, lr=1e-3)
        steps = epochs * ((n + 2047) // 2048)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        for ep in range(epochs):
            perm, tot = torch.randperm(n, device=dev, generator=gen), 0.0
            for i in range(0, n, 2048):
                xb = X[perm[i:i + 2048]]
                other = X[torch.randint(0, n, (len(xb),), device=dev, generator=gen)]
                mask = (torch.rand(len(xb), G, device=dev, generator=gen) < swap)[:, gid_t]
                loss = ((out(hidden(torch.where(mask, other, xb))[-1]) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(xb)
            if ep % 5 == 4 or ep == epochs - 1:
                print(f"  daew: epoch {ep + 1}/{epochs} 복원 오차 {tot / n:.4f}", flush=True)
        f = {}
        B = 50_000
        with torch.no_grad():
            # 1) 활성값의 평균·공분산을 모아 주성분을 구한다
            H = 3 * width
            sm, cov = torch.zeros(H, dtype=torch.float64, device=dev), torch.zeros(H, H, dtype=torch.float64, device=dev)
            for i in range(0, n, B):
                h = torch.cat(hidden(X[i:i + B]), dim=1).double()
                sm += h.sum(0)
                cov += h.T @ h
            mean = sm / n
            cov = cov / n - torch.outer(mean, mean)
            val, vec = torch.linalg.eigh(cov)
            top = torch.argsort(val, descending=True)[:n_pc]
            W = vec[:, top].float()
            share = (val[top] / val.clamp(min=0).sum()).cpu().numpy()
            print(f"  daew: 주성분 {n_pc}개 설명 분산 {share.sum():.3f} (첫 5개 {np.round(share[:5], 3).tolist()})", flush=True)
            # 2) 주성분 점수와 컬럼별 복원 오차
            pcs, err = [], []
            onehot = torch.nn.functional.one_hot(gid_t, G).float()          # (D, G): 열 → 원본 컬럼
            width_g = onehot.sum(0)
            for i in range(0, n, B):
                hs = hidden(X[i:i + B])
                pcs.append(((torch.cat(hs, dim=1) - mean.float()) @ W).cpu().numpy())
                err.append((((out(hs[-1]) - X[i:i + B]) ** 2) @ onehot / width_g).cpu().numpy())
            pcs, err = np.concatenate(pcs), np.concatenate(err)
            # 3) 한 컬럼씩 가리고 복원한 오차
            masked = np.empty((n, G), np.float32)
            for g in range(G):
                cols_g = gid_t == g
                for i in range(0, n, B):
                    xb = X[i:i + B]
                    other = X[torch.randint(0, n, (len(xb),), device=dev, generator=gen)]
                    rec = out(hidden(torch.where(cols_g, other, xb))[-1])
                    masked[i:i + B, g] = ((rec - xb)[:, cols_g] ** 2).mean(1).cpu().numpy()
        for k in range(n_pc):
            f[f"dw_pc{k}"] = pcs[:, k]
        for g, c in enumerate(names):
            f[f"dwe_{S.get(c, c)}"] = err[:, g]
            f[f"dwm_{S.get(c, c)}"] = masked[:, g]
        f["dw_err"], f["dwm_sum"] = err.sum(1), masked.sum(1)
        return _frame(f, df.index)

    return _cached("daew_v1", df, build), []


def _snap_units(df):
    """연속형 6개의 snap 값(최소 단위 정수): 원본에 같은 값이 있으면 그 값, 없으면 수치로 가장 가까운 원본 값.
    같은 거리면 원본 행 순서에서 먼저 나온 값 — 공개 해법(cdeotte/kaggle-playground-solutions s6e3 `snap_features/build.py`)과
    같은 규칙. 라벨을 보지 않는다. → {컬럼: snap 정수 배열}"""
    o, _ = _load_orig(df)
    out = {}
    for c in CONT:
        u = _units(df, c)
        vals, first = np.unique(_units(o, c), return_index=True)   # 정렬된 원본 고유값, 원본에서 처음 나온 행
        j = np.clip(np.searchsorted(vals, u), 1, len(vals) - 1)
        d_lo, d_hi = u - vals[j - 1], vals[j] - u                  # 값이 원본 범위 밖이면 한쪽이 음수가 되어 안쪽 끝을 고른다
        pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (first[j] < first[j - 1]))
        out[c] = np.where(pick_hi, vals[j], vals[j - 1])
    return out


def _snap(df, cat_cols):
    """snap 피처 (공개 해법 s6e3 Churn 1위): 원본에 없는 합성 값을 가장 가까운 원본 값으로 옮긴 값 snap_<약칭>과
    그 차이 snapd_<약칭> = snap − 값. 대회 값은 원본 값을 재사용한다(잔고 84.8%, 금액 97.4%가 원본 값과 일치, `EDA.md`).
    원본에 있는 값이면 snap은 값 그대로, 차이는 0이다."""
    sn = _snap_units(df)
    f = {}
    for c in CONT:
        k = 100 if c in CENT2 else 10
        f[f"snap_{S[c]}"] = sn[c] / k
        f[f"snapd_{S[c]}"] = (sn[c] - _units(df, c)) / k
    return _frame(f, df.index), []


def _snaporig(df, cat_cols):
    """원본 prior (공개 해법 s6e3): 원본에서 snap 값을 가진 행들의 사기율 — 원본의 groupby(값)[타깃].mean()을 snap 값에 붙인다.
    평활하지 않는다(공개 해법과 같다). `orig` 그룹의 orig_te_x<약칭>은 정확히 같은 값만 찾아 원본에 없는 값을 NaN으로 두지만,
    이것은 snap을 거쳐 모든 행이 값을 받는다."""
    o, yo = _load_orig(df)
    sn = _snap_units(df)
    f = {}
    for c in CONT:
        rate = pd.DataFrame({"u": _units(o, c), "y": yo}).groupby("u")["y"].mean()
        f[f"osnap_{S[c]}"] = pd.Series(sn[c]).map(rate).to_numpy()
    return _frame(f, df.index), []


def _radix(df, cat_cols):
    """radix 키 (공개 해법 s6e3·s6e4·s6e5): snap 값과 범주 코드를 정수 하나로 묶은 수치 열 rdx_<연속형>_<범주> =
    범주 코드 × (값 수준 수) + snap 값의 순위. 트리가 분기 한 번으로 '이 범주 안에서 값이 어디까지'를 가를 수 있다.
    공개 해법은 round(100 × snap) + 100,000 × 범주 코드다. 잔고는 1,270만 센트까지라 그대로 곱하면 XGBoost의 float32에서
    자리가 뭉개지므로, 값 대신 snap 값의 순위(train+test 고유값 기준, 순서가 같아 트리 분기는 같다)를 쓴다. 라벨을 보지 않는다."""
    sn = _snap_units(df)
    f = {}
    for c in CONT:
        r = np.unique(sn[c], return_inverse=True)[1]
        n = int(r.max()) + 1
        for k in CATS:
            f[f"rdx_{S[c]}_{S[k]}"] = df[k].cat.codes.to_numpy(np.int64) * n + r
    return _frame(f, df.index), []


def _origx(df, cat_cols):
    """`orig` 그룹에서 원본 데이터의 라벨을 쓰지 않는 열만: 값이 원본에 있는가·원본에서의 등장 횟수·대회/원본 밀도 비·원본 행처럼 보이는 정도.

    `orig`는 원본 라벨로 만든 `orig_model_pred`·`orig_te_*`와 한 묶음이라 통째로만 넣고 뺐다(`041`, `047`). 열 이름은 `orig`와
    함께 쓸 수 있게 ox_로 바꾼다.
    """
    f = _orig(df, cat_cols)[0]
    cols = [c for c in f.columns if c.startswith(("orig_has_", "orig_cnt_", "orig_dens_")) or c == "orig_likeness"]
    return f[cols].rename(columns=lambda c: "ox_" + c[5:]), []


VALCAT_DEC = ["amount_usd", "hours_since_last_txn", "velocity_score", "distance_from_home_km"]
VALCAT_BINS = [("merchant_risk_score", 7), ("hours_since_last_txn", 500), ("hours_since_last_txn", 1000)]
VALCAT_COMBOS = [("merchant_category", "card_type", "txn_count_last_24h"), ("merchant_category", "customer_age")]


def _valcat(df, cat_cols):
    """수치 값을 통째로 범주로 바꾼 열 — 신경망이 값마다 임베딩을 배우게 한다 (공개 RealMLP 노트북의 입력 표현).

    target encoding은 '값별 사기율'을 숫자 하나로 줄여 넘긴다. 범주로 넘기면 모델이 값마다 벡터를 직접 배운다.
    - vc_int_<약칭>: 수치 13개의 정수부. 잔고·금액은 수준이 수천~수만이다
    - vc_dec_<약칭>: 금액·시간·속도 점수·거리의 소수부(0~99. 속도 점수는 소수 1자리라 10 단위)
    - vn_dec_<약칭>: 같은 소수부를 수치 열(0~0.99)로
    - vc_q<구간 수>_<약칭>: 분위수 구간 — 가맹점 위험 점수 7, 시간 500·1000
    - vc_x_<약칭>_...: 조합 키 2개 (업종 × 카드 종류 × 24시간 거래 수, 업종 × 나이)
    범주 코드는 train+test 합집합으로 매긴다. 타깃을 보지 않는다. 트리 모델에는 수준이 너무 많아 맞지 않는다.
    """
    def cat(a):
        return pd.Categorical(pd.factorize(np.asarray(a), sort=True)[0])

    nums = CONT + INT_COLS
    u = {c: _units(df, c) for c in nums}
    unit = {c: 100 if c in CENT2 else 10 if c in SCORE1 else 1 for c in nums}
    cols = {}
    for c in nums:
        cols[f"vc_int_{S[c]}"] = cat(u[c] // unit[c])
    for c in VALCAT_DEC:
        dec = (u[c] % unit[c]) * (100 // unit[c])
        cols[f"vc_dec_{S[c]}"] = cat(dec)
        cols[f"vn_dec_{S[c]}"] = (dec / 100).astype(np.float32)
    for c, q in VALCAT_BINS:
        cols[f"vc_q{q}_{S[c]}"] = cat(_qbin(df[c].to_numpy(np.float64), q))
    for combo in VALCAT_COMBOS:
        code = np.zeros(len(df), dtype=np.int64)
        for c in combo:
            a = df[c].cat.codes.to_numpy(np.int64) if c in CATS else u[c]
            code = code * (int(a.max()) + 1) + a
        cols["vc_x_" + "_".join(S[c] for c in combo)] = cat(code)
    f = pd.DataFrame(cols, index=df.index)
    return f, [c for c in f.columns if c.startswith("vc_")]


def _valkey(df, cat_cols):
    """valcat에 없는 값 단위 키를 범주 열로 — GLM·GLM 시작 부스팅(src/glm_boost.py)이 target encoding으로 받는 값·자릿수 키를
    신경망이 임베딩으로 직접 배우게 한다. 연속형 6개(CONT)마다:
    - vk_v_<약칭>: 값 그대로(센트·0.1점 단위 정수). 잔고는 수준이 4만 개를 넘는다
    - vk_cents_<약칭>: 소수부. valcat의 vc_dec_*에 없는 잔고·가맹점 위험 점수만
    - vk_ten_<약칭>: 정수부 / 10 · vk_d1_<약칭>: 소수 첫째 자리까지(값 × 10의 내림)
    - vk_l1_<약칭>·vk_l2_<약칭>: 정수부 자릿수 + 앞 1·2자리
    GPT-2 토큰 키(t1·t2·tl·tn)는 CSV 문자열이 필요해 넣지 않았다. 범주 코드는 train+test 합집합, 타깃을 보지 않는다.
    """
    def cat(a):
        return pd.Categorical(pd.factorize(np.asarray(a), sort=True)[0])

    cols = {}
    for c in CONT:
        u = _units(df, c)
        unit = 100 if c in CENT2 else 10
        i = u // unit
        cols[f"vk_v_{S[c]}"] = cat(u)
        if c not in VALCAT_DEC:
            cols[f"vk_cents_{S[c]}"] = cat(u % unit)
        cols[f"vk_ten_{S[c]}"] = cat(i // 10)
        if c in CENT2:
            cols[f"vk_d1_{S[c]}"] = cat(u // 10)
        istr = pd.Series(i).astype(str)
        cols[f"vk_l1_{S[c]}"] = cat((istr.str.len() * 10 + istr.str[0].astype(int)).to_numpy())
        cols[f"vk_l2_{S[c]}"] = cat((istr.str.len() * 100 + istr.str[:2].astype(int)).to_numpy())
    f = pd.DataFrame(cols, index=df.index)
    return f, list(f.columns)


GROUPS = {"ratio": _ratio, "freq": _freq, "catcombo": _catcombo, "digit": _digit,
          "digit_all": _digit_all, "digitx": _digitx, "arith": _arith, "cyc": _cyc, "flag": _flag,
          "count": _count, "orig": _orig, "grpstat": _grpstat, "resid": _resid, "unsup": _unsup,
          "rowstat": _rowstat, "noise": _noise, "fourier": _fourier, "emb": _emb,
          "pmi": _pmi, "gap": _gap, "latent": _latent, "resid2": _resid2, "origx": _origx, "daew": _daew,
          "valcat": _valcat, "valkey": _valkey, "snap": _snap, "snaporig": _snaporig, "radix": _radix}
CAT_GROUPS = {"catcombo", "valcat", "valkey"}  # 범주 열을 내는 그룹. 무한대 치환(replace)을 거치지 않는다


# ---------------------------------------------------------------- target encoding용 키

TE_KEY_GROUPS = {"numparts"}


def _te_key_parts(groups=()):
    """target encoding 키 이름 → 그 키를 이루는 부품 이름 목록. te_keys와 feature_sources가 함께 쓴다.

    groups: 기본 키에 더할 묶음 이름 (config target_enc.key_groups). 기본 키 집합은 바꾸지 않는다 — 기존 실험의 열이 그대로여야 한다.
    - numparts: 연속형 6개를 글로 썼을 때의 조각 — 정수부(_int), 정수부에서 일의 자리를 뗀 것(_tens), 앞 한 자리(_lead)·두 자리(_lead2),
      자릿수 개수(_ndig), 소수 2자리 컬럼은 소수 첫째 자리까지의 값(_t1). 공개 노트북의 digit key(integer·tens·tenths·leading·length)에
      해당한다. 소수 두 자리(_frac2)와 값 그대로(x_)는 기본 키에 이미 있다
    """
    unknown = set(groups) - TE_KEY_GROUPS
    if unknown:
        raise ValueError(f"알 수 없는 target_enc.key_groups: {sorted(unknown)}")
    cats = [S[c] for c in CATS]
    ints = [S[c] for c in INT_COLS]
    cont = [S[c] for c in CONT]
    digits = [_digit_name(c, k) for c, ks in DIGIT_POS.items() for k in ks]
    keys = {n: [n] for n in cats + ints + digits}
    for r in (2, 3):
        for names in combinations(cats, r):
            keys["_".join(names)] = list(names)
    keys.update({"hour_dow": ["hour", "dow"], "cvv_disp": ["cvv", "disp"], "boolpat": ["boolpat"],
                 "cvv_boolpat": ["cvv", "boolpat"], "age_cardage": ["age", "cardage"]})
    for c in cats:
        keys[f"{c}_cvv"] = [c, "cvv"]
        keys[f"{c}_boolpat"] = [c, "boolpat"]
    for r in (2, 3, 4):
        for names in combinations(KEY4, r):
            keys["k4_" + "_".join(n.split("_")[0] for n in names)] = list(names)
    for n in KEY4:
        keys[f"{n}_cvv"] = [n, "cvv"]
    for c in CENT2:
        keys[f"{S[c]}_frac2"] = [f"{S[c]}_frac2"]
    for c in cont:
        keys[f"x_{c}"] = [f"x_{c}"]          # 값 그대로
        keys[f"q50_{c}"] = [f"q50_{c}"]      # 50구간
        keys[f"q20{c}_cvv"] = [f"q20_{c}", "cvv"]
        keys[f"q20{c}_txn"] = [f"q20_{c}", "txn"]
        keys[f"q20{c}_mcat"] = [f"q20_{c}", "mcat"]
    for a, b in combinations(cont, 2):       # 20×20 구간의 2차원 사기율 지도
        keys[f"q20{a}_q20{b}"] = [f"q20_{a}", f"q20_{b}"]
    if "numparts" in groups:
        for c in CONT:
            for kind in ("int", "tens", "lead", "lead2", "ndig") + (("t1",) if c in CENT2 else ()):
                keys[f"{S[c]}_{kind}"] = [f"{S[c]}_{kind}"]
    return keys


def te_keys(df, groups=()):
    """target encoding에 쓸 (이름, 정수 코드) 쌍을 하나씩 내놓는다. 인코딩 자체는 src/target_enc.py가 fold 안에서 한다."""
    p = _Parts(df)
    for name, parts in _te_key_parts(groups).items():
        yield name, p.combo(parts)


# ---------------------------------------------------------------- 키 선별용 부품과 후보 (src/key_screen.py)

SCREEN_MODS = [3, 4, 6, 7, 8, 9, 11, 12, 13]
SCREEN_ID_MODS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 20, 25, 50, 100, 1000]


def screen_part_names():
    """선별 후보를 만들 부품 이름 전부. 의미가 있어 보이는지로 거르지 않는다 — 자릿수가 그랬듯 고르는 것은 데이터다."""
    names = [S[c] for c in CATS + INT_COLS] + list(BOOL_COLS) + ["boolpat"]
    names += [_digit_name(c, k) for c, ks in DIGIT_POS.items() for k in ks]
    for c in CONT:
        s = S[c]
        names += [f"{s}_mod{k}" for k in SCREEN_MODS] + [f"{s}_lead", f"{s}_ndig", f"x_{s}"]
        names += [f"q{q}_{s}" for q in ((10, 20, 50, 100) if c in CENT2 else (10, 20, 50))]
        names += [f"{s}_frac2", f"{s}_adj1", f"{s}_adj2"] if c in CENT2 else [f"{s}_adj0"]
    for c in ["customer_age", "card_age_months", "time_of_day_hour"]:
        names += [f"{S[c]}_mod{k}" for k in (3, 4, 6, 7)]
    key8 = KEY4 + [_digit_name(c, 0) for c in CENT2]
    names += [f"dd_{a}__{b}" for a, b in combinations(key8, 2)]
    names += [f"id_mod{k}" for k in SCREEN_ID_MODS]
    names += [f"prevsame_{S[c]}" for c in CATS] + [f"preveq_{d}" for d in KEY4] + ["prevsame_cnt"]
    return names


def screen_candidates(n_levels, max_levels=200_000):
    """(부품 이름 튜플) 후보 목록: 모든 단독, 수준 수의 곱이 max_levels 이하인 모든 쌍, 핵심 부품 26개의 삼중 조합.

    n_levels: {부품 이름: 수준 수}. 후보를 정하는 데 타깃을 쓰지 않는다.
    """
    names = list(n_levels)
    core = KEY4 + [_digit_name(c, 0) for c in CENT2] + [S[c] for c in CATS] + \
        ["cvv", "disp", "txn", "hour", "dow", "age", "boolpat"] + [f"q10_{S[c]}" for c in CONT]
    cands = [(n,) for n in names]
    cands += [(a, b) for a, b in combinations(names, 2) if n_levels[a] * n_levels[b] <= max_levels]
    cands += [t for t in combinations(core, 3) if n_levels[t[0]] * n_levels[t[1]] * n_levels[t[2]] <= max_levels]
    return cands


# 여러 target encoding 열의 logit 합 (나이브 베이즈 점수). 이름은 te_keys의 키 이름
TE_SUMS = {
    "te_nb_main": [S[c] for c in CATS + INT_COLS] + [f"q50_{S[c]}" for c in CONT],
    "te_nb_k4": KEY4,
    "te_nb_digits": [_digit_name(c, k) for c, ks in DIGIT_POS.items() for k in ks],
}
TE_2D = [f"q20{S[a]}_q20{S[b]}" for a, b in combinations(CONT, 2)]


def add_features(X, X_te, cat_cols, groups, return_groups=False):
    """train/test에 같은 방식으로 그룹 피처를 붙인다. (X, X_te, cat_cols)를 돌려준다.

    return_groups=True면 {열 이름: 그룹 이름}을 네 번째로 돌려준다 (피처 중요도를 그룹별로 모을 때 쓴다).
    """
    groups = [groups] if isinstance(groups, str) else list(groups)
    unknown = set(groups) - set(GROUPS) - {"raw"}
    if unknown:
        raise ValueError(f"알 수 없는 피처 그룹: {sorted(unknown)}")
    n = len(X)
    both = pd.concat([X, X_te], ignore_index=True)
    cat_cols = list(cat_cols)
    col_group = {c: "raw" for c in both.columns}
    added = []
    for g in groups:
        if g == "raw":
            continue
        f, new_cats = GROUPS[g](both, cat_cols if g != "catcombo" else list(cat_cols))
        f = f.replace([np.inf, -np.inf], np.nan) if g not in CAT_GROUPS else f
        dup = [c for c in f.columns if c in col_group]
        if dup:
            raise ValueError(f"그룹 {g}의 열 이름이 겹친다: {dup}")
        col_group.update({c: g for c in f.columns})
        added.append(f)
        cat_cols += new_cats
    if added:
        both = pd.concat([both] + added, axis=1)
    X_new = both.iloc[:n].reset_index(drop=True)
    X_te_new = both.iloc[n:].reset_index(drop=True)
    if return_groups:
        return X_new, X_te_new, cat_cols, col_group
    return X_new, X_te_new, cat_cols


def _shuffled(df, c, rng):
    """컬럼 c의 값만 행끼리 섞은 복사본. dtype(범주형 포함)은 그대로다."""
    out = df.copy()
    out[c] = df[c].take(rng.permutation(len(df))).set_axis(df.index)
    return out


def feature_sources(both, cat_cols, groups, te=False):
    """{열 이름: 그 열을 만드는 데 쓰인 원본 컬럼 목록}. config의 source_cols(원본 컬럼 묶음만 보는 멤버)가 쓴다.

    both: train 행 뒤에 test 행을 붙인 원본 피처 (add_features가 받는 것과 같다).
    이름을 해석하지 않고 잰다 — 원본 컬럼 하나의 값을 행끼리 섞은 뒤 그룹을 다시 계산해, 값이 달라진 열이 그 컬럼에서 나온 열이다.
    _cached를 쓰는 그룹(모델·군집 기반)은 저장된 값을 돌려줘 섞어도 달라지지 않으므로 재지 않고 원본 24개 전부로 적는다.
    어떤 컬럼을 섞어도 달라지지 않는 열(난수 열)은 빈 목록이다.
    그룹별 결과를 data/processed/fe_sources_v1.json에 저장하고 다시 쓴다. 그룹의 정의를 바꾸면 그 파일을 지운다.
    te=True면 target encoding 열(te_*)의 출처도 더한다 — 키를 이루는 부품의 출처 합집합이고, 부품은 5만 행 표본으로 잰다.
    """
    import contextlib
    import io
    import json

    groups = [g for g in ([groups] if isinstance(groups, str) else list(groups)) if g != "raw"]
    path = PROC / "fe_sources_v1.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rng = np.random.default_rng(0)
    base = {}
    for g in [g for g in groups if g not in saved]:
        n_calls = len(_cache_calls)
        with contextlib.redirect_stdout(io.StringIO()):
            f = GROUPS[g](both, list(cat_cols))[0]
        if len(_cache_calls) > n_calls:
            saved[g] = {c: list(RAW24) for c in f.columns}
        else:
            base[g], saved[g] = f, {c: [] for c in f.columns}
    if base:
        for i, c in enumerate(RAW24):
            shuf = _shuffled(both, c, rng)
            for g, f0 in base.items():
                with contextlib.redirect_stdout(io.StringIO()):
                    f1 = GROUPS[g](shuf, list(cat_cols))[0]
                for col in f0.columns:  # 섞은 뒤 사라진 열(데이터로 고르는 그룹)도 그 컬럼에서 나온 열이다
                    if col not in f1.columns or not f0[col].equals(f1[col]):
                        saved[g][col].append(c)
            print(f"  출처 판별 {i + 1}/{len(RAW24)}: {c}", flush=True)
        PROC.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    out = {c: [c] for c in RAW24}
    for g in groups:
        out.update(saved[g])
    if te:
        sub = both.iloc[:: max(1, len(both) // 50_000)].reset_index(drop=True)
        key_parts = _te_key_parts()
        parts = sorted({p for ps in key_parts.values() for p in ps})
        p0, part_src = _Parts(sub), {p: set() for p in parts}
        for c in RAW24:
            p1 = _Parts(_shuffled(sub, c, rng))
            for p in parts:
                if not np.array_equal(p0[p], p1[p]):
                    part_src[p].add(c)
        key_src = {k: set().union(*(part_src[p] for p in ps)) for k, ps in key_parts.items()}
        out.update({f"te_{k}": sorted(v) for k, v in key_src.items()})
        out.update({name: sorted(set().union(*(key_src[k] for k in ks))) for name, ks in TE_SUMS.items()})
        out["te_2d_max"] = out["te_2d_mean"] = sorted(set().union(*(key_src[k] for k in TE_2D)))
    return out


def select_features(imp, rule):
    """피처 중요도 표(importance.csv)에서 남길 피처 이름 목록을 고른다.

    imp 열: feature, group, gain_share(fold 평균 gain 비중), n_folds(그 피처를 한 번이라도 쓴 fold 수).
    rule 키:
    - noise_mult: 난수 열(group == "noise") gain_share 최댓값의 몇 배를 넘어야 남길지 (기본 1.0)
    - min_folds: 최소 몇 개 fold에서 쓰였어야 하는지 (기본: 전체 fold)
    - top: 위 조건을 통과한 것 중 gain 상위 몇 개까지 (기본: 제한 없음)
    - always: 조건과 무관하게 남길 그룹 (기본 [raw]). []이면 조건을 통과한 피처만 남는다
    - groups: 이 그룹의 피처만 후보로 삼는다 (기본: 전체). 예) [te] — target encoding 열만
    """
    noise = imp.loc[imp["group"] == "noise", "gain_share"]
    if noise.empty:
        raise ValueError("난수 열(noise 그룹)이 없는 중요도 표다. 기준선 없이 고를 수 없다.")
    floor = noise.max() * rule.get("noise_mult", 1.0)
    cand = imp[(imp["group"] != "noise") & (imp["gain_share"] > floor)
               & (imp["n_folds"] >= rule.get("min_folds", imp["n_folds"].max()))]
    if rule.get("groups"):
        cand = cand[cand["group"].isin(rule["groups"])]
    if rule.get("regex"):  # 이름이 이 정규식에 걸리는 피처만 후보로 삼는다. 예) "_(int|tens|lead|lead2|ndig|t1)$" — numparts 키의 인코딩 열만
        cand = cand[cand["feature"].str.contains(rule["regex"])]
    cand = cand.sort_values("gain_share", ascending=False)
    if rule.get("top"):
        cand = cand.head(rule["top"])
    always = imp.loc[imp["group"].isin(rule.get("always", ["raw"])), "feature"]
    return sorted(set(cand["feature"]) | set(always))
