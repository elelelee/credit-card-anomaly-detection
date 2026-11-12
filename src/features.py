"""파생 피처 그룹. config.yaml의 `features` 목록으로 고른다 (예: [raw, ratio, freq]).

`raw`는 원본 24개 그대로이고 항상 포함된다. 나머지 그룹은 원본 위에 열을 덧붙인다.
모든 그룹은 타깃을 보지 않는다. freq는 train+test 합집합에서 값 등장 횟수를 센다.
"""
from itertools import combinations

import numpy as np
import pandas as pd

BOOL_COLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
             "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
FREQ_COLS = ["amount_usd", "account_balance_usd", "distance_from_home_km", "hours_since_last_txn",
             "velocity_score", "merchant_risk_score"]
# 소수 자릿수 (EDA.md `소수 자릿수`). 컬럼 → 자리 이름과 10의 지수(1: 소수 첫째 자리, -1: 십의 자리)
DIGIT_COLS = {"hours_since_last_txn": ("dec1", 1), "amount_usd": ("dec1", 1),
              "distance_from_home_km": ("dec1", 1), "account_balance_usd": ("tens", -1)}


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


GROUPS = {"ratio": _ratio, "freq": _freq, "catcombo": _catcombo, "digit": _digit}


def add_features(X, X_te, cat_cols, groups):
    """train/test에 같은 방식으로 그룹 피처를 붙인다. (X, X_te, cat_cols)를 돌려준다."""
    groups = [groups] if isinstance(groups, str) else list(groups)
    unknown = set(groups) - set(GROUPS) - {"raw"}
    if unknown:
        raise ValueError(f"알 수 없는 피처 그룹: {sorted(unknown)}")
    n = len(X)
    both = pd.concat([X, X_te], ignore_index=True)
    cat_cols = list(cat_cols)
    added = []
    for g in groups:
        if g == "raw":
            continue
        f, new_cats = GROUPS[g](both, cat_cols if g != "catcombo" else list(cat_cols))
        added.append(f)
        cat_cols += new_cats
    if added:
        both = pd.concat([both] + added, axis=1)
    X_new = both.iloc[:n].reset_index(drop=True)
    X_te_new = both.iloc[n:].reset_index(drop=True)
    return X_new, X_te_new, cat_cols
