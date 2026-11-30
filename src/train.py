"""config.yaml 하나로 folds.csv 기준 k-fold 학습을 돌린다. 모델 종류의 차이는 config에만 둔다.

실행: uv run python src/train.py exp/<exp_id>/config.yaml
산출물: exp/<exp_id>/{oof.npy, pred.npy, metrics.json, curves.npz, curves.png}, sub/<exp_id>.csv
curves.png는 대표 seed의 fold별 학습 곡선(검증·학습 AUC, logloss)이다. 곡선 기록은 학습 결과를 바꾸지 않는다.

seeds가 여러 개면 첫 seed의 결과가 대표값(oof.npy, pred.npy, OOF AUC)이고
나머지는 변동폭 측정용으로 metrics.json의 seed별 OOF AUC에만 남긴다.
seed_avg: true면 대표값이 모든 seed의 확률 평균이다 (예측 잡음을 줄인 스태킹 멤버용).
save_seeds: true면 seed마다의 OOF·test 예측을 exp/<exp_id>/seed<s>/{oof.npy, pred.npy}에 따로 남긴다
(seed 몇 개를 평균해야 하는지 같은 질문을 재학습 없이 재기 위한 것. 하위 디렉토리는 멤버로도 쓸 수 있다).
fold_cache: true면 끝난 fold의 예측·곡선을 exp/<exp_id>/fold_cache/seed<s>_fold<k>.pkl에 남겨, 중단 뒤 다시 돌리면
남은 fold만 학습한다. 결과(oof·pred·metrics)는 끊지 않고 돌린 것과 같다. config가 바뀌었으면 멈추고, 실험이 끝나면 지운다.

피처 관련 config 키:
- features: 타깃을 보지 않는 피처 그룹 목록 (src/features.py GROUPS)
- target_enc: {smooth: 30} — fold 안에서 다시 계산하는 target encoding을 붙인다 (src/target_enc.py)
  target_enc.method: glmm — 수준별 사기율을 고정 평활(mest, 기본) 대신 키마다 분산을 추정하는 무작위 절편 로지스틱으로 구한다
  target_enc.joint: {sweeps: 8} — 주효과 키 49개를 한 모형에 넣은 가산 혼합 모형의 부분 효과 열 gj_*를 더 붙인다
  target_enc.screen: {base: <exp_id>, top: 300} — 후보 키 수만 개 중 base 실험의 OOF 잔차를 설명하는 키를 fold마다 골라 더 붙인다
  (src/key_screen.py)
- feature_keep: {from: exp/<exp_id>/importance.csv, ...} — 그 중요도 표에서 고른 피처만 쓴다 (src/features.py select_features)
  feature_keep.also: [{from: ..., groups: [...]}] — 다른 실험의 중요도 표에서 같은 규칙으로 고른 열을 더한다
- source_cols: [원본 컬럼 이름, ...] — 이 컬럼 묶음과, 이 묶음에서만 만들어진 파생·target encoding 열만 쓴다.
  열마다 어느 원본 컬럼에서 나왔는지는 이름이 아니라 컬럼을 섞어 보고 잰다 (src/features.py feature_sources).
  묶음 밖 컬럼이 하나라도 섞인 열은 빠진다. feature_keep과 함께 쓰면 둘 다 통과한 열만 남는다
GBDT는 fold 평균 피처 중요도(gain)를 importance.csv로 남기고, 그룹별 비중을 metrics.json에 적는다.

학습 행 config 키:
- train_rows: orig — 원본 데이터 행만 학습한다 (data: train+orig와 함께)
- train_rows: {ref: <exp_id>, top: q} — 기준 실험 OOF 상위 q 구간의 행만 학습하고, 출력은 구간 안 순서만 바꾼 기준 예측 (run_seed)
  train_rows.apply: q2 — 순서를 바꾸는 구간만 더 좁은 상위 q2로 (학습은 상위 q)
- pseudo_test_fold: k — 진단용. fold k를 통째로 떼어 test 자리에 두고 나머지 4개 fold만으로 4-fold 학습한다.
  oof.npy는 나머지 fold 행(folds.csv 순서)의 OOF, pred.npy는 fold k 행의 예측(안쪽 fold 모델 평균 — 실제 test와 같은 조건)이다.
  fold k의 라벨은 학습·target encoding·멈춤 시점 어디에도 쓰이지 않는다. 라벨을 보지 않는 피처는 전체 행으로 만든다
- es_holdout: f — nested 멈춤 시점. fold마다 학습 행에서 사기 비율을 맞춰 f만큼 떼어 early stopping·best epoch를 그 행으로만 정한다.
  점수를 매기는 fold는 학습에도 멈춤 시점에도 쓰지 않고 예측에만 쓴다. 0이면 그 fold로 멈춘다 — OOF가 조금 낙관적이다.
  2026-11-17부터 nested가 규칙이다: 검증 셋으로 멈춤 시점을 고르는 모델(VALID_SELECT)은 이 키를 반드시 적는다.
  새 실험은 0.1, 기록된 이전 실험을 그대로 재현할 때만 0. 검증 셋을 고르는 데 쓰지 않는 모델은 이 키를 무시하고 학습 행을 다 쓴다
- fixed_fit: true — 검증 셋으로 아무것도 고르지 않는 설정(RealMLP use_early_stopping·use_best_epoch 둘 다 false, nn fixed_epochs)에
  적는다. 종류가 VALID_SELECT여도 holdout을 떼지 않는다(떼면 학습 행만 준다): fold 학습은 학습 fold 전체, test_refit은 train 전체.
  검증 자리에는 학습 행 일부를 둔다(라이브러리가 검증 셋을 요구해서이고 기록용일 뿐이다) — 점수를 매기는 fold는 예측에만 쓴다.
  es_holdout은 적지 않는다. 고정한 epoch 수는 미리 정한 값이어야 하고 바깥 OOF로 비교해 고르지 않는다 (2026-11-26, 사용자 결정)
- refit: true — es_holdout과 함께(xgb·lgbm). holdout으로 정한 반복 수를 ÷(1−es_holdout)로 늘려 학습 fold 전체로 멈춤 없이
  다시 학습하고, 그 모델로 fold k와 test를 예측한다. 멈춤 시점은 여전히 학습 fold 안에서만 정하므로 nested이고, 학습 행은 줄지 않는다.
  곡선·반복 수·holdout AUC는 holdout 학습의 것이다
"""
import contextlib
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

# 결정적 GPU 연산(2026-11-29 사용자 결정 "켜기만"): 같은 seed로 두 번 학습한 MLP의 예측이 최대 0.099까지 달랐다 — 범주 임베딩 기울기 합 등
# 더하는 순서가 실행마다 바뀌는 연산 때문이다. cuBLAS 작업 공간 설정은 CUDA가 처음 초기화되기 전에 있어야 해서 import 전에 둔다.
# 켜는 것은 set_deterministic(main·열 선택 스크립트가 부른다). config deterministic: false면 끈다
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curves  # noqa: E402
from data import ROOT, load_features, load_folds, load_stack_features, load_test_ids  # noqa: E402
from features import add_features, select_features  # noqa: E402
from metric import competition_metric  # noqa: E402


def selects_on_valid(mcfg):
    """검증 셋으로 멈춤 시점·best epoch를 고르는 설정인가. 종류가 VALID_SELECT여도 고정 epoch·마지막 epoch 설정은 고르는 것이 없다."""
    kind, p = mcfg["type"], mcfg.get("params") or {}
    if kind not in VALID_SELECT:
        return False
    if kind == "realmlp" and p.get("use_best_epoch") is False and p.get("use_early_stopping") is False:
        return False
    if kind == "nn" and p.get("fixed_epochs"):
        return False
    return True


FIXED_VA_ROWS = 20000  # fixed_fit: 검증 자리에 두는 학습 행 수(기록용)


def _fill_num_nan(frames, cat_cols):
    """pytabkit 신경망은 수치 열의 NaN을 받지 않는다. 학습 fold(frames[0]) 중앙값으로 채운다. NaN이 없으면 그대로 돌려준다."""
    num = [c for c in frames[0].columns if c not in cat_cols]
    if not any(f[num].isna().to_numpy().any() for f in frames):
        return frames
    med = frames[0][num].median()
    out = []
    for f in frames:
        f = f.copy()
        f[num] = f[num].fillna(med)
        out.append(f)
    return out


# 검증 셋(X_va)으로 멈춤 시점·best epoch를 고르는 모델 종류. 이 모델들은 config에 es_holdout을 반드시 적는다(main).
# ae는 라벨 없이 재구성 오차로 멈춰 검증 라벨을 보지 않으므로 넣지 않는다
VALID_SELECT = {"lgbm", "xgb", "xgb_rank", "cat", "nn", "realmlp", "tabr", "pytabkit", "hgb", "xrfm", "gnn"}


def glm_start(gcfg, X_tr, y_tr, others):
    """GLM 시작 부스팅의 시작점: 학습 행으로 맞춘 로지스틱 회귀의 logit. 반환 (학습 행 logit, [others 각각의 logit]).

    입력: target encoding 열(te_*) 중 값이 (0, 1) 안인 수준별 사기율은 logit으로, 그 밖의 te_* 열(logit 합 등)은 그대로,
    원본 수치 13개는 학습 행 분위수로 정규분포에 맞춘 값, bool 6개. 모두 학습 행 기준으로 표준화한다.
    학습 행의 target encoding은 이미 자기 안쪽 fold를 뺀 값이라, 학습 행 logit을 in-sample로 써도 자기 라벨은 회귀 계수
    몇백 개를 통해서만 들어간다(공개 노트북 davutkursun·sameershaikh27과 같은 방식). gcfg: {C: 역규제 강도(기본 0.5)}
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import QuantileTransformer, StandardScaler

    from features import BOOL_COLS, CONT, INT_COLS

    te_cols = [c for c in X_tr.columns if c.startswith("te_")]
    rate = [c for c in te_cols if X_tr[c].min() > 0 and X_tr[c].max() < 1]
    lin = [c for c in te_cols if c not in rate]
    num = [c for c in CONT + INT_COLS if c in X_tr.columns]
    flags = [c for c in BOOL_COLS if c in X_tr.columns]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=0)
    qt.fit(X_tr[num].to_numpy(np.float64))

    def design(X):
        p = np.clip(X[rate].to_numpy(np.float64), 1e-6, 1 - 1e-6)
        return np.hstack([np.log(p / (1 - p)), X[lin].to_numpy(np.float64), qt.transform(X[num].to_numpy(np.float64)),
                          X[flags].to_numpy(np.float64)])

    D = design(X_tr)
    sc = StandardScaler().fit(D)
    lr = LogisticRegression(C=float(gcfg.get("C", 0.5)), solver="newton-cholesky", max_iter=200)
    lr.fit(np.nan_to_num(sc.transform(D)), y_tr)
    del D

    def margin(X):
        return lr.decision_function(np.nan_to_num(sc.transform(design(X))))

    print(f"    GLM 시작점: 사기율 logit {len(rate)} · 그 밖의 te {len(lin)} · 수치 {len(num)} · bool {len(flags)}", flush=True)
    return margin(X_tr), [margin(X) for X in others]


def fit_predict(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols, out=None):
    """모델 1개를 학습하고 (valid 예측, test 예측, 사용한 트리 수, 학습 곡선)을 돌려준다.

    early stopping은 넘겨받은 검증 셋(X_va)으로만 판단하고, 기준 지표는 config의 early_stopping_metric(auc 기본 | logloss)이다.
    es_holdout이면 run_seed가 X_va 자리에 학습 fold 안 holdout을 넘기므로 점수를 매기는 fold는 여기 오지 않는다.
    학습셋 곡선은 기록용이고 멈추는 데 쓰지 않는다.
    out에 dict를 넘기면 GBDT는 out["gain"]에 {피처: 그 피처로 나눈 분할들의 gain 합}을 담는다.
    """
    kind = cfg["type"]
    params = dict(cfg.get("params", {}))
    es = cfg.get("early_stopping_rounds")
    es_metric = cfg.get("early_stopping_metric", "auc")
    if es_metric not in ("auc", "logloss", "recon"):  # recon: 오토인코더의 검증 fold 재구성 오차 (라벨 미사용)
        # hgb는 sklearn scoring='loss'로 멈추므로 config에 early_stopping_metric: logloss를 적는다
        raise ValueError(f"early_stopping_metric은 auc, logloss, recon 중 하나: {es_metric}")

    if kind == "lgbm":
        import lightgbm as lgb

        # glm: {C: ...} — GLM 시작 부스팅(xgb와 같은 시작점). 학습 행 GLM logit을 init_score로 두고, 예측은 트리 raw 점수 + GLM logit
        mg, pred_mg = {}, (None, None)
        if cfg.get("glm") is not None:
            m_tr, (m_va, m_te) = glm_start(cfg["glm"], X_tr, y_tr, [X_va, X_te])
            mg = dict(init_score=m_tr, eval_init_score=[m_tr, m_va])
            pred_mg = (m_va, m_te)
            if out is not None:
                out["glm_margin"] = (m_va, m_te)
        m = lgb.LGBMClassifier(**params, random_state=seed, verbose=-1)
        # 학습셋을 같은 객체로 넘기면 LightGBM이 학습셋으로 인식해 early stopping 판단에서 뺀다
        m.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], eval_names=["train", "valid"],
              # first_metric_only: 목록의 첫 지표로 멈춘다
              eval_metric="auc" if es_metric == "auc" else ["binary_logloss", "auc"],
              callbacks=[lgb.early_stopping(es, first_metric_only=True, verbose=False)] if es else [], **mg)
        if out is not None:
            out["gain"] = dict(zip(m.feature_name_, m.booster_.feature_importance("gain").tolist()))

        def lgb_proba(X, margin):
            if margin is None:
                return m.predict_proba(X)[:, 1]
            return 1 / (1 + np.exp(-(m.predict(X, raw_score=True) + margin)))

        return (lgb_proba(X_va, pred_mg[0]), lgb_proba(X_te, pred_mg[1]),
                int(m.best_iteration_) if es else int(params["n_estimators"]),
                curves.from_lgbm(m.evals_result_))

    if kind == "xgb":
        import xgboost as xgb

        # glm: {C: ...} — GLM 시작 부스팅. 학습 행으로 맞춘 로지스틱 회귀의 logit을 base_margin으로 두고 트리는 그 나머지만 배운다
        mg, pred_mg = {}, (None, None)
        if cfg.get("glm") is not None:
            m_tr, (m_va, m_te) = glm_start(cfg["glm"], X_tr, y_tr, [X_va, X_te])
            mg = dict(base_margin=m_tr, base_margin_eval_set=[m_tr, m_va])
            pred_mg = (m_va, m_te)
            if out is not None:
                out["glm_margin"] = (m_va, m_te)
        m = xgb.XGBClassifier(**params, random_state=seed, device="cuda", tree_method="hist",
                              enable_categorical=True, early_stopping_rounds=es,
                              eval_metric=["logloss", "auc"] if es_metric == "auc" else ["auc", "logloss"])
        # pos_weight: 양성 행의 손실 가중치. 학습과 검증(early stopping 기준) 모두에 같은 가중치를 둬, 멈추는 기준이
        # 학습하는 손실과 같게 한다. 예측 확률은 가중치만큼 양성 쪽으로 치우치지만 AUC와 스태킹(logit 입력)에는 영향이 없다
        pw = cfg.get("pos_weight")
        wts = {} if pw is None else dict(
            sample_weight=np.where(y_tr == 1, pw, 1.0),
            sample_weight_eval_set=[np.where(y_tr == 1, pw, 1.0), np.where(y_va == 1, pw, 1.0)])
        # XGBoost는 마지막 eval set(검증)의 마지막 지표로 early stopping한다
        m.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False, **wts, **mg)
        if out is not None:  # 한 번도 쓰이지 않은 피처는 빠져 있다
            out["gain"] = m.get_booster().get_score(importance_type="total_gain")
        return (m.predict_proba(X_va, base_margin=pred_mg[0])[:, 1], m.predict_proba(X_te, base_margin=pred_mg[1])[:, 1],
                int(m.best_iteration) + 1 if es else int(params["n_estimators"]), curves.from_xgb(m.evals_result()))

    if kind == "xgb_rank":
        # 순위 목적함수 (objective 기본 rank:pairwise): 양성·음성 쌍의 점수 차에 logistic 손실을 건다 — AUC의 대리 손실이다.
        # logloss는 행마다 확률을 맞추지만 이 손실은 순서가 뒤집힌 쌍에만 기울기가 커서, 높은 점수의 음성·낮은 점수의 양성에 집중한다.
        # 학습 fold 전체를 query 하나로 둔다. 점수는 확률이 아니므로 early stopping은 검증 AUC로만 하고,
        # 확률은 linear.py처럼 학습 fold 표본 1차원 LR로 바꾼다(순위 불변)
        import xgboost as xgb
        from anomaly import _calibrate

        if es_metric != "auc":
            raise ValueError("xgb_rank는 early_stopping_metric auc만 지원한다 (점수가 확률이 아니다)")
        params.setdefault("objective", "rank:pairwise")

        def auc(y_true, score):  # XGBoost의 순위용 'auc'는 이 대회 AUC와 다른 값을 낸다(합성 데이터에서 0.52 대 0.71) → 직접 계산
            return competition_metric(y_true, score)

        stop = xgb.callback.EarlyStopping(rounds=es, metric_name="auc", data_name="validation_1", maximize=True,
                                          save_best=False)
        m = xgb.XGBRanker(**params, random_state=seed, device="cuda", tree_method="hist", enable_categorical=True,
                          eval_metric=auc, callbacks=[stop])
        q_tr, q_va = np.zeros(len(X_tr), dtype=np.int32), np.zeros(len(X_va), dtype=np.int32)
        # 학습셋 곡선은 표본 10만 행으로 기록한다 (매 iteration 56만 행 AUC를 피함)
        s_tr = np.random.default_rng(seed + 1).choice(len(X_tr), size=min(100_000, len(X_tr)), replace=False)
        m.fit(X_tr, y_tr, qid=q_tr, eval_set=[(X_tr.iloc[s_tr], y_tr[s_tr]), (X_va, y_va)],
              eval_qid=[np.zeros(len(s_tr), dtype=np.int32), q_va], verbose=False)
        if out is not None:
            out["gain"] = m.get_booster().get_score(importance_type="total_gain")
        n = int(m.best_iteration) + 1
        cal = np.random.default_rng(seed).choice(len(X_tr), size=min(200_000, len(X_tr)), replace=False)
        to_p = _calibrate(m.predict(X_tr.iloc[cal], iteration_range=(0, n)).astype(np.float64), y_tr[cal])
        r = m.evals_result()
        cv = {"train_auc": curves._xy(r["validation_0"]["auc"]), "valid_auc": curves._xy(r["validation_1"]["auc"])}
        return (to_p(m.predict(X_va, iteration_range=(0, n)).astype(np.float64)),
                to_p(m.predict(X_te, iteration_range=(0, n)).astype(np.float64)), n, cv)

    if kind == "cat":
        from catboost import CatBoostClassifier, Pool

        def pool(X, y=None, baseline=None):  # CatBoost는 범주를 문자열로 받는다
            X = X.copy()
            for c in cat_cols:
                X[c] = X[c].astype(str)
            return Pool(X, y, cat_features=cat_cols, baseline=baseline)

        # glm: {C: ...} — GLM 시작 부스팅(xgb·lgbm과 같은 시작점). 학습·멈춤 판정 Pool의 baseline에 GLM logit을 두고,
        # 예측은 트리 raw 점수(baseline 없는 Pool) + GLM logit. baseline이 시작점이므로 boost_from_average는 끈다
        m_tr = m_va = m_te = None
        if cfg.get("glm") is not None:
            m_tr, (m_va, m_te) = glm_start(cfg["glm"], X_tr, y_tr, [X_va, X_te])
            params["boost_from_average"] = False
            if out is not None:
                out["glm_margin"] = (m_va, m_te)
        # AUC 기준: metric_period 5는 GPU에서 AUC를 쓸 때의 기본값과 같다(AUC는 매 iteration, Logloss는 5마다 기록).
        # logloss 기준: 멈출 지점을 매 iteration 판단하도록 metric_period 1
        if es_metric == "auc":
            cat_metrics = dict(eval_metric="AUC", custom_metric=["Logloss"], metric_period=5)
        else:
            cat_metrics = dict(eval_metric="Logloss", custom_metric=["AUC"], metric_period=1)
        # 멈춤 없음(전체 train refit 등, early_stopping_rounds None)이면 iterations를 다 쓰고 eval set으로 best를 고르지 않는다
        od = dict(od_type="Iter", od_wait=es, use_best_model=True) if es else dict(use_best_model=False)
        m = CatBoostClassifier(**params, random_seed=seed, task_type="GPU", **cat_metrics, **od, verbose=0)
        m.fit(pool(X_tr, y_tr, m_tr), eval_set=pool(X_va, y_va, m_va))

        def cat_proba(X, margin):
            if margin is None:
                return m.predict_proba(pool(X))[:, 1]
            return 1 / (1 + np.exp(-(m.predict(pool(X), prediction_type="RawFormulaVal") + margin)))

        return (cat_proba(X_va, m_va), cat_proba(X_te, m_te), int(m.best_iteration_) + 1,
                curves.from_cat(m.get_evals_result(), period=cat_metrics["metric_period"]))

    if kind == "nn":
        from nn import fit_predict_nn

        # glm: {C: ...} — GLM 시작 신경망(xgb·lgbm·cat과 같은 시작점). 학습 행 GLM logit을 출력 logit에 더해 학습하고,
        # 예측도 신경망 출력 + GLM logit의 시그모이드다. 마지막 층을 0으로 두어 첫 예측이 GLM 단독과 같다(src/nn.py, mlp·tabm)
        margins = None
        if cfg.get("glm") is not None:
            m_tr, (m_va, m_te) = glm_start(cfg["glm"], X_tr, y_tr, [X_va, X_te])
            margins = (m_tr, m_va, m_te)
            if out is not None:
                out["glm_margin"] = (m_va, m_te)
            if cfg.get("params", {}).get("arch") == "mnca":
                # mnca의 예측은 이웃 라벨의 가중 평균이라 logit offset 자리가 없다. pytabkit 모델(realmlp·tabr)과 같이
                # 학습 행 GLM logit을 입력 열 glm_logit 하나로 더한다 (학습 행 값은 in-sample)
                X_tr, X_va, X_te = (X.assign(glm_logit=m.astype(np.float32))
                                    for X, m in zip((X_tr, X_va, X_te), margins))
                margins = None
        return fit_predict_nn(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols, margins=margins,
                              out=out if (out is not None and out.get("want_predictor")) else None)

    if kind == "gnn":  # 그래프 신경망(src/gnn.py). 노드가 train+test 전체 행이라 run_seed가 행 번호를 out["rows"]로 넘긴다
        from gnn import fit_predict_gnn

        if out is None or "rows" not in out:
            raise ValueError("gnn은 es_holdout과 함께 run_seed의 nested 분할로만 부른다")
        return fit_predict_gnn(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols, out["rows"])

    if kind == "knn":
        from knn import fit_predict_knn

        return fit_predict_knn(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols)

    if kind in ("iforest", "ae"):  # 이상 탐지 멤버 (src/anomaly.py)
        from anomaly import fit_predict_ae, fit_predict_iforest

        f = fit_predict_iforest if kind == "iforest" else fit_predict_ae
        return f(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols)

    if kind == "lr":
        # 02-linear: 고유값이 많은 수치 열은 학습 fold 분위수로 구간화해 원핫, 나머지(범주·bool·저카디널리티 정수)는
        # 값 그대로 원핫. 구간 경계는 학습 fold에서만 정하므로 검증 fold 정보가 들어가지 않는다
        from scipy import sparse
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder

        max_u = cfg.get("onehot_max_unique", 30)
        num = [c for c in X_tr.columns if c not in cat_cols and X_tr[c].nunique() > max_u]
        disc = [c for c in X_tr.columns if c not in num]
        # 구간화는 결측을 받지 않는다. 파생 피처의 결측은 학습 fold 중앙값 구간에 넣는다 (원본 24개는 결측이 없다)
        med = X_tr[num].median()
        kb = KBinsDiscretizer(n_bins=cfg.get("n_bins", 20), encode="onehot", strategy="quantile",
                              subsample=None).fit(X_tr[num].fillna(med))
        oh = OneHotEncoder(handle_unknown="ignore").fit(X_tr[disc].astype(str))

        def enc(X):
            return sparse.hstack([kb.transform(X[num].fillna(med)), oh.transform(X[disc].astype(str))]).tocsr()

        m = LogisticRegression(**params, random_state=seed).fit(enc(X_tr), y_tr)
        return m.predict_proba(enc(X_va))[:, 1], m.predict_proba(enc(X_te))[:, 1], int(m.n_iter_[0]), None

    if kind == "realmlp":
        # RealMLP-TD (pytabkit, Holzmüller et al. 2024): 표 데이터용 기본값을 맞춘 MLP. 전처리(robust 스케일·smooth clipping),
        # 수치 열 PBLD 임베딩, 학습률 스케줄, label smoothing이 라이브러리 기본값에 들어 있다.
        # 검증 fold로 best epoch를 고른다(val_metric_name, 기본 cross_entropy — GBDT의 logloss early stopping과 같은 기준).
        # epoch별 곡선은 라이브러리가 내지 않아 기록하지 않는다
        from pytabkit import RealMLP_TD_Classifier

        def str_cols(X):  # target encoding 열 이름이 np.str_라 sklearn이 이름 형식이 섞였다고 거부한다
            return X.set_axis([str(c) for c in X.columns], axis=1)

        params.setdefault("val_metric_name", "cross_entropy")
        # use_best_epoch: false — 검증 셋으로 best epoch를 고르지 않고 마지막 epoch를 쓴다(공개 megayak RealMLP의 4 epoch판처럼).
        # pytabkit 생성자는 이 키를 받지 않고 get_config()의 사전에서만 읽으므로, 그 사전에 더하는 하위 클래스로 넘긴다.
        # 검증 셋은 epoch별 기록에만 쓰인다. es_holdout은 그대로 적는다(학습 행 90%, 점수를 매기는 fold는 넘기지 않는다)
        cfg_extra = {k: params.pop(k) for k in ("use_best_epoch",) if k in params}
        Cls = RealMLP_TD_Classifier
        if cfg_extra:
            class Cls(RealMLP_TD_Classifier):
                def get_config(self):
                    return {**super().get_config(), **cfg_extra}
        if cfg.get("glm") is not None:
            # glm: {C: ...} — pytabkit에는 출력 offset이 없어, GLM 시작 대신 학습 행 GLM logit을 입력 열(glm_logit) 하나로 더한다.
            # 학습 행 값은 in-sample이다(GLM 시작 부스팅의 시작점과 같은 값)
            m_tr, (m_va, m_te) = glm_start(cfg["glm"], X_tr, y_tr, [X_va, X_te])
            X_tr, X_va, X_te = (X.assign(glm_logit=m.astype(np.float32))
                                for X, m in zip((X_tr, X_va, X_te), (m_tr, m_va, m_te)))
            if out is not None:
                out["glm_margin"] = (m_va, m_te)
        X_tr, X_va, X_te = _fill_num_nan([X_tr, X_va, X_te], cat_cols)
        m = Cls(**params, random_state=seed, device="cuda", verbosity=0)
        m.fit(str_cols(X_tr), y_tr, X_val=str_cols(X_va), y_val=y_va, cat_col_names=[str(c) for c in cat_cols])
        stop = m.fit_params_["stop_epoch"][params["val_metric_name"]]
        if out is not None and out.get("want_predictor"):  # 다른 행 예측(src/col_select_ablate.py). NaN은 학습 행 중앙값으로
            if cfg.get("glm") is not None:
                raise ValueError("predictor는 glm 입력 열을 지원하지 않는다")
            med = X_tr[[c for c in X_tr.columns if c not in cat_cols]].median()
            out["predictor"] = lambda X: m.predict_proba(str_cols(X.fillna(med)))[:, 1]
        return (m.predict_proba(str_cols(X_va))[:, 1], m.predict_proba(str_cols(X_te))[:, 1], int(stop), None)

    if kind == "tabr":
        # TabR (pytabkit, Gorishniy et al. 2024): 행을 부호화한 뒤 학습 행 중 가까운 context_size개 이웃의 표현·라벨을 주의로 섞어
        # 예측하는 검색형 신경망. cls: RealTabR_D_Classifier(RealMLP식 전처리·PBLD 임베딩) | TabR_S_D_Classifier.
        # 이웃 검색은 faiss 대신 torch 정확 L2(src/faiss_torch.py — Windows에 GPU faiss가 없다). 학습 행 전체가 후보이고, 검증·test
        # 행의 이웃도 학습 행에서만 찾는다. 검증 셋(holdout) logloss로 멈추고 best epoch 체크포인트로 되돌린다(val_metric_name
        # cross_entropy). epoch별 곡선은 라이브러리가 기록하지 않아 남기지 않는다
        import functools
        import tempfile

        import faiss_torch
        faiss_torch.install()
        import pytabkit
        from pytabkit.models.alg_interfaces import tabr_interface
        from sklearn.impute import SimpleImputer

        # pytabkit은 범주 열의 결측 표시(0)를 SimpleImputer(fill_value=nan)로 NaN으로 되돌린다. 지금 sklearn은 통계값이 NaN인 열을
        # 빈 열로 보고 전부 지워 OrdinalEncoder가 0열을 받는다 — 열을 남기게 한다(값은 같다: 0 → NaN, 나머지 그대로)
        tabr_interface.SimpleImputer = functools.partial(SimpleImputer, keep_empty_features=True)
        # 이웃 고정판(freeze_contexts_after_n_epochs)만 DataLoader worker를 띄우는데, Windows spawn은 함수 안에서 정의한 Dataset을
        # pickle하지 못한다. 고정하지 않는 판처럼 worker 0으로 (항목이 행 번호뿐이라 속도 차이가 없고, 순서는 main의 sampler가 정한다)
        from pytabkit.models.nn_models import tabr_context_freeze
        from torch.utils.data import DataLoader
        tcf = tabr_context_freeze.TabrLightningContextFreeze
        tcf.train_dataloader = lambda self: DataLoader(self.dataset, batch_size=self.C["batch_size"], shuffle=True,
                                                       num_workers=0)
        tcf.val_dataloader = lambda self: DataLoader(self.val_dataset, batch_size=self.C["eval_batch_size"],
                                                     shuffle=False, num_workers=0)

        def str_cols(X):
            return X.set_axis([str(c) for c in X.columns], axis=1)

        params.setdefault("val_metric_name", "cross_entropy")
        if params["val_metric_name"] != "cross_entropy":
            raise ValueError("tabr은 val_metric_name cross_entropy만 쓴다 (GBDT의 logloss 멈춤과 같은 기준)")
        if cfg.get("glm") is not None:  # realmlp와 같은 방식: 학습 행 GLM logit을 입력 열 glm_logit으로
            m_tr, (m_va, m_te) = glm_start(cfg["glm"], X_tr, y_tr, [X_va, X_te])
            X_tr, X_va, X_te = (X.assign(glm_logit=m.astype(np.float32))
                                for X, m in zip((X_tr, X_va, X_te), (m_tr, m_va, m_te)))
            if out is not None:
                out["glm_margin"] = (m_va, m_te)
        X_tr, X_va, X_te = _fill_num_nan([X_tr, X_va, X_te], cat_cols)
        ckpt = tempfile.mkdtemp(prefix="tabr_")
        try:
            m = getattr(pytabkit, cfg.get("cls", "RealTabR_D_Classifier"))(**params, random_state=seed, device="cuda",
                                                                            verbosity=0, tmp_folder=ckpt)
            m.fit(str_cols(X_tr), y_tr, X_val=str_cols(X_va), y_val=y_va, cat_col_names=[str(c) for c in cat_cols])
            sub = m.alg_interface_.sub_split_interfaces[0]
            best = Path(sub.trainer.checkpoint_callback.best_model_path).name  # epoch=<k>-step=<s>.ckpt
            stop = int(best.split("epoch=")[1].split("-")[0]) + 1 if "epoch=" in best else 0
            p_va, p_te = m.predict_proba(str_cols(X_va))[:, 1], m.predict_proba(str_cols(X_te))[:, 1]
        finally:
            shutil.rmtree(ckpt, ignore_errors=True)
        return p_va, p_te, stop, None

    if kind == "pytabkit":
        # pytabkit의 skorch 기반 신경망 (cls: Resnet_RTDL_D_Classifier | MLP_PLR_D_Classifier — Gorishniy et al.의 ResNet,
        # 주기 임베딩 PLR을 단 MLP). 검증 fold logloss로 멈추고 best epoch 가중치로 되돌린다(val_metric_name cross_entropy).
        # 라이브러리가 epoch별 AUC를 기록하지 않으므로 검증 AUC 콜백을 끼워 곡선을 남긴다(학습에는 영향 없음).
        # 체크포인트는 기본값이 작업 디렉토리(./rtdl_checkpoints)라 임시 폴더로 돌리고 지운다
        import tempfile

        import pytabkit
        from pytabkit.models.nn_models import rtdl_resnet
        from skorch.callbacks import EpochScoring

        def str_cols(X):
            return X.set_axis([str(c) for c in X.columns], axis=1)

        def valid_auc(net, X, y):
            return competition_metric(np.asarray(y), net.predict_proba(X)[:, 1])

        # 모델별 생성 함수는 공용 함수의 partial이라, 인터페이스가 호출 시점에 가져오는 이 두 이름을 감싼다
        names = ("create_resnet_classifier_skorch", "create_mlp_classifier_skorch")
        made = {n: getattr(rtdl_resnet, n) for n in names}

        def with_auc(make):
            def f(**kw):
                net = make(**kw)
                net.callbacks.append(("valid_auc", EpochScoring(valid_auc, name="valid_auc", lower_is_better=False)))
                return net
            return f

        if es_metric != "logloss":  # 곡선 제목·기록이 실제 기준과 어긋나지 않게 config에 logloss를 적게 한다
            raise ValueError("pytabkit은 early_stopping_metric logloss만 지원한다 (val_metric_name cross_entropy)")
        params.setdefault("val_metric_name", "cross_entropy")
        if cfg.get("glm") is not None:  # realmlp·tabr와 같은 방식: 학습 행 GLM logit을 입력 열 glm_logit으로
            m_tr, (m_va, m_te) = glm_start(cfg["glm"], X_tr, y_tr, [X_va, X_te])
            X_tr, X_va, X_te = (X.assign(glm_logit=m.astype(np.float32))
                                for X, m in zip((X_tr, X_va, X_te), (m_tr, m_va, m_te)))
            if out is not None:
                out["glm_margin"] = (m_va, m_te)
        X_tr, X_va, X_te = _fill_num_nan([X_tr, X_va, X_te], cat_cols)
        ckpt = tempfile.mkdtemp(prefix="rtdl_")
        for n in names:
            setattr(rtdl_resnet, n, with_auc(made[n]))
        try:
            m = getattr(pytabkit, cfg["cls"])(**params, random_state=seed, device="cuda", verbosity=0, tmp_folder=ckpt)
            m.fit(str_cols(X_tr), y_tr, X_val=str_cols(X_va), y_val=y_va, cat_col_names=[str(c) for c in cat_cols])
        finally:
            for n in names:
                setattr(rtdl_resnet, n, made[n])
            shutil.rmtree(ckpt, ignore_errors=True)
        h = m.alg_interface_.sub_split_interfaces[0].model.history
        vl = np.asarray(h[:, "valid_loss"], dtype=np.float64)
        cv = {"valid_auc": curves._xy(h[:, "valid_auc"]), "valid_logloss": curves._xy(vl),
              "train_logloss": curves._xy(h[:, "train_loss"])}  # 학습 손실은 dropout이 켜진 상태의 배치 평균
        if out is not None and out.get("want_predictor"):  # 다른 행 예측(src/col_select_ablate.py). NaN은 학습 행 중앙값으로
            if cfg.get("glm") is not None:
                raise ValueError("predictor는 glm 입력 열을 지원하지 않는다")
            med = X_tr[[c for c in X_tr.columns if c not in cat_cols]].median()
            out["predictor"] = lambda X: m.predict_proba(str_cols(X.fillna(med)))[:, 1]
        return (m.predict_proba(str_cols(X_va))[:, 1], m.predict_proba(str_cols(X_te))[:, 1],
                int(np.argmin(vl)) + 1, cv)

    if kind == "xrfm":
        # xRFM (pytabkit XRFM_D, Beaglehole et al. 2025): 행을 잎(max_leaf_samples 이하)으로 나누고 잎마다 Recursive Feature
        # Machine — 커널 회귀를 풀고, 그 해의 기울기 외적 평균(AGOP)으로 커널의 거리 척도를 다시 배우는 과정을 반복한다.
        # 트리(축 정렬 분할)·신경망(경사 하강)과 달리 닫힌 해의 커널 기계다. 커널 행렬이 잎 행 수의 제곱이라 VRAM이 잎 크기를 정한다.
        # 검증 셋으로 반복 횟수(잎마다 best_iter)와 분할 온도를 고르므로 VALID_SELECT다. 곡선은 내지 않는다
        from pytabkit import XRFM_D_Classifier

        def str_cols(X):
            return X.set_axis([str(c) for c in X.columns], axis=1)

        def predict(X, step=20000):
            # 예측은 (행 수 × 잎 수) 가중치 행렬을 GPU에 만든다. 잎이 수백 개면 수십만 행을 한 번에 넣을 수 없어 나눠 넣는다
            X = str_cols(X)
            return np.concatenate([m.predict_proba(X.iloc[i:i + step])[:, 1] for i in range(0, len(X), step)])

        params.setdefault("val_metric_name", "cross_entropy")
        X_tr, X_va, X_te = _fill_num_nan([X_tr, X_va, X_te], cat_cols)
        m = XRFM_D_Classifier(**params, random_state=seed, device="cuda", verbosity=0)
        # pytabkit이 잎마다 진행 상황을 찍도록 고정해 두어(verbose=True) 로그가 수만 줄이 된다. 학습 중 출력만 버린다
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
            m.fit(str_cols(X_tr), y_tr, X_val=str_cols(X_va), y_val=y_va, cat_col_names=[str(c) for c in cat_cols])
        return predict(X_va), predict(X_te), 0, None

    if kind == "tabicl":
        # TabICL (Qu et al., 사전학습 테이블 모델): 가중치를 학습하지 않고, 라벨 붙은 학습 행을 문맥으로 넣어 한 번의 순전파로
        # 새 행의 확률을 낸다. 합성 표 수백만 개로 미리 학습한 "표를 읽는 법"이 전부라 GBDT·신경망과 만드는 방식이 다르다.
        # 문맥이 20만 행이면 8GB VRAM·15GB RAM을 넘어, 사기 행 전부 + 정상 행 ctx_neg개로 줄이고 n_bags번 다시 뽑아
        # logit을 평균한다. 사기 행을 전부 넣어 부푼 확률은 logit에서 표본 비율의 로그를 빼 원래 척도로 되돌린다(순위 불변).
        # 검증 셋으로 고르는 것이 없어 VALID_SELECT가 아니다
        from tabicl import TabICLClassifier

        ctx_neg, n_bags = int(params.pop("ctx_neg", 20000)), int(params.pop("n_bags", 4))
        rng = np.random.default_rng(seed)
        pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
        shift = np.log(len(neg) / min(ctx_neg, len(neg)))  # 정상 행을 줄인 만큼 odds가 커진다

        def logit(m, X, step=35000):
            p = np.concatenate([m.predict_proba(X.iloc[i:i + step])[:, 1] for i in range(0, len(X), step)])
            p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
            return np.log(p / (1 - p)) - shift

        z_va, z_te = np.zeros(len(X_va)), np.zeros(len(X_te))
        for b in range(n_bags):
            idx = np.r_[pos, rng.choice(neg, min(ctx_neg, len(neg)), replace=False)]
            m = TabICLClassifier(**params, device="cuda", random_state=seed + b, verbose=False)
            m.fit(X_tr.iloc[idx], y_tr[idx])
            z_va += logit(m, X_va) / n_bags
            z_te += logit(m, X_te) / n_bags
            del m
        return 1 / (1 + np.exp(-z_va)), 1 / (1 + np.exp(-z_te)), 0, None

    if kind == "qda":
        # 이차 판별 분석: 클래스마다 다변량 정규분포(평균·공분산 각각)를 맞춰 베이즈 규칙으로 점수를 낸다. logit이 입력의
        # 이차식이라 모든 열 쌍의 곱 항을 한꺼번에 가진다 — 축 정렬 분할(트리)·선형(LR)·국소 평균(KNN)과 함수 꼴이 다르다.
        # 정규 가정에 가깝게 수치 열은 학습 fold 분위수로 정규 점수 변환하고, 범주는 원핫(첫 수준 제외)으로 넣는다.
        # reg_param은 클래스 공분산을 단위 행렬 쪽으로 섞는 비율. 확률이 0·1로 포화되므로 판별 점수를 학습 fold 표본
        # 1차원 LR로 확률로 바꾼다(순위 불변 — xgb_rank와 같은 방식)
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
        from sklearn.preprocessing import QuantileTransformer
        from anomaly import _calibrate

        num = [c for c in X_tr.columns if c not in cat_cols]
        med = X_tr[num].median()
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000,
                                 random_state=seed).fit(X_tr[num].fillna(med))
        levels = {c: X_tr[c].cat.categories for c in cat_cols}

        def enc(X):
            parts = [qt.transform(X[num].fillna(med))]
            for c in cat_cols:
                parts.append(pd.get_dummies(X[c].cat.set_categories(levels[c])).to_numpy(np.float64)[:, 1:])
            return np.hstack(parts)

        A = enc(X_tr)
        m = QuadraticDiscriminantAnalysis(**params).fit(A, y_tr)
        cal = np.random.default_rng(seed).choice(len(A), size=min(200_000, len(A)), replace=False)
        to_p = _calibrate(m.decision_function(A[cal]), y_tr[cal])
        del A
        return to_p(m.decision_function(enc(X_va))), to_p(m.decision_function(enc(X_te))), 0, None

    if kind in ("ridge", "lasso", "enet", "svm", "nb"):  # 02-linear: lr과 같은 구간화 입력 (src/linear.py)
        from linear import fit_predict_linear

        return fit_predict_linear(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols)

    if kind == "svm_rbf":  # RBF 커널 SVM 근사 (src/svm_rbf.py)
        from svm_rbf import fit_predict_svm_rbf

        return fit_predict_svm_rbf(cfg, seed, X_tr, y_tr, X_va, y_va, X_te, cat_cols)

    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier

        m = RandomForestClassifier(**params, random_state=seed)
        m.fit(_codes(X_tr, cat_cols), y_tr)
        return (m.predict_proba(_codes(X_va, cat_cols))[:, 1], m.predict_proba(_codes(X_te, cat_cols))[:, 1],
                len(m.estimators_), None)

    if kind == "et":
        # ExtraTrees: 분할 열 후보는 RF처럼 무작위로 고르고, 분할점도 열마다 무작위 한 점이다. 최선 분할을 찾지 않으므로
        # 여러 나무의 평균이 RF보다 매끄러운 함수가 된다. 결측은 sklearn 1.6+ 트리가 직접 받는다
        from sklearn.ensemble import ExtraTreesClassifier

        m = ExtraTreesClassifier(**params, random_state=seed).fit(_codes(X_tr, cat_cols), y_tr)
        if out is not None:  # 불순도 감소 합(fold마다 합 1). GBDT의 gain과 단위가 달라 importance.csv의 비중만 본다
            out["gain"] = dict(zip(X_tr.columns, m.feature_importances_.tolist()))
        return (m.predict_proba(_codes(X_va, cat_cols))[:, 1], m.predict_proba(_codes(X_te, cat_cols))[:, 1],
                len(m.estimators_), None)

    if kind == "hgb":
        # sklearn HistGradientBoosting: LightGBM 방식(히스토그램 분할, best-first 성장)을 sklearn이 다시 구현한 것.
        # 범주는 pandas category를 그대로 받아 수준을 기울기 순으로 정렬해 나눈다. 기본값은 열 샘플링·행 샘플링 없음.
        # 검증 fold logloss로 early stopping한다(X_val). sklearn은 멈춘 뒤 best로 되돌리지 않으므로 best iteration까지의
        # 예측을 staged로 꺼낸다 — XGBoost의 best_iteration 예측과 같은 기준이다
        from sklearn.ensemble import HistGradientBoostingClassifier

        if es_metric != "logloss":
            raise ValueError("hgb는 early_stopping_metric logloss만 지원한다 (sklearn scoring='loss')")

        def str_cols(X):  # target encoding 열 이름이 np.str_라 sklearn이 이름 형식이 섞였다고 거부한다
            return X.set_axis([str(c) for c in X.columns], axis=1)

        params = dict(params)
        cap = int(params.pop("cat_top_levels", 0))
        if cap:  # sklearn HGB는 범주 수준이 max_bins(255)를 넘는 열을 받지 않는다(382 hgb × valcat을 뺀 이유, 2026-11-29 다시 돌림).
            # 그런 열은 학습 행에서 많이 나온 cap개 수준만 남기고 나머지를 결측으로 둔다(라벨 미사용). 같은 수준 집합을 세 프레임에 쓴다
            X_tr, X_va, X_te = (X.copy() for X in (X_tr, X_va, X_te))
            for c in X_tr.columns:
                if isinstance(X_tr[c].dtype, pd.CategoricalDtype) and len(X_tr[c].cat.categories) > cap:
                    keep = list(X_tr[c].value_counts().index[:cap])  # CategoricalIndex를 그대로 주면 원래 수준이 다 남는다
                    for X in (X_tr, X_va, X_te):
                        X[c] = X[c].cat.set_categories(keep)
        m = HistGradientBoostingClassifier(**params, early_stopping=True, scoring="loss", n_iter_no_change=es,
                                           random_state=seed)
        X_va_s = str_cols(X_va)
        m.fit(str_cols(X_tr), y_tr, X_val=X_va_s, y_val=y_va)
        best = int(np.argmax(m.validation_score_))  # validation_score_[0]은 트리 0개(사전 확률). 인덱스 = 트리 수
        sub = np.random.default_rng(seed).choice(len(X_tr), size=min(100_000, len(X_tr)), replace=False)
        X_sub, y_sub = str_cols(X_tr.iloc[sub]), y_tr[sub]
        cv = {k: [] for k in ("train_auc", "valid_auc", "train_logloss", "valid_logloss")}
        p_va = None
        for i, (a, b) in enumerate(zip(m.staged_predict_proba(X_sub), m.staged_predict_proba(X_va_s)), 1):
            cv["train_auc"].append(competition_metric(y_sub, a[:, 1]))
            cv["valid_auc"].append(competition_metric(y_va, b[:, 1]))
            cv["train_logloss"].append(_logloss(y_sub, a[:, 1]))
            cv["valid_logloss"].append(_logloss(y_va, b[:, 1]))
            if i == best:
                p_va = b[:, 1]
        p_te = next(p[:, 1] for i, p in enumerate(m.staged_predict_proba(str_cols(X_te)), 1) if i == best)
        return p_va, p_te, best, {k: (np.arange(1, len(v) + 1), np.asarray(v)) for k, v in cv.items()}

    raise ValueError(f"알 수 없는 model.type: {kind}")


def _codes(X, cat_cols):
    """sklearn RF·ExtraTrees는 category를 직접 못 받으므로 정수 코드로 바꾼다(순서는 의미 없다)."""
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].cat.codes.astype(np.int8)
    return X


def _logloss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _band_rows(rows, n_train):
    """train_rows {ref, top}: 기준 실험 OOF 확률이 상위 top 비율에 드는 행. (train 마스크, test 마스크, 기준 oof, 기준 pred)."""
    ref_oof = np.load(ROOT / "exp" / rows["ref"] / "oof.npy").astype(np.float64)
    ref_pred = np.load(ROOT / "exp" / rows["ref"] / "pred.npy").astype(np.float64)
    assert len(ref_oof) == n_train, "기준 실험의 OOF 길이가 대회 train 행 수와 다르다"
    cut = float(np.quantile(ref_oof, 1 - float(rows["top"])))
    return ref_oof >= cut, ref_pred >= cut, ref_oof, ref_pred


def _reorder(ref, score, idx):
    """idx 행들이 가진 기준 확률 값 집합은 그대로 두고, 순서만 score 순으로 다시 배정한다."""
    out = ref.copy()
    out[idx[np.argsort(score[idx], kind="stable")]] = np.sort(ref[idx])
    return out


def run_seed(cfg, seed, X, y, fold, X_te, cat_cols, te=None, keep=None, info=None):
    """te: NestedTE. 있으면 fold마다 target encoding 열을 다시 계산해 붙인다. keep: 남길 열 이름 집합.

    train_rows (config, 없으면 fold 밖 행 전부):
    - orig: 원본 데이터 행(fold -1)만 학습한다. 검증·OOF는 대회 행 그대로 (data: train+orig와 함께 쓴다)
    - {ref: <exp_id>, top: q}: 기준 실험 OOF 확률 상위 q 구간의 행만 학습·검증한다(어려운 구간 전용 모델).
      출력은 기준 실험의 확률을 그대로 쓰되, 구간 안의 행들끼리만 이 모델의 점수 순으로 값을 다시 배정한다.
      구간 밖 순서와 확률 분포는 기준 실험과 같으므로 기준 대비 차이는 구간 안 순서에서만 나온다.
      학습 행을 고를 때 쓰는 기준 OOF는 다른 fold 라벨로 학습한 모델의 예측이라, 2단계 스태킹과 같은 정도의 간접 의존이 있다
      apply: q2 (q2 <= q) — 순서를 바꾸는 구간을 학습 구간보다 좁은 상위 q2로 둔다. 학습은 넓게, 적용은 좁게
    """
    rows = cfg.get("train_rows")
    if rows == "orig" and te is not None:
        raise ValueError("train_rows orig는 대회 라벨로 만든 target encoding과 함께 쓰지 않는다")
    n_folds = int(fold.max()) + 1
    oof = np.zeros(len(X), dtype=np.float64)
    pred = np.zeros(len(X_te), dtype=np.float64)
    band = None
    if isinstance(rows, dict):
        band, band_te, ref_oof, ref_pred = _band_rows(rows, int((fold >= 0).sum()))
        app, app_te = band, band_te
        if "apply" in rows:
            assert float(rows["apply"]) <= float(rows["top"]), "적용 구간은 학습 구간 안에 있어야 한다"
            app, app_te, _, _ = _band_rows({"ref": rows["ref"], "top": rows["apply"]}, len(ref_oof))
        band = np.r_[band, np.zeros(len(X) - len(band), bool)]
    fold_auc, iters, fold_curves, gains, band_auc, hold_auc = [], [], [], [], [], []
    # 검증 셋으로 고르는 것이 없는 모델은 holdout을 떼지 않는다(떼면 학습 행만 줄어든다)
    hold = float(cfg.get("es_holdout", 0) or 0) if cfg["model"]["type"] in VALID_SELECT else 0.0
    fixed = bool(cfg.get("fixed_fit"))  # 고르는 것이 없는 설정: holdout 없이 학습 fold 전체로 (main이 es_holdout 없음을 확인한다)
    # refit: true — nested 멈춤 뒤 학습 fold 전체 재학습 (xgb·lgbm). 선택은 holdout으로만 하고 학습 행은 줄이지 않는다
    refit = bool(cfg.get("refit")) and hold > 0
    if refit and cfg["model"]["type"] not in ("xgb", "lgbm"):
        raise ValueError(f"refit은 xgb·lgbm만 지원한다: {cfg['model']['type']}")
    glm_oof = glm_pred = glm_auc = None
    t0, cached_sec = time.time(), 0.0
    for k in range(n_folds):
        tr_idx, va_idx = np.where(fold != k)[0], np.where(fold == k)[0]
        X_tr, X_va, X_te_k = X.iloc[tr_idx], X.iloc[va_idx], X_te
        if te is not None:
            T_tr, T_va, T_te = te.fold_features(k, keep)
            X_tr = pd.concat([X_tr.reset_index(drop=True), T_tr], axis=1)
            X_va = pd.concat([X_va.reset_index(drop=True), T_va], axis=1)
            X_te_k = pd.concat([X_te, T_te], axis=1)
            del T_tr, T_va, T_te
        cc = cat_cols
        if cfg.get("fold_cols"):  # 413: 바깥 fold k의 학습 행 안에서 고른 열만 쓴다 (src/col_select.py의 cols_fold<k>.txt)
            X_tr, X_va, X_te_k, cc = _fold_cols(cfg, f"fold{k}", X_tr, X_va, X_te_k, cat_cols)
        sel_tr =(fold[tr_idx] == -1) if rows == "orig" else band[tr_idx] if band is not None else None
        if sel_tr is not None:
            X_tr, tr_idx = X_tr.iloc[np.flatnonzero(sel_tr)], tr_idx[sel_tr]
        if band is not None:
            sel_va = band[va_idx]
            X_va, va_idx = X_va.iloc[np.flatnonzero(sel_va)], va_idx[sel_va]
        out = {}
        t_k = time.time()
        cache_f = Path(cfg["_fold_cache"]) / f"seed{seed}_fold{k}.pkl" if cfg.get("_fold_cache") else None
        if cache_f is not None and cache_f.exists():  # fold_cache: 중단 뒤 다시 돌릴 때 끝난 fold는 저장된 예측을 쓴다
            with open(cache_f, "rb") as fh:
                c = pickle.load(fh)
            if c["cfg_hash"] != cfg["_cfg_hash"]:
                raise ValueError(f"{cache_f}는 다른 config로 만든 fold 결과다. fold_cache 디렉토리를 지우고 다시 돌린다")
            p_va, p_te, it, cv, out = c["p_va"], c["p_te"], c["it"], c["cv"], c["out"]
            n_va, cached_sec = len(p_va), cached_sec + c["sec"]
            if hold > 0:
                hold_auc.append(c["hold_auc"])
            del X_tr, X_va, X_te_k
            print(f"  seed {seed} fold {k}: {cache_f.name}에서 읽음", flush=True)
        elif hold > 0:  # nested: 멈춤 시점(early stopping·best epoch)은 학습 행에서 뗀 holdout으로만 정하고, fold k는 예측에만 쓴다
            rng = np.random.default_rng(seed * 100 + k)
            y_tr_all = y[tr_idx]
            h = np.zeros(len(tr_idx), bool)
            for c in (0, 1):  # 사기 비율을 맞춰 뗀다
                idx_c = np.flatnonzero(y_tr_all == c)
                h[rng.choice(idx_c, int(round(hold * len(idx_c))), replace=False)] = True
            X_fit, X_hold = X_tr.iloc[np.flatnonzero(~h)], X_tr.iloc[np.flatnonzero(h)]
            if cfg["model"]["type"] == "gnn":  # 그래프 노드 번호: train 행은 0..n-1, test 행은 n.. (fit · holdout · fold k + test)
                if rows is not None or len(X) != len(y):
                    raise ValueError("gnn은 data: train, train_rows 없이 쓴다")
                out["rows"] = (tr_idx[~h], tr_idx[h], np.r_[va_idx, len(X) + np.arange(len(X_te))])
            if not refit:
                del X_tr
            n_va = len(X_va)
            X_both = pd.concat([X_va, X_te_k], ignore_index=True)  # fold k 행과 test를 한 번에 예측한다
            del X_va, X_te_k
            p_hold, p_both, it, cv = fit_predict(cfg["model"], seed, X_fit, y_tr_all[~h], X_hold, y_tr_all[h], X_both,
                                                 cc, out={} if refit else out)
            hold_auc.append(competition_metric(y_tr_all[h], p_hold))
            if refit:  # holdout으로 정한 반복 수를 행 비율만큼 늘려(÷(1−hold)) 학습 fold 전체로 멈춤 없이 다시 학습한다
                rcfg = {**cfg["model"], "early_stopping_rounds": None,
                        "params": {**cfg["model"]["params"], "n_estimators": max(1, int(round(it / (1 - hold))))}}
                # 평가 셋 자리의 holdout은 학습 행이라 곡선 기록용일 뿐이다. 곡선·반복 수는 holdout 학습의 것을 남긴다
                _, p_both, _, _ = fit_predict(rcfg, seed, X_tr, y_tr_all, X_hold, y_tr_all[h], X_both, cc, out=out)
                del X_tr
            del X_fit, X_hold, X_both
            p_va, p_te = p_both[:n_va], p_both[n_va:]
        elif fixed:  # 학습 fold 전체로 학습한다. 검증 자리에는 학습 행 일부(기록용)를 두고 fold k는 test와 함께 예측만 한다
            n_va = len(X_va)
            X_both = pd.concat([X_va, X_te_k], ignore_index=True)
            del X_va, X_te_k
            _, p_both, it, cv = fit_predict(cfg["model"], seed, X_tr, y[tr_idx], X_tr.iloc[:FIXED_VA_ROWS],
                                            y[tr_idx][:FIXED_VA_ROWS], X_both, cc, out=out)
            del X_tr, X_both
            p_va, p_te = p_both[:n_va], p_both[n_va:]
        else:
            p_va, p_te, it, cv = fit_predict(cfg["model"], seed, X_tr, y[tr_idx], X_va, y[va_idx], X_te_k, cc,
                                             out=out)
            del X_tr, X_va, X_te_k
        if cache_f is not None and not cache_f.exists():
            cache_f.parent.mkdir(exist_ok=True)
            with open(cache_f.with_suffix(".tmp"), "wb") as fh:  # 쓰는 도중 멈춰도 반쪽 파일이 남지 않게 이름을 나중에 바꾼다
                pickle.dump(dict(cfg_hash=cfg["_cfg_hash"], p_va=p_va, p_te=p_te, it=it, cv=cv, out=out,
                                 hold_auc=hold_auc[-1] if hold > 0 else None, sec=time.time() - t_k), fh)
            os.replace(cache_f.with_suffix(".tmp"), cache_f)
        oof[va_idx] = p_va
        pred += p_te / n_folds
        if "glm_margin" in out:  # GLM 시작 부스팅: 시작점(GLM 단독)의 OOF도 모아 부스팅이 더한 몫을 본다
            g_va, g_te = out["glm_margin"]
            if hold > 0 or fixed:  # X_te 자리에 (fold k 행 + test)를 넘겼다
                g_va, g_te = g_te[:n_va], g_te[n_va:]
            if glm_oof is None:
                glm_oof, glm_pred, glm_auc = np.zeros(len(X)), np.zeros(len(X_te)), []
            glm_oof[va_idx] = 1 / (1 + np.exp(-g_va))
            glm_pred += 1 / (1 + np.exp(-g_te)) / n_folds
            glm_auc.append(competition_metric(y[va_idx], glm_oof[va_idx]))
        fold_auc.append(competition_metric(y[va_idx], p_va))
        iters.append(it)
        fold_curves.append(cv)
        gains.append(out.get("gain"))
        msg = f"  seed {seed} fold {k}: AUC {fold_auc[-1]:.5f}" + (f" (holdout {hold_auc[-1]:.5f})" if hold > 0 else "")
        if band is not None:
            band_auc.append((competition_metric(y[va_idx], ref_oof[va_idx]), fold_auc[-1], len(tr_idx), len(va_idx)))
            msg = (f"  seed {seed} fold {k}: 구간 AUC 기준 {band_auc[-1][0]:.5f} → {fold_auc[-1]:.5f} "
                   f"(학습 {len(tr_idx):,}행 · 검증 {len(va_idx):,}행)")
        print(f"{msg} · iters {it} · {time.time() - t0:.0f}s", flush=True)
    if band is not None:  # 구간 안 순서만 바꾼 전체 예측으로 바꾼다
        n = len(ref_oof)
        full = ref_oof.copy()
        app_auc = []
        for k in range(n_folds):
            idx = np.flatnonzero(app & (fold[:n] == k))
            app_auc.append((competition_metric(y[idx], ref_oof[idx]), competition_metric(y[idx], oof[idx])))
            full = _reorder(full, oof[:n], idx)
        oof = np.r_[full, oof[n:]]
        pred = _reorder(ref_pred, pred, np.flatnonzero(app_te))
        fold_auc = [competition_metric(y[:n][fold[:n] == k], full[fold[:n] == k]) for k in range(n_folds)]
        if info is not None:
            info["band"] = dict(ref=rows["ref"], top=float(rows["top"]), n_test=int(band_te.sum()),
                                ref_band_auc=[round(a[0], 5) for a in band_auc],
                                band_auc=[round(a[1], 5) for a in band_auc],
                                n_train_rows=[a[2] for a in band_auc], n_valid_rows=[a[3] for a in band_auc])
            if "apply" in rows:
                info["band"].update(apply=float(rows["apply"]), n_test_apply=int(app_te.sum()),
                                    ref_apply_auc=[round(a[0], 5) for a in app_auc],
                                    apply_auc=[round(a[1], 5) for a in app_auc])
    if hold > 0 and info is not None:
        info["es_holdout"] = dict(frac=hold, holdout_auc=[round(a, 5) for a in hold_auc])
    if glm_oof is not None and info is not None:  # main이 glm_oof.npy·glm_pred.npy로 저장하고 metrics에는 점수만 남긴다
        info["glm_start"] = dict(oof_auc=round(competition_metric(y[:len(glm_oof)][fold >= 0], glm_oof[fold >= 0]), 5),
                                 fold_auc=[round(a, 5) for a in glm_auc])
        info["_glm_arrays"] = (glm_oof, glm_pred)
    return oof, pred, fold_auc, iters, fold_curves, time.time() - t0 + cached_sec, gains


def _fold_cols(cfg, part, *frames_and_cats):
    """config fold_cols: <exp 디렉토리> — 그 안의 cols_<part>.txt(part: fold0~fold4, full)에 적힌 열만 남긴다. 열 순서는 원래 순서."""
    *frames, cat_cols = frames_and_cats
    f = ROOT / cfg["fold_cols"] / f"cols_{part}.txt"
    want = {c.strip() for c in f.read_text(encoding="utf-8").splitlines() if c.strip()}
    miss = want - set(frames[0].columns)
    if miss:
        raise ValueError(f"{f.name}의 열이 입력에 없다: {sorted(miss)[:10]}")
    cols = [c for c in frames[0].columns if c in want]
    return (*[X[cols] for X in frames], [c for c in cat_cols if c in want])


def importance_table(gains, col_group):
    """fold별 gain을 비중으로 바꿔 평균한 표. 열: feature, group, gain_share, n_folds(그 피처를 쓴 fold 수)."""
    rows = []
    for name, group in col_group.items():
        share = [g.get(name, 0.0) / sum(g.values()) for g in gains]
        rows.append(dict(feature=name, group=group, gain_share=float(np.mean(share)),
                         n_folds=int(sum(s > 0 for s in share))))
    return pd.DataFrame(rows).sort_values("gain_share", ascending=False).reset_index(drop=True)


FULL_FIT_ITERS = {"xgb": "n_estimators", "lgbm": "n_estimators", "cat": "iterations"}  # 반복 수 키
# 검증 셋으로 epoch·반복을 고르지만 반복 수를 옮겨 쓰지 않는 모델: train 전체에서 es_holdout만큼(없으면 0.1) 사기 비율을 맞춰 떼어
# 멈춤만 정하고 나머지로 학습한다 (fold 학습 72% → 90%). seed마다 떼는 행이 다르다
FULL_FIT_HOLDOUT = {"nn", "realmlp", "tabr", "pytabkit", "hgb", "xrfm", "gnn"}
FULL_FIT_PLAIN = {"et", "rf", "lr", "knn", "iforest", "ae", "ridge", "lasso", "enet", "svm", "nb", "svm_rbf", "tabicl", "qda"}


def _refit_key(cfg):
    """full_fit_cache 파일 이름에 넣는 config 해시. config가 바뀌면 남은 예측을 쓰지 않게 한다."""
    return hashlib.sha1(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=True,
                                   default=str).encode()).hexdigest()[:12]


def _refit_cfg(cfg, fold):
    """test_refit이 full_fit에 넘기는 config. seed가 하나면 모델 수를 fold 평균(K개)에 맞춘다 (319)."""
    seeds = cfg.get("seeds", [42])
    rs = seeds if len(seeds) > 1 else [seeds[0] + i for i in range(int(fold.max()) + 1)]
    return {**cfg, "full_fit": {"ref": cfg["exp_id"]}, "seeds": rs}


def _test_refit(cfg, exp_dir, metrics, X, y, fold, X_te, cat_cols, te, keep, n, y_held):
    """fold 학습 뒤 전체 train refit으로 pred.npy를 바꾼다. 부르기 전에 pred.npy는 fold 평균 test여야 한다."""
    exp_id = cfg["exp_id"]
    rm = full_fit(_refit_cfg(cfg, fold), exp_dir, X, y, fold, X_te, cat_cols, te, keep, n, y_held,
                  out_name="metrics_refit.json")
    metrics["test_refit"] = {k: rm[k] for k in ("mode", "iters", "seeds", "minutes", "test_spearman_vs_ref")}
    if "pseudo_test" in rm:
        metrics["test_refit"]["pseudo_test"] = rm["pseudo_test"]
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if exp_dir.parent == ROOT / "exp":
        pd.DataFrame({"id": load_test_ids(), "is_fraud": np.load(exp_dir / "pred.npy")}).to_csv(ROOT / "sub" / f"{exp_id}.csv", index=False)


def full_fit(cfg, exp_dir, X, y, fold, X_te, cat_cols, te, keep, n, y_held=None, out_name="metrics.json"):
    """config full_fit: {ref: <exp_id>} — 전체 train refit. 5-fold는 다시 돌리지 않는다. 모델 종류마다:

    - FULL_FIT_ITERS(xgb·lgbm·cat): 참조 실험이 fold마다 고른 반복 수(metrics.json iters — es_holdout이면 학습 행 안 holdout으로 고른 수,
      기준 행은 학습 fold의 (1 − es_holdout))의 중앙값을 train 전체 행 비율만큼 늘려(× K/(K−1)/(1 − es_holdout)) 멈춤 없이 train 전체로.
    - FULL_FIT_HOLDOUT(신경망·RealMLP·xRFM·HGB 등 검증 셋으로 고르는 나머지): train 전체에서 holdout을 떼어 멈춤을 정하고 나머지로.
    - FULL_FIT_PLAIN(고르는 것이 없는 모델): train 전체로 그대로.
    test만 예측한다. target encoding은 NestedTE.full_features(train 행은 자기 fold를 뺀 4개 fold, test는 5개 fold). seed가 여럿이면 확률 평균
    (319: 모델 하나 refit은 fold 모델 평균보다 나쁘고, 모델 수를 맞추면 낫다 — seed 수를 fold 평균의 모델 수에 맞춘다).
    oof.npy는 참조의 것을 그대로 옮긴다(OOF는 fold 모델로만 낼 수 있다) — 스택은 같은 OOF로 가중치를 정하고 test만 바뀐다.
    pseudo_test_fold와 함께 쓰면(참조도 같은 pseudo_test_fold 실행) 떼어 둔 fold가 test 자리이고 y_held가 그 라벨이다 —
    '안쪽 4-fold 모델 평균(참조 pred.npy)'과 '남은 4개 fold 전체 refit'의 AUC를 같은 행에서 비교해 metrics에 남긴다(진단).
    """
    from scipy.stats import spearmanr

    kind = cfg["model"]["type"]
    if kind not in (*FULL_FIT_ITERS, *FULL_FIT_HOLDOUT, *FULL_FIT_PLAIN):
        raise ValueError(f"full_fit이 지원하지 않는 모델: {kind}")
    if cfg.get("train_rows") or (fold < 0).any():
        raise ValueError("full_fit은 data: train, train_rows 없이 쓴다")
    ref = cfg["full_fit"]["ref"]
    rdir = ROOT / "exp" / ref
    rcfg = yaml.safe_load((rdir / "config.yaml").read_text(encoding="utf-8"))
    rmet = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
    if (rcfg["model"] != cfg["model"] or rcfg.get("features") != cfg.get("features")
            or rcfg.get("target_enc") != cfg.get("target_enc") or rcfg.get("team_feats") != cfg.get("team_feats")):
        raise ValueError(f"full_fit: 모델·피처·target_enc가 참조 {ref}와 같아야 한다")
    if rcfg.get("pseudo_test_fold") != cfg.get("pseudo_test_fold"):
        raise ValueError("full_fit: pseudo_test_fold가 참조와 같아야 한다")
    K = int(fold.max()) + 1
    mcfg, n_it = cfg["model"], None
    if kind in FULL_FIT_ITERS:
        hold = float(rcfg.get("es_holdout", 0) or 0) if kind in VALID_SELECT else 0.0
        scale = K / (K - 1) / (1 - hold)
        n_it = max(1, int(round(float(np.median(rmet["iters"])) * scale)))
        mcfg = {**cfg["model"], "early_stopping_rounds": None,
                "params": {**cfg["model"].get("params", {}), FULL_FIT_ITERS[kind]: n_it}}
        print(f"full_fit: 참조 {ref} 반복 수 {rmet['iters']} 중앙값 × {scale:.3f} → {n_it}", flush=True)
    X_full, X_te_full = X.reset_index(drop=True), X_te
    if te is not None:
        T_tr, T_te = te.full_features(keep)
        X_full, X_te_full = pd.concat([X_full, T_tr], axis=1), pd.concat([X_te, T_te], axis=1)
        del T_tr, T_te
    if cfg.get("fold_cols"):  # 413: train 전체 안에서 고른 열(cols_full.txt)
        X_full, X_te_full, cat_cols = _fold_cols(cfg, "full", X_full, X_te_full, cat_cols)
    seeds = cfg.get("seeds", [42])
    pred, t0, used = np.zeros(len(X_te)), time.time(), []
    hold_f = float(rcfg.get("es_holdout") or 0.1)
    # seed 하나가 끝날 때마다 test 예측을 남긴다. 중단 뒤 다시 돌리면 남은 seed만 새 프로세스로 학습한다(181 xRFM: seed를 넘어가며
    # RAM이 쌓여 두 번째 seed에서 매번 멈췄다). 파일 이름에 config 해시를 넣어 config가 바뀌면 남은 것을 쓰지 않는다. 끝나면 지운다
    key = _refit_key(cfg)
    cache = exp_dir / "full_fit_cache"
    for s in seeds:
        cf = cache / f"{key}_seed{s}.npz"
        if cf.exists():
            z = np.load(cf)
            p_te, it = z["p"], (None if int(z["it"]) < 0 else int(z["it"]))
            print(f"full_fit seed {s}: 남겨 둔 예측을 쓴다 ({cf.name})", flush=True)
        elif kind in FULL_FIT_HOLDOUT and not cfg.get("fixed_fit"):  # 멈춤용 holdout을 train 전체에서 뗀다 (fold 학습의 안쪽 holdout과 같은 방식)
            rng = np.random.default_rng(s * 100 + 99)
            h = np.zeros(len(y), bool)
            for c in (0, 1):
                idx_c = np.flatnonzero(y == c)
                h[rng.choice(idx_c, int(round(hold_f * len(idx_c))), replace=False)] = True
            fi, hi = np.flatnonzero(~h), np.flatnonzero(h)
            # gnn은 그래프 노드 번호가 필요하다: train 행 0..n-1 가운데 fit·holdout, 예측할 행은 test(n..)뿐이다
            o = {"rows": (fi, hi, len(X_full) + np.arange(len(X_te_full)))} if kind == "gnn" else {}
            _, p_te, it, _ = fit_predict(mcfg, s, X_full.iloc[fi], y[fi], X_full.iloc[hi], y[hi], X_te_full, cat_cols, out=o)
        else:  # 검증 자리에는 학습 행 일부를 둔다(멈춤이 없으므로 곡선 기록용일 뿐이다)
            n_ph = FIXED_VA_ROWS if cfg.get("fixed_fit") else 5000
            _, p_te, it, _ = fit_predict(mcfg, s, X_full, y, X_full.iloc[:n_ph], y[:n_ph], X_te_full, cat_cols, out={})
        if not cf.exists():
            cache.mkdir(exist_ok=True)
            np.savez(cf, p=np.asarray(p_te), it=-1 if it is None else int(it))
        pred += p_te / len(seeds)
        used.append(int(it) if it is not None else None)
        print(f"full_fit seed {s}: {it} · {(time.time() - t0) / 60:.1f}분", flush=True)
    if n_it is None:
        n_it = used
    oof = np.load(rdir / "oof.npy")
    old = np.load(rdir / "pred.npy").astype(np.float64)  # 참조의 fold 평균 test (test_refit이면 자기 자신이라 덮어쓰기 전에 읽는다)
    np.save(exp_dir / "oof.npy", oof)
    np.save(exp_dir / "pred.npy", pred.astype(np.float32))
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))  # noqa: E731
    q = [0.01, 0.1, 0.5, 0.9, 0.99, 0.999]
    mode = ("iters" if kind in FULL_FIT_ITERS else "fixed" if cfg.get("fixed_fit")
            else "holdout" if kind in FULL_FIT_HOLDOUT else "plain")
    metrics = dict(exp_id=cfg["exp_id"], full_fit_ref=ref, oof_copied_from=ref, oof_auc=round(competition_metric(y[:n], oof), 5),
                   mode=mode, iters=n_it, seeds=seeds, minutes=round((time.time() - t0) / 60, 2),
                   test_spearman_vs_ref=round(float(spearmanr(pred, old).correlation), 5),
                   test_logit_quantiles={"full": [round(float(v), 3) for v in np.quantile(lg(pred), q)],
                                         "ref_fold_avg": [round(float(v), 3) for v in np.quantile(lg(old), q)],
                                         "oof": [round(float(v), 3) for v in np.quantile(lg(oof.astype(np.float64)), q)], "q": q})
    if y_held is not None:  # pseudo_test_fold: 떼어 둔 fold의 라벨로 두 test 예측 방식을 비교한다
        a_full, a_avg = competition_metric(y_held, pred), competition_metric(y_held, old)
        metrics["pseudo_test"] = dict(fold=int(cfg["pseudo_test_fold"]), auc_full_refit=round(a_full, 6),
                                      auc_inner_fold_avg=round(a_avg, 6), full_minus_avg=round(a_full - a_avg, 6),
                                      logloss_full=round(_logloss(y_held, pred), 6), logloss_avg=round(_logloss(y_held, old), 6))
    (exp_dir / out_name).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(cache, ignore_errors=True)
    print(json.dumps(metrics, ensure_ascii=False))
    return metrics


def set_deterministic(on=True):
    """torch의 결정적 알고리즘을 켠다. 결정적 구현이 없는 연산은 멈추지 않고 경고만 낸다(warn_only) — 그 연산은 여전히 실행마다 다를 수 있다.
    같은 seed·같은 설정이면 같은 결과가 나와 판 비교(바꾼 것 하나)가 재실행 잡음 없이 된다. 속도 차이는 잡음 안이었다(25만 행 PLE MLP 4 epoch)."""
    import torch

    torch.use_deterministic_algorithms(bool(on), warn_only=True)
    torch.backends.cudnn.benchmark = False


def main(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir = config_path.parent
    set_deterministic(cfg.get("deterministic", True))
    # fold_cache: true — 끝난 fold의 예측을 exp/<exp_id>/fold_cache/에 남겨, 중단 뒤 다시 돌리면 남은 fold만 학습한다.
    # config가 바뀌면 남은 파일을 쓰지 않고 멈춘다. 실험이 끝나면 지운다 (fold 하나가 긴 모델용, 결과는 같다)
    if cfg.get("fold_cache"):
        cfg["_cfg_hash"] = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
        cfg["_fold_cache"] = str(exp_dir / "fold_cache")
    exp_id = cfg["exp_id"]
    # 한 실험 아래 멤버 여러 개를 두는 경우(exp/<exp_id>/<멤버>/config.yaml) exp_id는 'exp/' 아래 경로 전체다
    rel = exp_dir.relative_to(ROOT / "exp").as_posix() if exp_dir.is_relative_to(ROOT / "exp") else exp_dir.name
    assert exp_id in (exp_dir.name, rel), f"config의 exp_id({exp_id})와 디렉토리명({rel})이 다르다"
    if cfg.get("fixed_fit"):  # 2026-11-26: 고르는 것이 없는 설정은 holdout 없이 학습 행을 다 쓴다
        if selects_on_valid(cfg["model"]):
            raise ValueError("fixed_fit: true는 검증 셋으로 고르는 것이 없는 설정에만 쓴다 "
                             "(realmlp use_early_stopping·use_best_epoch 둘 다 false, nn fixed_epochs)")
        if cfg.get("es_holdout") or cfg.get("refit"):
            raise ValueError("fixed_fit: true에는 es_holdout·refit을 적지 않는다 (고르는 것이 없어 holdout을 떼지 않는다)")
    elif cfg["model"]["type"] in VALID_SELECT and "es_holdout" not in cfg:  # 2026-11-17 규칙: nested가 기본
        raise ValueError(f"{cfg['model']['type']}는 검증 셋으로 멈춤 시점을 고르므로 config에 es_holdout을 적어야 한다. "
                         "새 실험은 es_holdout: 0.1(nested). 기록된 이전 실험을 그대로 재현할 때만 es_holdout: 0")
    # 2026-11-25 규칙: test 예측은 fold 모델 평균이 아니라 전체 train refit (319). 1단계 학습은 이 키를 반드시 적는다
    if not ({"stack", "full_fit", "pseudo_test_fold"} & set(cfg)) and "test_refit" not in cfg:
        raise ValueError("config에 test_refit을 적어야 한다. 새 실험은 test_refit: true — fold 학습(OOF) 뒤 고른 반복 수로 전체 train에 "
                         "다시 학습해 test를 예측한다(seed는 fold 평균의 모델 수에 맞춘다, 319). 기록된 이전 실험을 재현할 때만 false")

    te, keep, col_group = None, None, {}
    if "stack" in cfg:  # 스태킹 2단계: 입력이 1단계 멤버의 OOF 예측 (src/data.py load_stack_features)
        X, y, fold, X_te, cat_cols = load_stack_features(cfg["stack"])
    else:
        X, y, fold, X_te, cat_cols = load_features(cfg.get("data", "train"))
        pt, held = cfg.get("pseudo_test_fold"), None
        if pt is not None:  # 진단용: fold pt를 통째로 떼어 test 자리에 두고, 나머지 fold만으로 학습한다 (아래에서 행을 옮긴다)
            if cfg.get("data", "train") != "train" or "class_knn" in cfg or (cfg.get("target_enc") or {}).get("screen"):
                raise ValueError("pseudo_test_fold는 data: train에서만, class_knn·target_enc.screen 없이 쓴다")
            held = fold == int(pt)
            fold_in = np.where(fold[~held] > int(pt), fold[~held] - 1, fold[~held])
        te_ids = np.r_[load_folds()["id"].to_numpy(), load_test_ids()]
        if "target_enc" in cfg:  # 키는 원본 24개에서만 만든다. 파생 열을 붙이기 전에 fold별 합·개수 표를 만들어 둔다
            from target_enc import NestedTE

            tcfg, both = cfg["target_enc"], pd.concat([X, X_te], ignore_index=True)
            y_te, fold_te = y, fold
            if held is not None:  # 떼어 둔 fold의 라벨이 target encoding에 들어가지 않게, 줄인 행으로 표를 만든다
                both = pd.concat([X[~held], X[held]], ignore_index=True)
                y_te, fold_te, te_ids = y[~held], fold_in, np.r_[te_ids[:len(y)][~held], te_ids[:len(y)][held]]
            extras = []
            if "class_knn" in cfg:  # 클래스 조건부 이웃 거리. target encoding과 같은 fold 규칙으로 fold마다 붙는다
                from class_knn import ClassKNN

                extras.append(ClassKNN(both, y, fold, **(cfg["class_knn"] or {})))
            te = NestedTE(both, y_te, fold_te, tcfg.get("smooth", 30.0), screen=tcfg.get("screen"), exp_dir=exp_dir,
                          ids=te_ids,
                          method=tcfg.get("method", "mest"), joint=tcfg.get("joint"),
                          rowstat=tcfg.get("rowstat", False), zstat=tcfg.get("zstat", False),
                          multi_smooth=tcfg.get("multi_smooth"), valid=tcfg.get("valid", "full"), extras=extras,
                          key_groups=tcfg.get("key_groups"))
            del both
        elif "class_knn" in cfg:
            raise ValueError("class_knn은 target_enc와 함께 쓴다 (같은 fold 규칙으로 붙는다)")
        if "team_feats" in cfg:  # 팀원 노트북의 피처(src/team_feats.py). target_enc와 같은 자리(fold마다 붙는 열)에 들어간다
            if te is not None or held is not None or cfg.get("data", "train") != "train":
                raise ValueError("team_feats는 data: train에서 target_enc·pseudo_test_fold 없이 쓴다")
            from team_feats import TeamFeats

            te = TeamFeats(pd.concat([X, X_te], ignore_index=True), y, fold, cfg["team_feats"], cat_cols)
        src = None
        if "source_cols" in cfg:  # 원본 컬럼 묶음만 보는 멤버. 파생 열을 붙이기 전의 원본으로 열마다 출처를 잰다
            from features import RAW24, feature_sources

            bad = set(cfg["source_cols"]) - set(RAW24)
            more = set(cfg.get("target_enc") or {}) - {"smooth", "method", "valid"}
            if bad or more or "class_knn" in cfg:
                raise ValueError(f"source_cols: 원본 컬럼이 아닌 이름 {sorted(bad)} · 출처를 재지 않는 target_enc 옵션 "
                                 f"{sorted(more)} · class_knn은 함께 쓰지 못한다")
            src = feature_sources(pd.concat([X, X_te], ignore_index=True), cat_cols, cfg.get("features", "raw"),
                                  te="target_enc" in cfg)
        X, X_te, cat_cols, col_group = add_features(X, X_te, cat_cols, cfg.get("features", "raw"),
                                                    return_groups=True)
        if te is not None:
            col_group.update({c: "te" for c in te.columns})
            col_group.update({c: "te_screen" for c in te.screen_columns})  # fold마다 고른 키가 달라 합집합을 적는다
            col_group.update({c: "te_joint" for c in te.joint_columns})
            col_group.update(te.extra_groups)
        if "feature_keep" in cfg:
            rule = cfg["feature_keep"]
            keep = set(select_features(pd.read_csv(ROOT / rule["from"]), rule))
            # also: 다른 실험의 중요도 표에서 같은 규칙으로 고른 열을 더한다 (from 표에 없는 새 그룹의 열을 넣을 때).
            # 예) also: [{from: exp/093-xgb-te-joint/importance.csv, groups: [te_joint]}]
            for extra in rule.get("also", []):
                keep |= set(select_features(pd.read_csv(ROOT / extra["from"]), {"always": [], **extra}))
            # keep_groups: 중요도 표가 없는 그룹의 열을 통째로 남긴다. 예) keep_groups: [valcat]
            keep |= {c for c, g in col_group.items() if g in rule.get("keep_groups", [])}
        if src is not None:  # 출처가 전부 source_cols 안인 열만. 출처가 없는 열(난수 열)과 묶음을 넘나드는 열은 빠진다
            want = set(cfg["source_cols"])
            inside = {c for c in col_group if src.get(c) and set(src[c]) <= want}
            keep = inside if keep is None else keep & inside
        if keep is not None:
            X, X_te = X[[c for c in X.columns if c in keep]], X_te[[c for c in X_te.columns if c in keep]]
            cat_cols = [c for c in cat_cols if c in keep]
            col_group = {c: g for c, g in col_group.items() if c in keep}
            (exp_dir / "features.txt").write_text("\n".join(col_group) + "\n", encoding="utf-8")
    y_held = None
    if "stack" not in cfg and held is not None:  # 라벨을 보지 않는 피처는 실제 파이프라인처럼 전체 행으로 만든 뒤, 여기서 행만 옮긴다
        X_te = X[held].reset_index(drop=True)
        y_held = y[held]
        X, y, fold = X[~held].reset_index(drop=True), y[~held], fold_in
    n = int((fold >= 0).sum())  # 대회 행 수. 원본 행(fold -1)은 뒤에 붙어 학습에만 쓰이고 OOF·점수에서 빠진다
    n_te_cols = sum(g == "te" for g in col_group.values())
    print(f"{exp_id}: train {X.shape}, test {X_te.shape}, fold마다 붙는 target encoding 열 {n_te_cols}, "
          f"cat {cat_cols}", flush=True)
    if cfg.get("full_fit"):
        return full_fit(cfg, exp_dir, X, y, fold, X_te, cat_cols, te, keep, n, y_held)

    # test_refit 도중에 중단된 실행 잇기: fold 학습이 끝나 metrics.json·oof.npy·pred_foldavg.npy가 있고, 같은 config로 만든
    # refit seed 예측(full_fit_cache/<config 해시>_seed<s>.npz)이 하나라도 남아 있으면 fold 학습을 다시 하지 않고 남은 seed만 학습한다.
    # 캐시는 fold 학습이 끝난 뒤 같은 실행에서만 생기고 끝나면 지워지므로, 해시가 맞으면 남은 OOF도 이 config의 것이다
    if cfg.get("test_refit") and not (exp_dir / "metrics_refit.json").exists():
        left = sorted((exp_dir / "full_fit_cache").glob(f"{_refit_key(_refit_cfg(cfg, fold))}_seed*.npz"))
        have = all((exp_dir / f).exists() for f in ("metrics.json", "oof.npy", "pred_foldavg.npy"))
        # refit seed가 하나도 안 남았어도(refit 첫 seed에서 멈춤) fold 결과가 지금 config의 것이면 이어 간다.
        # 남은 seed 파일이 없으면 해시로 확인할 수 없으므로, config.yaml을 metrics.json보다 나중에 고치지 않았는지로 본다
        same = bool(left) or (have and config_path.stat().st_mtime < (exp_dir / "metrics.json").stat().st_mtime)
        if have and same:
            print(f"fold 학습은 끝나 있다. 남겨 둔 refit seed {len(left)}개를 쓰고 남은 seed만 학습한다", flush=True)
            shutil.copy(exp_dir / "pred_foldavg.npy", exp_dir / "pred.npy")  # full_fit이 참조 test로 읽는 것은 fold 평균이다
            metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
            return _test_refit(cfg, exp_dir, metrics, X, y, fold, X_te, cat_cols, te, keep, n, y_held)

    seeds = cfg.get("seeds", [42])
    # seed_avg: true면 대표값이 첫 seed가 아니라 모든 seed의 확률 평균이다 (OOF·test 모두). 학습 곡선·중요도는 첫 seed
    seed_avg = bool(cfg.get("seed_avg", False))
    runs, imp, saved = [], None, None
    oof_sum, pred_sum = 0.0, 0.0
    info = {}
    for s in seeds:
        oof, pred, fold_auc, iters, fold_curves, sec, gains = run_seed(cfg, s, X, y, fold, X_te, cat_cols, te, keep,
                                                                       info if s == seeds[0] else None)
        oof = oof[:n]
        oof_sum, pred_sum = oof_sum + oof, pred_sum + pred
        if cfg.get("save_seeds"):
            (exp_dir / f"seed{s}").mkdir(exist_ok=True)
            np.save(exp_dir / f"seed{s}" / "oof.npy", oof.astype(np.float32))
            np.save(exp_dir / f"seed{s}" / "pred.npy", pred.astype(np.float32))
        auc = competition_metric(y[:n], oof)
        print(f"seed {s}: OOF AUC {auc:.5f} · fold std {np.std(fold_auc):.5f} · {sec / 60:.1f}분", flush=True)
        runs.append(dict(seed=s, oof_auc=auc, fold_auc=fold_auc, fold_std=float(np.std(fold_auc)),
                         iters=iters, minutes=round(sec / 60, 2)))
        if len(runs) == 1:  # 대표값은 첫 seed (seed_avg면 아래에서 평균으로 바꾼다)
            saved = (oof, pred)
            if col_group and all(gains):
                imp = importance_table(gains, col_group)
                imp.to_csv(exp_dir / "importance.csv", index=False)
            if any(fold_curves):
                curves.save(fold_curves, exp_dir / "curves.npz")
                stop = cfg["model"].get("early_stopping_metric", "auc")
                curves.plot(fold_curves, iters, f"{exp_id} · seed {s} · stop on {"inner holdout" if cfg.get("es_holdout") else "valid"} {stop} · OOF AUC {auc:.5f}",
                            exp_dir / "curves.png")

    if te is not None and (te.tau or te.jm is not None):  # GLMM이 키마다 추정한 수준 간 표준편차 τ (fold 조합 평균)
        tau = {"glmm": {n: round(float(np.mean(v)), 4) for n, v in te.tau.items()}}
        if te.jm is not None:
            t = np.sqrt(np.mean([m[2] for m in te._joint_cache.values()], axis=0))
            tau["joint"] = {c[3:]: round(float(v), 4) for c, v in zip(te.joint_columns, t)}
        (exp_dir / "glmm_tau.json").write_text(json.dumps(tau, indent=1), encoding="utf-8")

    main_run = runs[0]
    if seed_avg:
        saved = (oof_sum / len(seeds), pred_sum / len(seeds))
        n_folds = int(fold.max()) + 1
        fa = [competition_metric(y[:n][fold[:n] == k], saved[0][fold[:n] == k]) for k in range(n_folds)]
        main_run = dict(main_run, oof_auc=competition_metric(y[:n], saved[0]), fold_auc=fa,
                        fold_std=float(np.std(fa)), minutes=round(sum(r["minutes"] for r in runs), 2))
        print(f"seed 평균 {len(seeds)}개: OOF AUC {main_run['oof_auc']:.5f}", flush=True)
    np.save(exp_dir / "oof.npy", saved[0].astype(np.float32))
    np.save(exp_dir / "pred.npy", saved[1].astype(np.float32))
    if exp_dir.parent == ROOT / "exp":  # exp/ 밖에서 돌린 검증용 실행은 제출 파일을 만들지 않는다
        sub_dir = ROOT / "sub"
        sub_dir.mkdir(exist_ok=True)
        pd.DataFrame({"id": load_test_ids(), "is_fraud": saved[1]}).to_csv(sub_dir / f"{exp_id}.csv", index=False)

    metrics = dict(
        exp_id=exp_id,
        oof_auc=round(main_run["oof_auc"], 5),
        fold_auc=[round(a, 5) for a in main_run["fold_auc"]],
        fold_std=round(main_run["fold_std"], 5),
        minutes=main_run["minutes"],
        iters=main_run["iters"],
        seeds=[dict(seed=r["seed"], oof_auc=round(r["oof_auc"], 5), minutes=r["minutes"]) for r in runs],
    )
    if seed_avg:
        metrics["seed_avg"] = len(seeds)
    if "_glm_arrays" in info:  # GLM 시작 부스팅의 시작점(GLM 단독) 예측. 멤버 <exp_id>/glm 으로 쓸 수 있게 하위 디렉토리에 둔다
        g_oof, g_pred = info.pop("_glm_arrays")
        (exp_dir / "glm").mkdir(exist_ok=True)
        np.save(exp_dir / "glm" / "oof.npy", g_oof[:n].astype(np.float32))
        np.save(exp_dir / "glm" / "pred.npy", g_pred.astype(np.float32))
    metrics.update(info)
    if imp is not None:
        metrics["n_features"] = len(imp)
        metrics["group_gain_share"] = {g: round(float(v), 5) for g, v in
                                       imp.groupby("group")["gain_share"].sum().sort_values(ascending=False).items()}
        metrics["group_n_features"] = {g: int(v) for g, v in imp.groupby("group").size().items()}
    if len(runs) > 1:
        metrics["seed_std"] = round(float(np.std([r["oof_auc"] for r in runs], ddof=1)), 5)
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))
    if cfg.get("_fold_cache"):
        shutil.rmtree(cfg["_fold_cache"], ignore_errors=True)
    if cfg.get("test_refit"):  # fold 평균 test는 pred_foldavg.npy로 남기고, pred.npy를 전체 train refit 예측으로 바꾼다
        shutil.copy(exp_dir / "pred.npy", exp_dir / "pred_foldavg.npy")
        _test_refit(cfg, exp_dir, metrics, X, y, fold, X_te, cat_cols, te, keep, n, y_held)


if __name__ == "__main__":
    main(sys.argv[1])
