# 01-gbdt

트리 앙상블 계열(LightGBM / XGBoost / CatBoost, 그리고 RandomForest)로 `is_fraud` 확률을 예측하는 파이프라인. 규칙은 `CLAUDE.md`.

## 목적·가설

테이블 이진분류에서 가장 먼저 세우는 기준 파이프라인이다. 첫 (OOF AUC, LB) 쌍을 확보하고, 변동폭을 측정하고, 다른 파이프라인과 비교할 기준점을 제공하는 것이 목적이다.

가설: 사기 거래는 소수 클래스이고 피처 사이의 비선형 상호작용으로 갈린다. 그래서 트리 기반 부스팅이 추가 가공 없이도 가장 높은 AUC를 낸다. 원본 데이터(Credit Card Fraud Detection 2026)를 섞었을 때 효과가 가장 잘 드러나는 파이프라인이기도 하다. 그 실험은 `exp/data.md`에 기록한다.

## 입력 표현

- 사용 데이터: 대회 train만 (원본 데이터 미사용). 분할은 `folds.csv` v1
- 전처리: 수치 13개 float32, bool 6개 int8, 문자열 5개는 train+test 합집합으로 범주를 고정한 category. 결측이 없어 대체 없음. 스케일링 없음
- 피처: 1단계 주력 멤버는 원본 24개 그대로 (`EDA.md` 파일과 규모). 2단계 메타 LR에는 소수 자릿수 4개(`hours_since_last_txn`·`amount_usd`·`distance_from_home_km`의 소수 첫째 자리, `account_balance_usd`의 십의 자리)를 숫자 0~9 원-핫 40열로 더한다(`src/features.py` `digit` 그룹, config `meta_features`). 값 크기와 무관한 합성 흔적이라 트리가 원값 분할로 잡지 못하는 신호다(`EDA.md` `소수 자릿수`). 메타 LR에는 bool을 뺀 원본 18개 컬럼의 값별 사기율 logit 18열도 더한다(nested OOF target encoding, 평활 200, `src/blend.py` `MetaTE`, config `meta_te`). 고유값이 많은 연속형과 `customer_age`의 값 단위 신호를 더하고, 멤버가 과장한 약한 저카디널리티 변수의 효과를 되돌린다
- 모델별 범주 처리: LightGBM·XGBoost는 category 직접 입력, CatBoost는 문자열로 바꿔 `cat_features`, RandomForest는 정수 코드(순서 의미 없음)

## 모델

코드는 `src/train.py` 하나이고 모델 종류와 파라미터는 각 실험의 `config.yaml`에만 둔다. 실행은 `uv run python src/train.py exp/<exp_id>/config.yaml`.

- early stopping 기준은 세 모델 모두 valid fold logloss다(`017-ens-esll`). 새 실험 config에는 `model.early_stopping_metric: logloss`를 적는다. 코드 기본값은 auc로 두어 이전 실험 config가 그대로 재현되게 한다. AUC 기준과 점수는 같고, 확률 과적합 전에 멈추며 AUC 최고점 선택에 의한 OOF 낙관이 빠진다. logloss 기준이 더 일찍 멈추는지는 모델마다 다르다(XGBoost는 더 늦게, CatBoost는 더 일찍)
- LightGBM: CPU 8스레드, early stopping 200
- XGBoost: GPU(cuda) hist, `enable_categorical`, early stopping 200
- CatBoost: GPU, early stopping 200. logloss 기준이면 metric_period 1로 매 iteration 판단하고 AUC는 CPU에서 기록용으로 계산한다
- RandomForest: sklearn, early stopping 없음
- 학습 곡선: fold마다 학습셋·검증 fold의 AUC와 logloss를 iteration별로 기록해 `curves.npz`, `curves.png`로 남긴다(`src/curves.py`). 학습셋 지표는 기록용이고 early stopping은 검증 fold로만 한다. LightGBM은 학습셋 AUC 계산 때문에 학습 시간이 약 2배다. CatBoost는 학습셋 AUC를 계산하지 않는다
- 앙상블: 멤버의 `oof.npy`/`pred.npy`를 `src/blend.py`로 결합. 재학습 없음
- 현재 구조: 1단계 21개 모델(얕은 LightGBM·XGBoost·CatBoost가 주력, 기본·깊은 GBDT, FE 변형, 로지스틱 회귀, MLP, KNN)의 OOF logit, 소수 자릿수 원-핫 40열, target encoding 18열을 2단계 로지스틱 회귀가 결합하는 스태킹 (`042-stack-te`). 1단계 멤버와 메타 설정은 `033-stack-l2-lr-shallow`와 같고 메타 입력 열만 더했다. 2단계 트리·NN 메타와 3단계 평균은 LR 메타보다 약해 쓰지 않는다. 이전 구조는 target encoding 없는 `039-stack-digit`, 그 전은 자릿수도 없는 `033`, 그 전은 3모델 동일 가중 rank 평균(`017-ens-esll`). RandomForest는 동일 가중으로 넣으면 손해라 제외. 개별 모델은 앙상블 멤버로 다루고 단일 모델끼리의 우열로 판정하지 않는다

early stopping 지점을 valid fold에서 고르므로 OOF AUC는 약간 낙관적이다. 크기는 `현재 상태`의 `early stopping 편향`에 있다. 모든 GBDT 실험이 같은 방식이라 실험 간 비교에서는 대부분 상쇄된다.

## 현재 상태

- best: `043-stack-fe-member` (진행중). 채택된 best는 `042-stack-te` (채택). 합성 흔적 피처(자릿수·target encoding) 없는 best는 `033-stack-l2-lr-shallow` (채택) — 최종 제출 2개를 나눠 고를 때의 짝. 단일 모델 best는 `041-xgb-fe-all` (진행중), 채택된 단일 모델 best는 `031-xgb-shallow` (채택)
- 기준: `001-lgbm-base`
- 변동폭: 0.00014 — `001-lgbm-base` seed 42/43/44의 OOF AUC 표준편차(ddof=1). 1 run 1.3분 < 15분이라 3-seed 방식. folds.csv는 고정하고 모델 seed만 바꿨다
- early stopping 편향: 약 +0.0002 — `001-lgbm-base` seed 42 곡선에서 fold마다 자기 best iteration의 AUC와 나머지 4개 fold best iteration 중앙값에서의 AUC를 비교한 차이(fold별 +0.00007~+0.00028, 평균 +0.00018). 변동폭과 같은 성격의 평가 방식 수치라 여기에 둔다. AUC 기준 early stopping일 때의 값이고, logloss 기준(현재)에서는 AUC 최고점 선택이 빠져 이보다 작다(정확한 크기는 미측정)
- LB: `006-ens-3model`, `030-stack-l2-lr`, `033-stack-l2-lr-shallow` (수치는 `exp/ensemble.md`), `039-stack-digit` (`exp/feature.md`), `042-stack-te` (`exp/encoding.md`), `043-stack-fe-member` (`exp/ensemble.md`) 제출함. (OOF, LB) 쌍 6개 — OOF 순서와 LB 순서가 모두 같아 CV-LB 진단은 패턴 A, 로컬 검증을 계속 신뢰한다(`docs/competition-spec.md` 결정 기록)

## 다음 후보

- [ ] 자릿수 피처를 1단계 멤버에 (feature) — `039`는 메타 LR에 주효과로만 넣었고 그 잔차는 다 흡수했다. 자릿수와 다른 피처의 상호작용은 `031-xgb-shallow`를 features [raw, digit]로 재학습해 본다
- [ ] 메타 target encoding의 두 무리 분해 (encoding) — `042`의 계수가 양(값 단위 신호: 잔고·시간·금액·나이·가맹점 위험)과 음(약한 저카디널리티 변수 수축)으로 갈렸다. 둘을 따로 넣어 이득이 어디서 오는지 본다. 수축 쪽이 크면 멤버 단 규제(범주 처리·L2) 강화로 옮긴다
- [ ] OOF 차이가 뚜렷한 실험(예: `004-rf-base`, `001-lgbm-base`) 추가 제출로 (OOF, LB) 쌍 보강 — 패턴 A 판정에 쓴 5개는 모두 앙상블·스태킹이라 OOF 범위가 좁다
- [ ] 얕은 모델 튜닝 (training) — 세 라이브러리 모두 얕게 하면 5개 fold 모두 좋아졌다(`022`, `031`, `032`). 더 얕게(LGBM 리프 3~4, XGB 깊이 2, CAT 깊이 3)와 학습률·규제 조정
- [ ] MLP 멤버를 seed 평균으로 (training) — seed 잡음이 커서 메타 모델 가중치가 작다
- [ ] 다른 계열 멤버 추가 (ensemble) — GBDT 셋은 LR 스태킹(`018`)이 거의 균등한 가중치를 줄 만큼 비슷하고, RF는 가중치를 학습해도 기여가 없다(`019`). 앙상블 이득은 오차 구조가 다른 `02-linear`·`03-nn` 멤버에서 찾는다
- [ ] CatBoost depth·lr 조정 (training) — best iteration이 578~1082로 수렴 여유
- [ ] 규제·트리 크기 튜닝 (training) — L2(`reg_lambda`/`l2_leaf_reg`), L1(`reg_alpha`), `num_leaves`·`min_child_samples`·학습률. 지금은 튜닝 없이 기본값 수준이고 L1은 0. lr 0.05에서 트리 200~350개에 멈춰 과적합이 일찍 시작된다. 사기 비율 1.67%라 행당 hessian이 작아 같은 λ라도 작은 리프를 강하게 줄인다
- [ ] 원본 데이터를 다른 방식으로 쓰기 (data) — 학습 행 추가는 표시 피처를 붙여도 효과 없음(`037`, `038`). 남은 방법: 원본 행 가중치 조정, 원본으로만 학습한 모델을 스태킹 멤버로
- [ ] 범주 조합 재시도 (feature) — `009`는 LightGBM 범주 기본 처리에서 크게 나빠졌다. 범주 규제 강화(cat_smooth·min_data_per_group) 또는 CatBoost에서만 다시 본다. 비율·빈도 피처는 LightGBM 단독(`007`, `008`)과 3모델 앙상블(`013`) 모두에서 효과가 없어 후보에서 뺐다
