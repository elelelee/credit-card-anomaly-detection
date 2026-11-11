# 01-gbdt

트리 앙상블 계열(LightGBM / XGBoost / CatBoost, 그리고 RandomForest)로 `is_fraud` 확률을 예측하는 파이프라인. 규칙은 `CLAUDE.md`.

## 목적·가설

테이블 이진분류에서 가장 먼저 세우는 기준 파이프라인이다. 첫 (OOF AUC, LB) 쌍을 확보하고, 변동폭을 측정하고, 다른 파이프라인과 비교할 기준점을 제공하는 것이 목적이다.

가설: 사기 거래는 소수 클래스이고 피처 사이의 비선형 상호작용으로 갈린다. 그래서 트리 기반 부스팅이 추가 가공 없이도 가장 높은 AUC를 낸다. 원본 데이터(Credit Card Fraud Detection 2026)를 섞었을 때 효과가 가장 잘 드러나는 파이프라인이기도 하다. 그 실험은 `exp/data.md`에 기록한다.

## 입력 표현

- 사용 데이터: 대회 train만 (원본 데이터 미사용). 분할은 `folds.csv` v1
- 전처리: 수치 13개 float32, bool 6개 int8, 문자열 5개는 train+test 합집합으로 범주를 고정한 category. 결측이 없어 대체 없음. 스케일링 없음
- 피처: 원본 24개 그대로 (`EDA.md` 파일과 규모). 파생 피처 없음
- 모델별 범주 처리: LightGBM·XGBoost는 category 직접 입력, CatBoost는 문자열로 바꿔 `cat_features`, RandomForest는 정수 코드(순서 의미 없음)

## 모델

코드는 `src/train.py` 하나이고 모델 종류와 파라미터는 각 실험의 `config.yaml`에만 둔다. 실행은 `uv run python src/train.py exp/<exp_id>/config.yaml`.

- LightGBM: CPU 8스레드, valid fold AUC로 early stopping 200
- XGBoost: GPU(cuda) hist, `enable_categorical`, valid fold AUC로 early stopping 200
- CatBoost: GPU, AUC(GPU 미지원이라 CPU에서 5 iter마다 계산)로 early stopping 200
- RandomForest: sklearn, early stopping 없음
- 앙상블: 멤버의 `oof.npy`/`pred.npy`를 `src/blend.py`로 결합. 재학습 없음

early stopping을 valid fold로 하므로 OOF AUC는 약간 낙관적이다. 모든 실험이 같은 방식이라 실험 간 비교에는 영향이 없다.

## 현재 상태

- best: `006-ens-3model` (진행중) — 단일 모델 best는 `002-xgb-base` (진행중)
- 기준: `001-lgbm-base`
- 변동폭: 0.00014 — `001-lgbm-base` seed 42/43/44의 OOF AUC 표준편차(ddof=1). 1 run 1.3분 < 15분이라 3-seed 방식. folds.csv는 고정하고 모델 seed만 바꿨다
- LB: `006-ens-3model` 제출함 (수치는 `exp/ensemble.md`). (OOF, LB) 쌍 1개

## 다음 후보

- [ ] OOF 차이가 뚜렷한 실험(예: `004-rf-base`, `001-lgbm-base`) 추가 제출로 (OOF, LB) 쌍 4~5개 확보 — CV-LB 패턴 판정용
- [ ] OOF 가중치 최적화 블렌딩 (ensemble) — RF를 작은 가중치로 넣으면 기여하는지도 함께 확인
- [ ] XGBoost 추가 시드 (model) — `002` 개선이 변동폭 밖인지 재확인
- [ ] CatBoost depth·lr 조정 (model) — best iteration이 578~1082로 수렴 여유
- [ ] 원본 데이터(Credit Card Fraud Detection 2026) 병합 (data)
- [ ] 범주 상호작용·비율 파생 피처 (feature)
