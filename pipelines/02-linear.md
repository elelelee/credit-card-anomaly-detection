# 02-linear

정규화 선형 모델(로지스틱 회귀)과 구간화·원핫 입력으로 `is_fraud` 확률을 예측하는 파이프라인. 규칙은 `CLAUDE.md`.

## 목적·가설

GBDT와 예측이 덜 겹치는 모델을 확보해 앙상블에 다양성을 더하는 것이 목적이다. 단독 AUC가 GBDT보다 낮아도, GBDT와의 예측 상관이 낮으면 존재 이유가 있다.

가설: 수치 피처를 구간화하고 원핫으로 펼치면 선형 모델도 비선형 관계를 상당 부분 잡는다. 그러면서 트리와는 다른 방식으로 오차를 내기 때문에 블렌딩했을 때 OOF AUC가 오른다.

## 입력 표현

- 사용 데이터: 대회 train만. 분할은 `folds.csv` v1
- 전처리: 고유값 30 초과 수치 열 8개(`amount_usd`, `hours_since_last_txn`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `velocity_score`, `merchant_risk_score`)는 학습 fold 분위수로 20구간 → 원핫. 나머지 16개(범주 5, bool 6, 저카디널리티 정수 5)는 값 그대로 원핫. 구간 경계와 원핫 수준은 학습 fold에서만 정한다
- 피처: 원본 24개. 상호작용 항 없음

## 모델

- LogisticRegression(C=1.0, lbfgs). 코드는 `src/train.py`의 `lr`이고 설정은 config.yaml(`n_bins`, `onehot_max_unique`, `params`)
- 반복 학습이 아니라 학습 곡선(`curves.png`)이 없다
- 역할: 단독 최고가 아니라 `01-gbdt`와 다르게 틀리는 스태킹 1단계 멤버

## 현재 상태

- best: `252-glm-pervalue` `glm_cnt` (진행중(멤버)) — 값·자릿수·GPT-2 토큰 키 84개 + 비가산 조합 키 + 공유 소수 토큰 사기율 + 키 값 빈도의 LR(`src/glm_boost.py`, megayak 공개 노트북의 레시피). `01-gbdt`의 GLM 시작 LightGBM `253`의 시작점이기도 하다. 채택된 best는 `052-lr-fe-keep` (채택) — `020-lr-base` (기준)와 fold별로 엇갈리는 차이다
- 줄기: `252-glm-pervalue` (고정: GLM 두 판 `glm`·`glm_cnt`. `01-gbdt`의 외부 예측 없는 작업 머리 `255`의 멤버이고, seed 평균판은 `256`에 있다), `052-lr-fe-keep` (고정: 이 파이프라인의 채택된 best. `01-gbdt`의 작업 머리 `167-stack-meta-reg-nested`와 채택 구조 `132-stack-meta-reg`의 멤버로 쓰인다. 멈춤 시점을 고르지 않는 모델이라 nested 판이 따로 없다)
- 변동폭: 0 — lbfgs가 결정적이라 seed 반복이 같은 결과를 낸다. 실험 비교는 fold별 짝 비교로 하고, 앙상블 수준의 비교는 `01-gbdt`의 변동폭을 쓴다

## 다음 후보

- [ ] logit target encoding만 넣은 GLM (model·encoding) — 공개 노트북의 plain GLM 구성: 표준화한 수치(금액·잔고·시간은 log), bool, 범주 원-핫에 모든 컬럼의 값 그대로와 digit key의 target encoding(logit, 표준화)을 더한 로지스틱 회귀. 구간화·스플라인이 없다. 공개 수치는 우리 `052`보다 크게 높다(`docs/competition-spec.md`). 우리 `052`는 구간화 LR에 고른 인코딩 열을 붙인 것이라 구성이 다르다. digit key에 해당하는 `numparts` 키는 `193`에서 동작과 효과를 확인했다(config `target_enc.key_groups`). 공개 쪽의 joint GLM(5번 이상 나온 값·digit key의 원-핫 + TE logit, L2 C=0.01)은 `01-gbdt` GLM 시작 부스팅의 시작점으로도 쓰인다
- [ ] 스태킹 1단계 멤버로 투입 (ensemble)
- [ ] 규제 C·구간 수 조정 (training)
- [ ] 주요 피처 상호작용 항 추가, 예: `cvv_retry_count` × 다른 위험 신호 (feature) — 트리와의 차이를 줄이므로 다양성과 맞바꾸게 된다
