# EDA

데이터를 봐서 알아낸 것을 담는다. 대회가 정한 규칙은 `docs/competition-spec.md`에 있다.

**헤딩 규약**: `##`은 관찰 범주, `###`은 개별 관찰이며 `###`이 덮어쓰기 단위다. 새 관찰이 나오면 해당 `###` 내용을 교체한다. 기존 `###`에 해당하지 않으면 `###`을 새로 만들고, 기존 어느 범주에도 속하지 않으면 `##`을 추가한다.

아래 범주는 테이블 데이터 기준의 출발점이다. **데이터에 맞게 조정한다** — 시계열이면 정상성·계절성을, 이미지면 해상도·클래스별 샘플 수를 추가하고, 해당 없는 범주는 지운다. 개수를 맞추려고 관찰을 맞지 않는 슬롯에 넣지 않는다.

**시점 기반 헤딩을 만들지 않는다.** "추가 분석", "2차 EDA", "업데이트", "현황"처럼 언제 썼는지를 가리키는 이름은 반드시 누적되고 기존 슬롯과 중복된다. 헤딩 이름은 항상 관찰 대상을 가리켜야 한다. **헤딩에 속하지 않는 문단을 문서 끝에 붙이지 않는다.**

쓰기 전에 슬롯 목록을 본다.

    grep -n "^#\{2,3\} " EDA.md

각 항목에 **관측값**을 적는다. `확인함`, `문제 없음`은 채운 것이 아니다. 수치나 구체적 사실을 적는다. 아직 안 봤으면 비워 둔다.

이 문서의 관찰은 fold 설계의 근거가 된다. `docs/validation-design.md` 0절 참조.

---

## 데이터 개요

### 파일과 규모

| 파일 | 행 | 열 | 비고 |
|---|---|---|---|
| train.csv | 699,960 | 26 | id 0~699959, 피처 24 + `is_fraud` |
| test.csv | 299,984 | 25 | id 699960~999943 |
| sample_submission.csv | 299,984 | 2 | test와 id 순서 동일(오름차순). ASCII, BOM 없음, LF. 값은 train 사기율 상수 0.0167 |

피처 24개: 수치 13 (`amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes`), 문자열 범주 5 (`merchant_category` 12종, `card_type` 5, `auth_method` 5, `channel` 5, `device_type` 8), bool 6 (`is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`).

### 컬럼별 값 형태

컬럼별 공식 정의는 대회 Data 탭에도 원본 데이터 카드에도 없다. 의미는 이름에서 읽은 것이고, 이름이 암시하는 관계가 데이터에 실제로 있는지는 `변수 간 관계`에 적었다.

| 컬럼 | 형태 | train 범위 | test 범위 | train 고유값 |
|---|---|---|---|---|
| `amount_usd` | 연속, 소수 2자리 | 1.00 ~ 6,872.69 | 1.00 ~ 6,098.42 | 13,387 |
| `hours_since_last_txn` | 연속, 소수 2자리 | 0.01 ~ 51.98 | 0.01 ~ 51.87 | 3,633 |
| `distance_from_home_km` | 연속, 소수 2자리 | 0.00 ~ 57.93 | 0.00 ~ 60.47 | 4,365 |
| `account_balance_usd` | 연속, 소수 2자리 | 58.25 ~ 99,701.39 | 58.18 ~ 88,577.93 | 43,317 |
| `velocity_score` | 점수, 소수 1자리 | 0.0 ~ 72.9 | 0.0 ~ 73.6 | 666 |
| `merchant_risk_score` | 점수, 소수 1자리 | 0.0 ~ 100.0 | 0.0 ~ 100.0 | 950 |
| `txn_count_last_24h` | 정수 횟수 | 0 ~ 11 | 0 ~ 10 | 12 |
| `cvv_retry_count` | 정수 횟수 | 0 ~ 3 | 0 ~ 3 | 4 |
| `prior_disputes` | 정수 횟수 | 0 ~ 4 | 0 ~ 4 | 5 |
| `card_age_months` | 정수 | 25 ~ 73 | 24 ~ 72 | 49 |
| `customer_age` | 정수 | 18 ~ 81 | 18 ~ 81 | 64 |
| `time_of_day_hour` | 정수, 순환 | 0 ~ 23 | 0 ~ 23 | 24 |
| `day_of_week` | 정수, 순환 | 0 ~ 6 | 0 ~ 6 | 7 |

범주형 수준(train·test 집합 동일):

- `merchant_category` 12: Crypto Exchange, Electronics, Fuel, Gaming, Gift Cards, Groceries, Healthcare, Online Retail, Restaurants, Streaming, Travel, Utilities
- `card_type` 5: Amex, Discover, Mastercard, RuPay, Visa
- `auth_method` 5: 3D Secure, Biometric, No Authentication, OTP, PIN
- `channel` 5: ATM, Contactless, In-App, Online, POS
- `device_type` 8: ATM Machine, Android Phone, Mac, POS Terminal, Smart Watch, Tablet, Windows PC, iPhone
- bool 6개는 True/False 두 값

`customer_age`는 인접 나이끼리 건수가 크게 끊긴다: 21세 2.17% / 22세 0.44%, 29세 1.99% / 30세 0.20% / 31세 0.86%. 실제 인구 분포는 이렇게 끊기지 않으므로 합성 과정의 흔적으로 본다. test도 같은 모양이다(나이별 비율 상관 0.9988, 최대 차이 0.08%p). `card_age_months`는 47~48에 봉우리가 있는 단봉 분포이고 양 끝(25~29, 69~73)은 값마다 수십~수백 건이다. `day_of_week`의 0이 무슨 요일인지는 알 수 없다.

### 행의 단위

카드 거래 1건. 카드·고객·가맹점을 식별하는 ID 컬럼이 없다.

### 조인 키

`id` 하나. train/test/sample_submission 사이에서만 쓰인다.

## 구조

fold 설계에 직접 쓰이는 범주다.

### 그룹 축

없음. 개체 ID 컬럼이 없고, 24개 피처 전체가 같은 행이 train 안에 0건이라 피처 조합으로 개체를 재구성할 단서도 없다.

### 시간 축

절대 시각이 없다. `time_of_day_hour`(0~23)와 `day_of_week`(0~6)는 순환값이라 train/test 사이 선후 관계를 만들지 않는다. id 10분위별 사기율이 1.59%~1.73%로 평평해 id가 시간 순서를 담고 있다는 흔적도 없다.

### 계층

범주형 5개는 서로 독립된 속성이고 중첩 구조(지역 → 매장 등)는 없다.

### 중복 행

24개 피처 기준 완전 중복: train 0건, test 0건, test 행이 train에 그대로 나오는 경우 0건.

### fold 구성

`folds.csv` v1 기준. fold마다 139,992행, 양성 2,337~2,338건으로 사기율이 같다(타깃으로 stratify). 범주·bool 열의 수준별 비율은 fold 간 최대 0.5%p(`auth_method`) 이내, 수치 열 평균의 fold 간 범위는 표준편차의 0.013배 이내로 피처 구성도 고르다.

양성 안의 구성은 표본 크기만큼 흔들린다. 쉽게 잡히는 사기인 `cvv_retry_count > 0`의 비율이 fold 4 47.5% · 0 48.2% · 3 48.7% · 1 49.5% · 2 49.9%이고(양성 2,338건의 비율 표준오차 약 1%p 안), 이 순서가 `001-lgbm-base`의 fold AUC 순서와 정확히 같다. fold AUC 차이(std 약 0.003)는 분할 설계 문제가 아니라 fold마다 들어간 사기의 난이도 구성 차이로 본다.

## train / test 관계

### ID 교집합

0건. id 범위가 train 0~699959, test 699960~999943으로 겹치지 않고, 개체 ID가 없으므로 개체 단위 교집합은 정의되지 않는다.

### 분포 차이

범주형·bool 11개 모두 범주별 비율 차이가 0.25%p 이하 (예: `auth_method` No Authentication 9.58% vs 9.35%가 최대).

### adversarial validation

LightGBM(300 trees, 5-fold) AUC 0.50049. train과 test를 구분하지 못한다. 상위 gain 피처는 연속형 6개(`account_balance_usd`, `merchant_risk_score`, …)가 비슷한 값으로 나란해 특정 피처가 차이를 끌고 가지 않는다. → 무작위 분할(StratifiedKFold)이 타당하다.

### target encoding 입력

target encoding이 test에서 작동하는 전제 조건 — 값이 train에 나온 정도, 값 단위 신호를 만든 원본 값 재사용 — 은 test 전체와 id 순서 5구간 모두에서 train과 같다. test에 라벨이 없어 값별 사기율이 test에서도 맞는지는 볼 수 없고, 입력 쪽 구조만 본 것이다.

- 값 겹침: 고유값 30 초과 8열에서 값이 4/5 train에 나온 행의 비율이 train 검증 fold와 test가 소수 넷째 자리까지 같다(`account_balance_usd` 0.9743 vs 0.9741, test 구간 0.9737~0.9744; `amount_usd` 0.9937 vs 0.9937). 겹친 값의 train 등장 횟수 중앙값도 같다(잔고 61 vs 61, 금액 193 vs 193)
- 원본 값 재사용: 값이 원본 데이터셋에 있는 비율이 같다(잔고 0.8483 vs 0.8488, test 구간 0.8460~0.8513; 금액 0.9736 vs 0.9735). 값 단위 신호를 만든 생성 기제가 test에도 같은 비율로 있다
- target encoding 값 분포: 메타와 같은 방식(평활 200 logit) 18열을 train은 fold 밖, test는 가짜 fold 밖으로 만들어 구분하면 adversarial AUC 0.50040(train 반 대 반 기준선 0.50017), test 구간별 0.498~0.503, 고유값 많은 8열만 0.49990
- private는 test의 약 80%라, private 행의 입력 구조가 달랐다면 test 전체 AUC가 0.5보다 분명히 높았을 것이다. 남는 위험은 private 라벨만 다르게 생성된 경우다(`docs/competition-spec.md` 결정 기록)

## 타깃

### 분포

`is_fraud` 0: 688,271 / 1: 11,689. 값은 float(0.0/1.0)로 저장돼 있다.

### 불균형

양성 비율 1.670%. 5-fold면 fold당 양성 약 2,338건이라 RepeatedStratifiedKFold가 필요한 수준은 아니다.

## 결측·이상치

### 결측 패턴

NaN은 train·test 24개 피처 모두 0건이고, 문자열 컬럼의 빈 문자열도 0건이다. 결측 코드로 의심할 만한 값 몰림은 `경계값 몰림`에 적었다. 결측이 아니라 범위를 잘라낸 흔적으로 판단한다.

### 경계값 몰림

범위 끝 값에 건수가 몰린 컬럼. 계산된 값을 범위 안으로 잘라낸(clip) 흔적으로 본다. test에도 같은 비율로 있다(`velocity_score` = 0: test 20,927건, 6.98%).

| 값 | train 건수(비율) | 사기율 | 비고 |
|---|---|---|---|
| `velocity_score` = 0 | 48,499 (6.93%) | 0.04% | 바로 위 (0, 2] 구간은 6,809건 |
| `merchant_risk_score` = 0 | 1,631 (0.23%) | 0% (0건) | |
| `merchant_risk_score` = 100 | 216 (0.03%) | 12.5% | [99, 100) 구간 0건 |
| `hours_since_last_txn` = 0.01 | 1,678 (0.24%) | 4.53% | 최솟값 |
| `amount_usd` = 1.00 | 59 (0.01%) | 1.69% | 최솟값 |

`velocity_score` = 0을 결측 코드가 아니라 하한 절단으로 보는 근거는 둘이다. (1) 사기율이 0 쪽으로 줄어드는 추세를 그대로 잇는다: (10, 15] 0.83% → (5, 10] 0.61% → (2, 5] 0.30% → (0, 2] 0.23% → 0 0.04%. (2) 최근 활동이 적은 행에 몰린다: `txn_count_last_24h`가 0인 행의 51.7%, 1인 행의 25.1%가 0이고, 5 이상에서는 0건이다. 0인 행의 `hours_since_last_txn` 중앙값은 8.88로 나머지(4.49)의 약 2배다. 최근 활동으로 계산한 점수가 0 아래로 내려간 것을 0으로 자른 것과 맞는다(추론). 트리 계열에는 처리가 필요 없고, 선형·NN에서는 `velocity_score == 0` 지시변수가 후보다.

### 이상치

불가능한 값은 없다: 음수 0건, 시각 0~23, 요일 0~6, 나이 18~81, 점수 0~100, 횟수는 모두 정수.

IQR 규칙(Q1 − 1.5·IQR 미만, Q3 + 1.5·IQR 초과)은 이 데이터에 맞지 않는다. `cvv_retry_count`·`prior_disputes`는 IQR이 0이라 0이 아닌 값이 전부 이상치로 잡히고(8.27%, 14.51%), 오른쪽 꼬리가 긴 `amount_usd`(skew 7.0)는 10.11%가 잡힌다. log1p 변환 뒤에는 `amount_usd` 8.01%, `account_balance_usd` 0.50%, `distance_from_home_km`·`hours_since_last_txn` 0%다.

이상치로 잡힌 구간은 오류가 아니라 사기 신호를 담는다. 1.5·IQR 기준 이상치 대 나머지의 사기율: `cvv_retry_count` 9.85% vs 0.93%, `merchant_risk_score` 10.00% vs 1.51%, `velocity_score` 9.26% vs 1.62%, `txn_count_last_24h` 4.47% vs 1.66%, `amount_usd` 2.97% vs 1.52%. → 제거하거나 상한을 씌우지 않는다. `amount_usd`(중앙값 27.25 / 최대 6,872.69)와 `account_balance_usd`(중앙값 1,382.74 / 최대 99,701.39, skew 14.4)는 선형·NN 파이프라인에서 log 변환 후보다.

train과 test의 이상치 비율은 13개 수치 변수 모두 0.08%p 이내로 같다(예: `amount_usd` 10.11% vs 10.18%). train 범위 밖 test 값은 2건뿐이다(`card_age_months` 24 1건, `distance_from_home_km` 60.47 1건).

### 극단값 구간 사기율

몇몇 변수는 끝 구간의 사기율이 이웃 구간에서 끊긴다. 위쪽 끝(상위 0.1%)은 바로 아래 구간보다 낮다.

- `distance_from_home_km` > 51 km: 669건 중 사기 1건(0.15%). 전체 사기율이면 11.2건이 기대되고, 이항분포 P(X ≤ 1) = 1.6e-4다. 49~50 km 2.72%, 50~51 km 1.83%에서 끊긴다. 또 47~48 km 구간은 125건으로 양옆(1,859건 / 2,699건)보다 크게 적다
- `merchant_risk_score` > 89.4: 6.73%(45/669) vs 72.0~89.4 구간 12.17%
- `velocity_score` > 55.5: 6.59%(46/698) vs 46.1~55.5 구간 9.01%

아래쪽 끝에는 사기가 0건인 구간이 있다. 공개 노트북(daoviet, goodpjw2008 "Board Model")이 찾았고, 수치는 우리 train에서 다시 셌다.

- `merchant_risk_score` < 13.1: 12,736건(1.82%) 중 사기 0건. 13.1에 646건 중 3건(0.46%)이 있고, 12~14 구간 0.08%, 14~16 구간 0.14%로 줄다가 그 아래에서 0이 된다. 아래쪽 사기율을 0.03%로만 잡아도 약 4건이 기대되므로 0건일 확률은 약 2%다. 13.1의 사기 3건이 fold 0·3·4에 하나씩 있어, 4개 fold로 경계를 다시 정해도 다섯 fold 모두 13.1이 나온다. 원본 데이터에는 이 경계가 없다(13.1 미만 1,112건 중 사기 3건, 0.27%). 생성기가 만든 경계로 본다(추론). test에도 같은 비율로 있다(5,467건, 1.82%)
- `velocity_score` ≤ 4.1이고 `merchant_risk_score` ≤ 20(위 구간 제외): 6,051건 중 사기 0건, test 2,609건. 이웃 칸은 0이 아니다: velocity ≤ 4.1·risk 20~30은 0.027%(5/18,757), velocity 4.1~10·risk 13.1~20은 0.078%(5/6,402). 그 사이의 사기율(약 0.01~0.03%)이면 0.6~1.8건이 기대되어 0건은 우연으로도 흔하다(15~55%). 두 변수의 10분위 칸을 모두 훑어 찾은 칸이라 선택 효과도 크다. 원본은 178건 중 0건

여러 구간을 본 뒤 고른 결과라 p값은 낙관적이다. 원본 데이터의 범위 밖으로 생성된 값에서 타깃과의 관계가 약해진 합성 흔적일 수 있다(추론). 원본의 변수별 최댓값과 비교해 확인한다(`열린 질문`).

## 원본 데이터와의 관계

train/test는 원본 데이터셋(Credit Card Fraud Detection 2026)을 바탕으로 만든 합성 데이터다. 원본을 학습에 섞을지 정할 근거가 되는 범주다.

### 원본 파일과 규모

`data/raw/original/credit_card_fraud_2026.csv` 1개(2.75 MB, Kaggle `uditjain13/credit-card-fraud-detection-2026`, CC0), 20,000행 × 26열, 결측 0. 대회 train(699,960행)의 약 1/35이다. id 컬럼 이름은 `transaction_id`이고 나머지 25개 컬럼은 대회 데이터와 이름·종류가 같다. 작성자 설명상 NumPy로 생성한 완전 합성 데이터다. 원본 행이 대회 train·test에 그대로 나오는 경우 0건, 원본 내부 중복 0건.

### 분포 차이

원본과 대회 train은 쉽게 구분된다: adversarial AUC 0.89977(대회 train 10만 행 vs 원본 2만 행, LightGBM 5-fold). 대회 train과 test 사이(0.50049)와 대조적이다.

- 수치 KS 통계량이 큰 순: `amount_usd` 0.383(중앙값 대회 27.25 / 원본 57.51), `account_balance_usd` 0.188(1,382.74 / 2,007.68, 최대 99,701 / 127,126), `distance_from_home_km` 0.159(10.22 / 15.50, 최대 57.93 / 216.19), `hours_since_last_txn` 0.113(최대 51.98 / 87.05), `prior_disputes` 0.101. `day_of_week` 0.005, `time_of_day_hour` 0.017은 같다
- 범주·bool 비율 차이가 큰 순(대회 → 원본): `is_new_merchant` True 15.25% → 23.0%, `card_type` Visa 49.29% → 42.08%, `device_type` Android Phone 33.92% → 27.52%, `used_vpn` True 3.38% → 8.8%, `channel` Online 39.14% → 34.05%, `merchant_category` Online Retail 22.16% → 17.08%, `is_foreign_transaction` True 1.73% → 6.2%
- 대회 데이터는 원본을 복제한 것이 아니라 분포가 꽤 옮겨진 합성이다. 금액·거리·잔고의 꼬리가 원본에서 더 길다

### 타깃 비율

원본 339/20,000 = 1.695%, 대회 train 1.670%.

### 타깃과의 관계

- `cvv_retry_count`별 사기율(대회 / 원본): 0 → 0.93% / 0.92%, 1 → 8.75% / 4.65%, 2 → 41.73% / 16.14%, 3 → 36.0% / 13.3%. 재시도가 있을 때 원본의 사기율이 대회의 절반 이하로, 신호가 원본에서 약하다
- 대회 train 전체로 학습한 얕은 LightGBM(리프 7개, 700 trees)의 원본 AUC 0.93861. 같은 모델을 원본만으로 5-fold 학습한 원본 OOF AUC 0.91982, 원본 전체로 학습해 대회 train에 적용한 AUC 0.9167
- 대회 데이터로 배운 구조가 원본에서도 통한다(0.939). 원본의 행 수가 적어 원본만으로는 구조를 덜 배운다. 그대로 섞으면 분포·사기율 차이가 노이즈로 들어갈 수 있어 원본 여부 표시 피처를 함께 쓰는 변형을 비교한다

## 변수 간 관계

### 이름상 연결돼 보이지만 독립인 조합

- `channel` × `device_type`: 모든 채널에서 기기 비율이 같다. ATM 채널도 Android Phone 34.7%, ATM Machine 2.8%다(다른 채널의 ATM Machine 비율 2.9~3.1%)
- `channel` × `auth_method`: 채널과 무관하게 비율이 같다. Online에서도 PIN이 22.1%다
- `is_foreign_transaction` × `distance_from_home_km`: 해외 거래 거리 중앙값 10.18 km, 국내 10.22 km. 99분위도 48.12 vs 47.68 km
- `used_vpn`: 대면 채널(ATM·POS·Contactless)에서도 3.32~3.43%로 Online(3.37%)과 같다

실제 결제라면 불가능한 조합(ATM 인출인데 기기가 Mac 등)이 흔하다. 생성할 때 각 컬럼을 따로 뽑은 것으로 본다(추론). 이런 조합의 불일치를 이상 징후 피처로 만드는 것은 근거가 없다.

### 서로 연결된 변수

- `velocity_score`: Spearman 상관이 `txn_count_last_24h`와 0.61, `hours_since_last_txn`와 −0.44다. 다른 수치 변수와는 |ρ| ≤ 0.02다
- `merchant_risk_score`: 업종별 평균이 다르다. Restaurants·Fuel·Travel·Groceries·Online Retail·Utilities·Streaming·Healthcare는 32.1~33.1, Electronics 49.4, Gaming 55.0, Gift Cards 64.2, Crypto Exchange 73.6. `amount_usd`와 ρ = 0.15
- `ip_country_mismatch`: `is_foreign_transaction` True에서 29.2%(3,531/12,098), False에서 1.13%
- `billing_shipping_mismatch`: Online 2.81%, 나머지 채널 0.23~0.41%
- `is_ai_generated_scam_attempt`: Online 0.62%, In-App 0.57%, ATM·POS·Contactless 0.03~0.04%
- 위에 적지 않은 수치 변수 쌍은 모두 |ρ| ≤ 0.02다

## 주요 변수 관찰

전 변수를 나열하지 않는다. 타깃과의 관계가 뚜렷하거나 처리가 필요한 것만 `###`으로 추가한다.

### cvv_retry_count

사기율이 값에 따라 급변한다: 0 → 0.93% (642,088건), 1 → 8.75% (55,942), 2 → 41.73% (1,905), 3 → 36% (25). 단일 피처로 가장 강한 신호.

### txn_count_last_24h

0 → 0.23%, 3 → 1.66%, 6 → 3.51%, 10 → 12.3%로 단조 증가. 9 이상은 452건뿐이라 꼬리 추정은 불안정하다.

### 소수 자릿수

소수 2자리 연속형 4개는 특정 자리 숫자에 따라 사기율이 다르고, 네 컬럼의 모양이 같다 — 0·4에서 높고 6에서 낮다(1~3도 대체로 낮다).

| 컬럼 (자리) | 0 | 4 | 6 | 10개 숫자 범위 |
|---|---|---|---|---|
| `hours_since_last_txn` (소수 첫째) | 2.20% | 1.92% | 1.27% | 1.27~2.20% |
| `amount_usd` (소수 첫째) | 1.90% | 1.92% | 1.48% | 1.48~1.92% |
| `distance_from_home_km` (소수 첫째) | 1.94% | 1.81% | 1.48% | 1.48~1.94% |
| `account_balance_usd` (십의 자리) | 2.09% | 1.98% | 1.47% | 1.47~2.09% |

- 값 크기와 무관하게 고정된 소수 위치에 붙는다. `hours_since_last_txn` < 10과 ≥ 10 모두 소수 첫째 자리에서 같은 모양이고, 유효숫자 셋째 자리로 바꿔 보면 사라진다. `account_balance_usd`만 소수 첫째 자리에서 약하고 십의 자리에서 뚜렷하다
- 특정 값이 아니라 자리에 붙는다. `hours_since_last_txn` 정수부 1~9 아홉 구간 각각에서 자릿수 빈도는 제각각이지만(정수부 3: 숫자 8이 18.1%, 9가 3.5%), 사기율은 아홉 구간 모두 0이 6보다 높다(예: 정수부 4에서 2.6% vs 0.8%). 둘째 자리(센트)는 첫째 자리보다 약하지만 0은 아니다 — 컬럼별 사기율 범위가 hours 1.49~1.81%, amount 1.51~1.79%, distance 1.48~1.79%, 잔고 1.59~1.75%이고(숫자당 5.6만 건 이상, 표준오차 약 0.05%p), 숫자 2는 네 컬럼 모두 전체 평균 아래(1.48~1.60%), 7은 네 컬럼 모두 평균 위(1.69~1.81%)다. hours·amount·distance의 소수 두 자리(00~99)별 사기율은 `041-xgb-fe-all`에서 난수 열보다 많이 쓰인 피처다
- 원본에는 없다. 원본의 자릿수 분포는 균등하고(자리별 9.2~10.4%), 원본 사기 행에도 0·4 높음/6 낮음 모양이 없다. 대회 자릿수 분포는 비균등하다(hours 소수 첫째 자리 9가 6.9%, 5가 11.9%, 잔고 십의 자리 0이 7.4%, 8이 12.7%). 연속값을 뽑아 반올림하면 이렇게 될 수 없으므로, 대회 생성기가 숫자를 이산 단위로 만들었다
- 대회 값은 원본에 있던 값을 그대로 재사용한다(행 일치는 0건). 원본 고유값과 정확히 일치하는 대회 행 비율을 값을 1~7센트 옮겼을 때의 일치율(우연 수준)과 비교하면 `account_balance_usd` 84.8% vs 6.0~7.9%, `amount_usd` 97.4% vs 77.7~78.4%다. `hours_since_last_txn`·`distance_from_home_km`는 옮겨도 96~98%가 일치해 값 범위가 좁아 판별할 수 없다
- 재사용은 값 단위이고 원본 행 단위의 연결은 거의 없다. 잔고가 원본에서 한 번만 나오는 값과 일치하는 대회 행(74.1%)에서 그 원본 행의 다른 컬럼이 대회 행과 같은 비율은 원본 행을 무작위로 섞었을 때와 같다(`amount_usd` 0.02% vs 0.01%, `cvv_retry_count` 77.0% vs 77.0%, `card_type` 34.3% vs 34.0%). `merchant_category`만 15.5% vs 11.9%로 우연보다 높다. 그 원본 행이 사기인 대회 행 9,621건의 사기율은 2.09%로 나머지(1.66%)보다 조금 높다. 원본에서 그 값의 사기율을 대회 행에 붙여도 타깃을 가르지 못한다 — 일치 행에서의 단독 AUC가 `amount_usd` 0.500, `distance_from_home_km` 0.498, `account_balance_usd` 0.502, `hours_since_last_txn` 0.522다
- 행마다 숨은 상태가 있다. 사기가 아닌 행만 봐도 hours·amount·distance의 첫째 자리 ∈ {0, 4} 지시변수끼리 상관이 0.006~0.009다(표준오차 0.0013). test에서도 0.007~0.011이고, 원본에서는 0과 구별되지 않는다. 라벨을 거치지 않는 연결이므로, 생성기 안의 행 단위 상태가 세 컬럼의 자릿수와 사기 라벨에 함께 영향을 준 것으로 본다(추론). 잔고 십의 자리는 이 셋과 상관이 없다. `merchant_risk_score`·`velocity_score`의 첫째 자리는 서로 상관이 0.02로 따로 묶여 있지만 사기와 무관하다
- 네 컬럼 효과는 더해진다. 첫째 자리(잔고는 십의 자리)가 0·4인 컬럼 개수 0 → 1.38%, 1 → 1.72%, 2 → 2.15%, 3 → 2.39%, 4 → 3.55% (1,238건). {0, 4}는 같은 데이터를 보고 고른 값이라 이 증가폭은 낙관적이다
- test의 자릿수 분포는 train과 같다(자리별 비율 최대 차이 0.14%p)
- id 구간과 무관하다. train id 5구간 모두에서 첫째 자리 0·4의 사기율이 6보다 높다(hours·amount·distance 합산 1.92~2.02% vs 1.33~1.51%, 잔고 십의 자리 1.94~2.13% vs 1.41~1.57%). test id 5구간에서도 0·4 비율이 train과 0.5%p 이내로 같고, 컬럼 간 상관이 모든 구간에서 양수다(0.0046~0.0111)
- 값의 크기와 무관한 신호라 트리가 원값 분할로 잡기 어렵다. `033-stack-l2-lr-shallow` OOF로 봐도 자릿수별 과소·과대 예측이 같은 모양으로 남는다

## leak 후보

`docs/validation-design.md` 2절 체크리스트에 대응한다.

### ID·행 순서

corr(id, is_fraud) = -0.00064. id 10분위별 사기율 1.59%~1.73% (전체 1.67%). 행 순서에 타깃 정보 없음.

### 미래 정보

`prior_disputes`(과거 분쟁 수)는 이름상 거래 이전 정보다. 거래 이후에만 알 수 있는 변수는 보이지 않는다. `is_ai_generated_scam_attempt`는 사후 판정 라벨일 가능성이 있으나 test에도 있으므로 대회 안에서는 leak이 아니다.

### 메타데이터

CSV 3개뿐이고 파일 단위 메타데이터에 행별 정보가 없다.

## 열린 질문

- `극단값 구간 사기율`의 역전과 `customer_age`의 끊긴 분포가 합성 흔적인가. 원본 파일은 받았으나(`원본 데이터와의 관계`) 이 두 항목은 아직 비교하지 않았다
## 확인했으나 특이사항 없음

**이 범주만 누적한다.** 같은 확인을 반복하지 않기 위한 기록이다. 한 줄씩 적고 `###`을 만들지 않는다.

- `time_of_day_hour`별 사기율 1.44%~1.83%, `day_of_week`별 1.58%~1.78%: 전체 1.67% 근처로 주변분포상 신호 약함 (상호작용은 미확인)
- 소수 1자리 점수의 자릿수: `merchant_risk_score` 소수 첫째 자리별 사기율 1.53~1.83%, `velocity_score`(0 절단 행 제외) 1.67~1.93%로 `소수 자릿수`의 0·4 높음/6 낮음 모양이 없고, `033-stack-l2-lr-shallow` OOF 잔차에도 자릿수 신호가 없다. `cvv_retry_count`는 0~3 한 자리 정수라 자릿수 분해가 값 자체다
- 자릿수 밖의 합성 흔적 후보: id를 2~1000으로 나눈 나머지 18종, id 순서로 바로 앞 행과 범주·자릿수가 같은지, 연속형 값을 3~13으로 나눈 나머지, 맨 앞 숫자, 자릿수 개수, 컬럼 간 자릿수 차 — 단독·쌍 조합 모두 `043-stack-fe-member` OOF 잔차를 fold 밖에서 줄이지 못한다(27,735개 키 중 최고 4.7, 난수 키 범위 안. 기준을 `033`으로 바꾸면 알려진 자릿수 신호는 55~107로 잡힌다. `044-xgb-te-screen`)
