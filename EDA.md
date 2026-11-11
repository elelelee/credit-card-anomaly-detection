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

## train / test 관계

### ID 교집합

0건. id 범위가 train 0~699959, test 699960~999943으로 겹치지 않고, 개체 ID가 없으므로 개체 단위 교집합은 정의되지 않는다.

### 분포 차이

범주형·bool 11개 모두 범주별 비율 차이가 0.25%p 이하 (예: `auth_method` No Authentication 9.58% vs 9.35%가 최대).

### adversarial validation

LightGBM(300 trees, 5-fold) AUC 0.50049. train과 test를 구분하지 못한다. 상위 gain 피처는 연속형 6개(`account_balance_usd`, `merchant_risk_score`, …)가 비슷한 값으로 나란해 특정 피처가 차이를 끌고 가지 않는다. → 무작위 분할(StratifiedKFold)이 타당하다.

## 타깃

### 분포

`is_fraud` 0: 688,271 / 1: 11,689. 값은 float(0.0/1.0)로 저장돼 있다.

### 불균형

양성 비율 1.670%. 5-fold면 fold당 양성 약 2,338건이라 RepeatedStratifiedKFold가 필요한 수준은 아니다.

## 결측·이상치

### 결측 패턴

train·test 모두 24개 피처 결측 0.

### 이상치

`amount_usd` 중앙값 27.25 / 최대 6,872.69, `account_balance_usd` 중앙값 1,382.74 / 최대 99,701.39로 오른쪽 꼬리가 길다. 트리 계열에는 처리 불필요, 선형·NN 파이프라인에서는 log 변환 후보.

## 원본 데이터와의 관계

train/test는 원본 데이터셋(Credit Card Fraud Detection 2026)을 바탕으로 만든 합성 데이터다. 원본을 학습에 섞을지 정할 근거가 되는 범주다.

### 원본 파일과 규모

원본 파일 구성, 행 수, 컬럼이 대회 데이터와 같은지.

### 분포 차이

피처별로 원본과 대회 train의 분포를 비교한 결과. 합성 과정에서 생긴 흔적(값이 몰리는 현상, 정밀도 차이 등)이 있는지.

### 타깃 비율

원본과 대회 train의 `is_fraud` 비율.

## 주요 변수 관찰

전 변수를 나열하지 않는다. 타깃과의 관계가 뚜렷하거나 처리가 필요한 것만 `###`으로 추가한다.

### cvv_retry_count

사기율이 값에 따라 급변한다: 0 → 0.93% (642,088건), 1 → 8.75% (55,942), 2 → 41.73% (1,905), 3 → 36% (25). 단일 피처로 가장 강한 신호.

### txn_count_last_24h

0 → 0.23%, 3 → 1.66%, 6 → 3.51%, 10 → 12.3%로 단조 증가. 9 이상은 452건뿐이라 꼬리 추정은 불안정하다.

## leak 후보

`docs/validation-design.md` 2절 체크리스트에 대응한다.

### ID·행 순서

corr(id, is_fraud) = -0.00064. id 10분위별 사기율 1.59%~1.73% (전체 1.67%). 행 순서에 타깃 정보 없음.

### 미래 정보

`prior_disputes`(과거 분쟁 수)는 이름상 거래 이전 정보다. 거래 이후에만 알 수 있는 변수는 보이지 않는다. `is_ai_generated_scam_attempt`는 사후 판정 라벨일 가능성이 있으나 test에도 있으므로 대회 안에서는 leak이 아니다.

### 메타데이터

CSV 3개뿐이고 파일 단위 메타데이터에 행별 정보가 없다.

## 열린 질문

- 원본 데이터(Credit Card Fraud Detection 2026)와 컬럼·분포가 얼마나 같은가. 아직 내려받지 않았다.

## 확인했으나 특이사항 없음

**이 범주만 누적한다.** 같은 확인을 반복하지 않기 위한 기록이다. 한 줄씩 적고 `###`을 만들지 않는다.

- `time_of_day_hour`별 사기율 1.44%~1.83%, `day_of_week`별 1.58%~1.78%: 전체 1.67% 근처로 주변분포상 신호 약함 (상호작용은 미확인)
