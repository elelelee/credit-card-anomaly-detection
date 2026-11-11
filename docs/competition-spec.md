# 대회 스펙

확인하지 못한 항목은 지우지 말고 `미확인 — 확인 필요`로 남긴다. 빈칸으로 두면 확인했는지 안 했는지 구분되지 않는다.

출처: 대회 페이지 Overview · Data · Rules · Leaderboard 탭 (2026-11-11 확인).

## 기본 정보

| 항목 | 값 |
|---|---|
| 대회명 | Predicting Credit Card Fraud (Playground Series - Season 6 Episode 11) |
| 플랫폼 | Kaggle (Playground Prediction Competition, 상품은 굿즈 · 포인트/메달 없음) |
| 대회 URL | https://www.kaggle.com/competitions/playground-series-s6e11 |
| 과제 유형 | 테이블 이진분류 (타깃 `is_fraud`) |
| 데이터 규모 (train/test 행 수) | 미확인 — 확인 필요 (sample_submission.csv 8.4 MB, test id가 699960부터 시작) |

데이터 출처: 합성 데이터이며 "inspired by the Credit Card Fraud Detection 2026" 원본 데이터셋에서 생성됐다. 피처 분포는 원본과 비슷하지만 완전히 같지는 않다 (Data 탭 문구). 원본: https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026

## 평가지표

- 지표명: ROC AUC
- 정확한 정의: "Submissions are evaluated on area under the ROC curve between the predicted probability and the observed target." (Overview > Evaluation)
- 평균 방식: 해당 없음 (이진분류 단일 AUC)
- 입력 형태: 확률 (`is_fraud`에 대한 예측 확률). AUC는 순위 기반이라 값의 크기는 순서에만 영향을 준다
- 구현 위치: `src/metric.py`
- 검증 여부: 미검증 — 완전 예측·상수 예측으로 확인 필요

## 제출

| 항목 | 값 |
|---|---|
| 파일 형식 | CSV, 헤더 포함 |
| 컬럼명 | `id,is_fraud` |
| 행 수 | test.csv의 행 수와 같음 (정확한 값은 미확인 — 확인 필요) |
| ID 순서 요구 | 미확인 — 확인 필요 (sample_submission의 id 순서를 따르는 것이 안전) |
| 인코딩 | 미확인 — 확인 필요 (UTF-8로 가정하지 말고 sample_submission으로 확인) |
| 일일 제출 제한 | 10회 ("You may submit a maximum of ten (10) Submissions per day.") |
| 총 제출 제한 | 별도 명시 없음 (일일 제한만 있음) |
| 최종 선택 제출 개수 | 2개 ("You may select up to two (2) Final Submissions for judging.") |

예시 (Overview > Evaluation):

```
id,is_fraud
699960,0.3
699961,0.9
699962,0.2
```

## 허용 범위

| 항목 | 허용 여부 | 근거 (규정 문구/URL) |
|---|---|---|
| 외부 데이터 | 허용 | Rules 2.6.a: 공개되어 있고 모든 참가자가 비용 없이 똑같이 접근할 수 있어야 함 |
| 사전학습 가중치 | 허용 | Rules 2.6.b: "The use of external data and models is acceptable unless specifically prohibited by the Host." |
| 사전학습 모델 라이선스 제한 | 오픈소스는 OSI 승인 라이선스이면서 상업적 사용을 막지 않아야 함 | Rules 2.6.c (Use of Open Source) |
| 코드 공개 의무 | 우승자 라이선스 없음. 팀 밖과 비공개로 코드를 공유하는 것은 금지(포럼에 전체 공개는 가능) | Rules 1.6 WINNER LICENSE TYPE None, 2.5.d / 2.6.a |
| 추론 시간 제한 | 해당 없음 — CSV 업로드 대회 (코드 대회 표기 없음) | Overview > Submission File |
| 리소스 제한 (GPU/메모리) | 해당 없음 — CSV 업로드 대회 | 같음 |

팀은 최대 3명이고 팀 병합이 가능하다 (Rules 2.1.a).

## 테스트셋 구조

- public/private 비율: public 약 20% / private 약 80% ("This leaderboard is calculated with approximately 20% of the test data.")
- 분할 기준 (무작위 / 시간 / 그룹): 미확인 — 확인 필요
- private가 다른 기간·분포인지: 미확인 — 확인 필요
- test가 train보다 미래인지: 미확인 — 확인 필요 (데이터 확보 후 EDA.md에서 확인)
- train/test ID 교집합 유무: 미확인 — 확인 필요

분할 기준이 시간이면 public 점수에 맞춰 튜닝하는 것이 위험하다. `docs/cv-lb-diagnosis.md` 3-2절 참조.

public LB 상위권이 매우 촘촘하다: 2026-11-11 기준 1위 0.95369이고, 30위까지 0.0003 안에 들어 있다. public은 test의 20%뿐이라 public 순위 차이 상당수가 노이즈다.

## 데이터 구조 (요약)

상세 관찰은 `EDA.md`에 있다. 여기에는 대회 페이지에 명시된 것과 한 줄 요약만 둔다.

- 데이터 규모: 미확인 — 확인 필요
- 한 행의 단위: 미확인 — 확인 필요 (카드 거래 1건으로 추정되지만 데이터를 보고 확인)
- 그룹 축 / 시간 축 유무: 미확인 — 상세는 `EDA.md`

## 일정

마감은 모두 해당 날짜 23:59 UTC 기준이다 (한국 시간으로는 다음 날 08:59).

| 마감 | 날짜 | 남은 일수 (2026-11-11 기준) |
|---|---|---|
| 팀 병합 | 2026-11-30 (최종 제출 마감과 같은 날) | 19 |
| 최종 제출 | 2026-11-30 | 19 |
| 최종 제출 선택 | 미확인 — 확인 필요 (별도 표기 없음) | |

## 결정 기록

주요 결정을 누적한다. 같은 논의를 반복하지 않기 위한 기록이다. 순서는 표의 행 순서로 충분하다.

| 결정 | 근거 |
|---|---|
| 파이프라인 3개를 병행: `01-gbdt`, `02-linear`, `03-nn` | 모델 계열이 다르면 예측 상관이 낮아 앙상블 여지가 생긴다 |
| 실험 축 7개: data, feature, encoding, model, objective, training, ensemble | 세팅 때 사용자가 확정 |
| 대표 점수는 전체 OOF AUC(소수 5자리)로 하고, fold별 AUC도 같이 기록한다 | AUC는 순위 기반이라 fold 평균과 전체 OOF 값이 다르다. LB 차이가 다섯째 자리에서 갈린다 |
| 분할 산출물은 `folds.csv` (id, fold) | 행 순서가 바뀌어도 id로 맞출 수 있다 |
| Kaggle Notebook 대신 로컬 노트북에서 학습한다 (uv + Python 3.12) | CPU 코어가 Kaggle의 2배라 GBDT 반복이 빠르고, `exp/` 산출물이 로컬에 남아 git으로 관리된다 |
