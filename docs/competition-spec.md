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
| 데이터 규모 (train/test 행 수) | train 699,960 / test 299,984 (2026-11-11 데이터로 확인) |

데이터 출처: 합성 데이터이며 "inspired by the Credit Card Fraud Detection 2026" 원본 데이터셋에서 생성됐다. 피처 분포는 원본과 비슷하지만 완전히 같지는 않다 (Data 탭 문구). 원본: https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026

## 평가지표

- 지표명: ROC AUC
- 정확한 정의: "Submissions are evaluated on area under the ROC curve between the predicted probability and the observed target." (Overview > Evaluation)
- 평균 방식: 해당 없음 (이진분류 단일 AUC)
- 입력 형태: 확률 (`is_fraud`에 대한 예측 확률). AUC는 순위 기반이라 값의 크기는 순서에만 영향을 준다
- 구현 위치: `src/metric.py`
- 검증 여부: 검증됨 (2026-11-11) — 완전 예측 1.0, 상수 예측 0.5, 역순 0.0, 일반·동점 사례 0.75가 손계산과 일치. `python src/metric.py`로 재확인

## 제출

| 항목 | 값 |
|---|---|
| 파일 형식 | CSV, 헤더 포함 |
| 컬럼명 | `id,is_fraud` |
| 행 수 | 299,984 (test.csv와 같음) |
| ID 순서 요구 | 규정 명시 없음. sample_submission은 test.csv와 같은 id 오름차순이므로 그 순서로 낸다 |
| 인코딩 | sample_submission 기준 ASCII, BOM 없음, 줄바꿈 LF |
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
- 분할 기준 (무작위 / 시간 / 그룹): 미확인 — 확인 필요 (규정 표기 없음. 데이터에 그룹·시간 축이 없고 adversarial AUC 0.50049라 무작위로 추정)
- private가 다른 기간·분포인지: 미확인 — 확인 필요
- test가 train보다 미래인지: 해당 없음 — 절대 시각 컬럼이 없다 (`EDA.md` 시간 축)
- train/test ID 교집합 유무: 없음 — id 범위가 겹치지 않고 개체 ID 컬럼이 없다

분할 기준이 시간이면 public 점수에 맞춰 튜닝하는 것이 위험하다. `docs/cv-lb-diagnosis.md` 3-2절 참조.

public LB 상위권이 매우 촘촘하다: 2026-11-18 기준 1위 0.96003, 2위 0.95884, 3위 0.95648이고, 6위(0.95504)부터 약 50위(0.95446)까지는 0.0006 안에 들어 있다. 2,133팀 중 우리는 969위(0.95047)다. 0.9542~0.9548 띠는 공개 노트북의 파일을 그대로 내거나 조금 옮긴 것이다(같은 점수 0.95465가 9팀) — 공개된 예측 파일들을 섞고, 제출 점수로 public 행에 맞춰 가중치를 옮긴 것(공개 노트북 "Top Public, Fully Explained"가 스스로 그렇게 밝히고 private에서 대부분 사라질 것으로 추정한다). 그 바탕의 공개 단일 모델은 우리보다 높다: 공개 RealMLP 노트북(yekenot, 같은 StratifiedKFold 5·seed 42)이 OOF 0.95002~0.95031·LB 0.95119~0.95152이고, 공개 OOF 묶음에는 GBDT bag 0.9515, MLP bag 0.9512, 행을 글로 풀어 쓴 언어 모델 0.9504, 그 스택의 nested OOF 0.9526이 있다(공개 노트북에 적힌 수치, 우리가 재현한 것이 아니다). 공개 노트북 "Deep EDA | 7-Model Blend"는 단독 XGBoost의 OOF를 원본 피처 0.94727 → 정수부·소수부 target encoding 0.94947 → 값 그대로의 target encoding 추가 0.95018 → 그룹 평균 대비 편차 추가 0.95029(LB 0.95101)로 적었고, 단독 GLM OOF 0.95033(LB 0.95005), 공개 GPT-2 예측을 섞은 7개 모델 순위 평균 OOF 0.95159(LB 0.95169)를 적었다. 그 GLM의 출처("GLM CatBoost Bag Fraud")는 모든 컬럼의 값 그대로와 digit key 42개(연속형 6개 × cent·integer·tens·tenths·leading1·leading2·length)의 logit target encoding을 넣은 로지스틱 회귀다. 원본 피처 XGBoost는 우리 `031`과 같은 수준이라 분할·모델은 비슷하고, 차이는 입력 표현에서 나는 것으로 본다(추론). public은 test의 20%뿐이라 public 순위 차이 상당수가 노이즈다. public은 약 6만 행·양성 약 1,000건이라 한 모델의 public AUC는 표준오차가 약 0.0035다 (`006-ens-3model` OOF로 DeLong 추정). 다만 같은 public 행으로 매긴 두 모델의 점수 차이는 서로 상관돼 있어 이보다 덜 흔들린다.

## 데이터 구조 (요약)

상세 관찰은 `EDA.md`에 있다. 여기에는 대회 페이지에 명시된 것과 한 줄 요약만 둔다.

- 데이터 규모: train 699,960 × 26 / test 299,984 × 25, 결측 0
- 한 행의 단위: 카드 거래 1건. 카드·고객 ID 없음
- 그룹 축 / 시간 축 유무: 둘 다 없음 → `folds.csv` v1은 StratifiedKFold 5 (seed 42). 상세는 `EDA.md`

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
| 로컬 검증(전체 OOF AUC)을 계속 신뢰한다 (2026-11-12) | `docs/cv-lb-diagnosis.md` 패턴 A. (OOF, public LB) 쌍 5개(`006`, `030`, `033`, `039`, `042`), Spearman 1.0으로 순서가 모두 같다. LB − OOF는 +0.00047, +0.00021, +0.00027, +0.00073, +0.00121로 상수는 아니고, 합성 흔적 피처를 넣은 `039`·`042`에서 LB 상승폭이 OOF의 약 2배였다(방향은 같음). 5개 모두 앙상블·스태킹이라 OOF 범위가 0.9467~0.9487로 좁다. public/private 분할 기준은 미확인 |
| 로컬 검증을 계속 신뢰한다 — OOF와 LB 방향이 처음 엇갈렸으나 노이즈 범위 (2026-11-13) | `docs/cv-lb-diagnosis.md` 0절. `063-stack-tabm-fe`가 `043` 대비 OOF +0.00031(5/5 fold)인데 public LB −0.00012(0.95011 vs 0.95023). OOF에서 public 크기(59,997행) 무작위 부분 400개로 잰 063 − 043 짝 차이의 표준편차가 0.00030이라 −0.00012 이하가 나올 확률 약 9% — public 하나로 가를 수 없는 크기다. (OOF, LB) 쌍 7개(`006`, `030`, `033`, `039`, `042`, `043`, `063`) Spearman 0.964로 패턴 A 유지. 이 크기(±0.0003)의 차이는 public LB로 판정하지 않는다 |
| 로컬 검증을 계속 신뢰하되, 멤버를 더해 얻은 OOF 개선은 test에서 절반쯤으로 본다 (2026-11-13) | `067-stack-realmlp`가 `043` 대비 OOF +0.00048(5/5 fold)인데 public LB 0.00000(둘 다 0.95023) — `063`에 이어 두 번째. public 크기 무작위 부분으로 잰 짝 차이 표준편차 0.00033, 0 이하 확률 약 5%. 원인 점검: 신경망 best epoch 선택 편향(062 곡선 +0.00014)과 멤버 test logit 압축(비 0.98)은 GBDT와 같은 수준이라 원인 아님. 스태킹끼리의 순위 상관이 test에서 더 높다(043–067 OOF 0.9946 → test 0.9973) — test 예측은 fold 모델 5개 평균이라 멤버가 서로 더 비슷해져, 멤버 추가로 생긴 차이가 test에서 약 절반으로 준다. 기대 이득을 절반으로 보면 LB 결과는 노이즈 안. 누출·분할 문제 근거 없음. (OOF, LB) 쌍 8개 Spearman 0.958, 패턴 A |
| 최종 제출 2개는 메인 줄기와 합성 흔적 보험 줄기로 나눈다 — 메인 `069-stack-prune`, 보험은 지금 `033-stack-l2-lr-shallow` (2026-11-13) | 합성 흔적 피처(소수 자릿수 `039`, 값별 사기율 target encoding `042`·`041`)는 public에서 OOF보다 크게 올랐다(039 LB +0.00101, 042 +0.00103). 그러나 private 80%에서도 라벨과의 관계가 같은지는 대회가 끝나야 안다. 사용자 우려: 대회 측이 누수나 데이터 특성에 맞춘 풀이를 막으려고 private를 다르게 구성했을 가능성. 확인된 것: private 행을 포함한 test 전체의 **피처** 구조는 train과 같다 — 자릿수 분포 차 0.14%p 이하, id 5구간 모두 같은 모양, adversarial AUC 0.50049(`EDA.md`). 피처를 다르게 만들었다면 여기서 드러났을 것이므로, 남는 위험은 private **라벨**만 다르게 생성된 경우다. 보험 줄기 033은 자릿수·target encoding·파생 피처 멤버가 모두 없다. 사용자 판단(2026-11-13): 자릿수까지는 괜찮고 target encoding은 더 따져 본다. 근거의 차이 — 자릿수는 사기가 아닌 행끼리도 세 컬럼의 0·4 지시변수가 서로 상관하고(행 단위 숨은 상태) 그 상관이 test에서도 같은 크기로 나타나, 라벨을 쓰는 생성 기제가 test에도 있다는 라벨 없는 증거가 있다(`EDA.md` `소수 자릿수`). target encoding은 train 라벨로 만든 값별 사기율이라 그런 확인이 없고, 이득의 일부가 원본 값 재사용 같은 값 단위 흔적에서 온다(`042` 해석). 따져 본 결과에 따라 보험 줄기를 자릿수는 쓰고 target encoding은 쓰지 않는 쪽(`039` 계열, LB 0.94885)으로 옮길 수 있다 |
| 보험 줄기를 `033-stack-l2-lr-shallow`에서 `080-stack-no-te`로 옮긴다 — 최종 제출 계획은 `069-stack-prune` + `080-stack-no-te` (2026-11-13) | target encoding을 따져 본 결과. (a) 라벨 없는 점검에서 target encoding의 전제 조건(값 겹침, 원본 값 재사용, TE 값 분포)이 test 전체와 id 5구간 모두 train과 같았다 — adversarial AUC 0.50040(`EDA.md` `target encoding 입력`). (b) 069에서 메타 target encoding은 이득이 0이고(`081`), target encoding 의존은 전부 멤버 입력에 있어 메인에서 일부만 빼는 중간 선택지는 없다. (c) 자릿수는 두고 train 라벨 target encoding만 뺀 080이 OOF 0.94828·LB 0.94907로, 033(0.94757·0.94784)과 039(0.94812·0.94885)보다 높다. 사용자 판단대로 자릿수는 안전하다고 보고 target encoding만 빼는 보험을 둔다. 보험을 고르면 포기하는 몫은 069 대비 OOF 0.00134·LB 0.00123이다 |
| 로컬 검증을 계속 신뢰한다 — 상위 묶음의 OOF·LB 역전은 짝 비교 노이즈 범위. 단 검증 fold로 epoch를 고른 신경망 멤버로 얻은 스태킹 OOF 개선은 그 편향을 없앤 재현 전까지 채택 근거로 쓰지 않는다 (2026-11-16) | `docs/cv-lb-diagnosis.md` 0·3절. `140-stack-new-members`가 `132-stack-meta-reg` 대비 OOF +0.00007(5/5 fold)인데 public LB −0.00018(0.95023 vs 0.95041). public 크기 무작위 부분 400개로 잰 짝 차이 표준편차 0.00020, −0.00018 이하 12%. 122 → 132에 이어 상위 묶음에서 OOF 상승·LB 하락인 둘째 쌍이다. (OOF, LB) 쌍 13개 Spearman 0.917로 패턴 A, 상위 7개만은 0.445(패턴 C-1: OOF 차이가 public 노이즈보다 작음). 원인 점검: 140에서 계수가 가장 큰 `134-mlpplr-fe`·`133-resnet-fe`는 학습률 고정이라 검증 지표가 epoch마다 흔들리고, 자기 best epoch가 다른 fold best 중앙값보다 검증 AUC +0.00027·+0.00035 높다(GBDT `136`·`047`은 +0.00002·+0.00001). 이 몫은 OOF에만 있고 test 예측에는 없다. 누출·분할 문제의 근거는 없다 |
| 메인 줄기를 `069-stack-prune`에서 `132-stack-meta-reg`로 옮긴다 — 최종 제출 계획은 `132-stack-meta-reg` + `080-stack-no-te`. 신경망 멤버가 섞인 스태킹 구조끼리는 멈춤 시점을 학습 fold 안 홀드아웃으로 고른 nested 멤버로 비교한다 (2026-11-17) | 2026-11-16 결정의 재현 조건을 채운 결과다. 멤버 41개를 `es_holdout: 0.1`로 다시 만들어(`165-nested-es`) 069·132·145 구조를 다시 쌓았다(`166`~`168`). 132 구조가 069보다 +0.00012로, 5개 fold 모두 높았다(원래 멤버로는 +0.00019, public LB +0.00011). 122 구조(167의 메타로 근사)도 132보다 5개 fold 모두 낮다. 140 계열의 132 대비 이득은 사라졌다(+0.00003 → −0.00002, 0/5). nested로 본 순서가 public LB 순서(132 > 069 > 140)와 처음 맞았다. 다만 nested 멤버는 학습 행이 90%라 OOF가 원래보다 평균 0.0005 낮고, 이 하락은 선택 편향보다 크다. 그래서 절대값은 쓰지 않고 같은 처리를 한 것끼리만 비교하며, 제출 파일은 원래 멤버로 만든 132(LB 0.95041)를 쓴다. 122(LB 0.95047)는 132와 test 순위 상관 0.9995라 짝이 되지 못하므로, 짝은 그대로 `080` |
| 이후 모든 1단계 학습은 nested로 한다 — early stopping·best epoch는 학습 fold 안 10% holdout(`es_holdout: 0.1`)으로 고르고, 점수를 매기는 fold는 예측에만 쓴다. 대조도 nested 결과로 한다 (2026-11-17) | 사용자 결정. 검증 fold로 멈춘 OOF의 낙관은 멤버마다 달라(곡선으로 잰 편향: 학습률 고정 신경망 +0.0003~+0.0005, GBDT 대부분 +0.0001 이하) 스태킹 구조 비교를 틀어지게 했다. 140 계열의 OOF 우위가 nested에서 사라진 것이 그 예다(`168`). `src/train.py`는 검증 셋으로 멈추는 모델(`VALID_SELECT`)의 config에 `es_holdout`이 없으면 학습을 시작하지 않는다. 2·3단계 메타는 이미 학습 행 안 holdout과 nested 가중치를 쓴다. 대가: 학습 행이 90%라 멤버 OOF가 이전보다 평균 0.0005 낮고, test 예측도 같은 90% 모델에서 나온다. 제출 파일에서 이 몫을 되찾는 refit(홀드아웃에서 정한 반복 수로 학습 fold 전체를 다시 학습)은 다음 후보다 |
| 멤버 실험은 두 질문으로 나눠 정리한다. 같은 모델·같은 입력에서 설정·입력·손실 하나를 바꾼 단독 비교는 판정해, 멤버로 넣을 판을 정한다. 멤버로서의 쓸모는 판정하지 않고, 어느 구성에서 기여가 얼마였는지 사실로 적은 `보류`로 둔다. 1단계 실험의 예측 파일은 쓰이지 않아도 지우지 않는다 (2026-11-17) | 사용자 결정. 멤버 기여는 같이 쓰는 멤버·메타 구성에 따라 바뀐다. 예: `139`는 140 구성에서 +0.00006 (5/5)이었지만 nested 168에서는 계수 0이었다. `132`의 멤버 10개는 하나씩 빼도 모두 ±0.00002 안이었다 — L1 메타가 비슷한 멤버 중 하나만 남겨, 빠진 자리를 다른 멤버가 넘겨받는다. 모델 계열 교체(ResNet·QDA·메타 모델 교체 등)도 한 입력·한 구성에서 본 결과로 기각하지 않는다. 그래서 `113`~`116`을 기각에서 보류(불리)로 돌렸다. 예측이 남아 있으면 구성을 바꿀 때 재학습 없이 몇 분 만에 다시 잴 수 있다(멤버당 약 8MB, `docs/cleanup-policy.md`) |
| 로컬 검증을 계속 신뢰한다 — `177`·`167` 쌍의 OOF·LB 역전도 짝 비교 노이즈 범위. 다만 상위 묶음에서 같은 방향의 쌍이 다섯째라, 스태킹 OOF 개선은 public으로 확인되지 않은 것으로 다룬다 (2026-11-17) | `docs/cv-lb-diagnosis.md` 0절. `177-stack-colgroup-nested`가 `167-stack-meta-reg-nested` 대비 nested OOF +0.00020(5/5 fold, logloss 5/5 하락)인데 public LB −0.00007(0.95022 vs 0.95029). public 크기 무작위 부분 1,000개로 잰 짝 차이 평균 +0.00021·표준편차 0.00023, −0.00007 이하 11%. 같은 날 잰 nested 멤버의 public 비용: 167이 132보다 −0.00012(학습 행 90%). OOF가 오르고 public이 내리거나 그대로인 상위 쌍: 063·067 대 043, 132 대 122, 140 대 132, 177 대 167. (OOF, LB) 쌍 전체의 Spearman은 다시 계산하지 않았다 |
