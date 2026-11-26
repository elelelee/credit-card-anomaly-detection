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

public LB 상위권이 매우 촘촘하다: 2026-11-25 기준 2,965팀, 1위 0.97051, 10위 0.95817, 20위 0.95597이고, 20위부터 약 290위까지 약 270팀이 0.9555~0.9557에 몰려 있다(아래 `공개 노트북 방법`의 board 사슬). 0.9526 이상 728팀, 우리 best 제출 211(0.95237)은 약 788위, 275(0.95172)는 약 919위 수준이다. 0.9574 위쪽(11-23에 이미 10위 0.95739)은 공개 노트북으로 설명되지 않는다. 11-18에는 1위 0.96003, 6위(0.95504)부터 약 50위(0.95446)까지가 0.0006 안이었다. 0.9542~0.9548 띠는 공개 파일을 public 행에 맞춰 옮긴 것이다. 점수가 알려진 공개 제출 파일 하나하나를 public 라벨에 대한 선형 방정식으로 보고(2026-11-18 기준 방정식 125개), 그 방정식이 오른다고 예측하는 방향으로 멤버 가중치를 옮긴다 — 공개 노트북 "LM Ladder"(goodpjw2008)와 "Board Model + RealMLP"(같은 저자, v7 public 0.95504 — 2026-11-19 기준 방정식 143개, 사기 0건 구간 둘을 맨 아래로 보낸 판)가 스스로 이렇게 설명한다. Board Model의 걸음 F는 nested −0.00012(0/5 fold)인데도 public +0.00002였고, 이후 판은 이 걸음을 6배로 키운 파일 위에 쌓았다. 이 걸음들은 public을 올리면서 OOF는 깎았다: LM Ladder의 걸음 12·13은 public +0.00003·+0.00002에 OOF −0.00012·−0.00017(0/5 fold, replay 추정). "Top Public, Fully Explained"는 0.95417 파일의 private 변화를 −0.00070(90% 구간 −0.00089~−0.00052)으로, CV로 고른 파일은 +0.00007로 추정한다. 같은 저자들이 CV만으로 고른 파일은 OOF 0.95266·LB 0.95379이고, 넓은 스택들은 nested OOF 0.9525~0.9526·LB 0.9526~0.9530에 모인다(토론에서는 정직한 상한을 약 0.9526으로 본다). LB − OOF가 CV로 고른 파일은 +0.00016~+0.00068, public에 맞춘 파일은 +0.0013~+0.0021이다("Final-Pick Check", kagankoral). 공개 쪽 방법과 단일 모델 수치는 아래 `공개 노트북 방법` 절. public은 test의 20%뿐이라 public 순위 차이 상당수가 노이즈다. public은 약 6만 행·양성 약 1,000건이라 한 모델의 public AUC는 표준오차가 약 0.0035다 (`006-ens-3model` OOF로 DeLong 추정). 다만 같은 public 행으로 매긴 두 모델의 점수 차이는 서로 상관돼 있어 이보다 덜 흔들린다.

## 공개 노트북 방법

출처: 공개 노트북·토론에 적힌 수치 (2026-11-18 확인). 우리가 재현한 것이 아니다. 아래 노트북은 모두 StratifiedKFold(5, shuffle=True, random_state=42)로, 우리 `folds.csv` v1과 생성 방식이 같다(행 단위 일치는 아직 확인하지 않았다). 수치는 OOF AUC.

같은 분할에서 우리 수준과의 차이: 단일 GBDT는 우리 best `093` 0.94903, 공개 쪽 0.9503~0.9516. 스택은 우리 `132` 0.94981, 공개 쪽 넓은 스택 nested 0.9526. 원본 피처만 쓴 GBDT는 양쪽이 같은 수준이라(우리 `031`, 공개 0.94727), 차이는 입력 표현·모델 계열에서 난다(추론).

- **얕은 GBDT + target encoding.** 공개 쪽의 기본 단일 모델이다. 잎 2~4개(XGBoost 깊이 1~2), 학습률 0.03, 트리 1,600개 고정, 입력 약 96열(원본 24 + 값 그대로 TE 24 + 센트 12 + digit key TE 36). OOF 0.95026~0.95066(georgymamarin, alexchilton, mathsonchain). fold 0 AUC를 잎 수별로: 2잎 0.94692, 4잎 0.94687, 8잎 0.94579, 32잎 0.94285. 단계별 기록(토론 /755149): LightGBM 31잎 0.94663 → 4잎 0.94771 → nested 값 TE 0.94884 → digit key 0.95031 → TE seed 3개 평균 0.95051 → GLM 시작 부스팅 0.95106 → 스택 0.95110(LB 0.95110). 인코더는 m-추정(m=20, 학습 fold 안 5-fold cross-fit)이고, sklearn TargetEncoder(smooth='auto')에 입력을 더 얹은 판보다 +0.0009였다. 묶음별 기여(georgymamarin 요인 실험): 값 TE +0.00115, 정수부·앞자리 키 +0.00105, 센트 +0.00066
- **GLM 시작(offset) 부스팅.** joint GLM의 logit을 LightGBM `init_score`로 두고 4잎 트리를 쌓는다. 같은 입력의 plain 판보다 +0.0003~+0.0007이고 공개 단일 모델 중 가장 높다: 0.95069~0.95151(goodpjw2008 `gb_bag5` 0.95151, `gbx` 0.95146). joint GLM은 L2 C=0.01, 5번 이상 나온 값·digit key 66개의 원-핫 + TE logit 66개로 단독 0.94998~0.95033이다. GLM을 시작점으로 둔 EBM도 0.95115
- **학습 fold 전체 refit.** 안쪽 10% holdout으로 트리 수를 고른 뒤 ×1/0.9로 학습 fold 전체에 다시 학습: +0.0003(mathsonchain). 전체 train으로 refit한 test 예측: LB +0.0002~+0.0004(OOF 변화 없음, sameershaikh27)
- **작은 이득.** 값 빈도(train+test에서 같은 값의 행 수)를 트리 입력으로 +0.00021(5/5), 활성 플래그 수 +0.00019, 범주 빈도 인코딩 +0.00012(3/5), GLM 조합 키 8개(merchant_category×위험 점수, foreign×ip_mismatch, 범주×금액 10분위 등) + log 빈도 +0.0005(4/5), TE seed 평균 +0.00006~+0.00014. 섞을 때는 순위가 아니라 logit 공간에서 +0.00001~+0.00002
- **target-first 언어 모델.** S6E10 1위(Chris Deotte)의 GPT-2 방식이다. 사전학습 GPT-2 small(124M)을 원본 2만 행으로 60 epoch 학습한 뒤, fold 학습 행으로 8 epoch 더 학습한다(AdamW, lr 5e-5, batch 32, bf16). 행은 `is_fraud is False, amount_usd is 61.16, hours_since_last_txn is 9.77, …`처럼 라벨을 맨 앞에, 나머지 열은 순서를 매번 섞어 CSV 숫자 그대로 쓴다. 분류 헤드는 없다. 점수는 log p(행|True) − log p(행|False)를 열 순서 여러 개로 합친 값이고, 열 순서는 6개를 넘으면 더 얻는 것이 거의 없다. 단독 OOF: 평문 0.95003(masayakawamata, 약 120 GPU시간), 압축 형식 0.95043(megayak — 열마다 학습 토큰 하나 + 값의 GPT-2 BPE 토큰, 행당 약 66토큰, softmax를 실제 나오는 1,372토큰으로 제한, RTX 4060 노트북에서 fold당 약 4시간), 압축 형식 seed 7 0.94945(goodpjw2008). 공개 스택에서 기여가 가장 큰 계열이다: 넣으면 +0.0004~+0.0006, 빼면 −0.0004(나머지 출처는 각각 0.0001 이하). 두 번째 seed는 +0.00001~+0.00002, 3 seed 이후는 멈춘다
- **다른 계열.** RealMLP 0.95000~0.95061, TabPFN 3.5(fold마다 사기 행 전부를 담은 10만 행 문맥 3개 평균, A100에서 문맥당 약 4분) 0.94883, EBM(interactions 10, outer_bags 4, 16코어에서 모델당 약 2시간) 0.94981~0.95026, TabM 0.937~0.949(스택 가중치 0), digit 문자열 CNN 0.94541~0.94974
- **스택.** logit 순위 위의 LR(C 0.01~0.05), nested로 평가. 넓은 스택(167~255 멤버) nested 0.9526
- **안 된 것(공개 쪽 보고).** 원본 데이터 teacher(−0.0006~−0.0037), 원본 행 덧붙이기(효과 없음~−0.00028), 깊은 트리, class weight, 가맹점 범주 대비 비율·편차(−0.00038), 쌍 TE, TE 위의 RealMLP, 스택 안의 CatBoost(−0.00001~−0.00007), 비선형 2단계(−0.00005), 문자 단위 transformer, kNN 사기율, 원본 최근접 행 매칭, LM에서 행 피처로 설명되는 몫을 빼는 보정
- **CV를 부풀리는 멤버.** 10-fold 멤버는 OOF가 학습 행 90% 모델에서 나와 test 쪽과 조건이 다르다 — held-out +0.00015인데 LB 하락. 다른 스택의 OOF를 멤버로 쓰면 nested +0.0002인데 LB −0.0004. 10-fold 쪽은 goodpjw2008이 Part 11.3에서 정정했다. LB 하락 근거는 제출 두 번의 −0.00004·−0.00007로 public 잡음의 10분의 1이었고, 10-fold GLM boost가 든 넓은 스택은 CV와 public이 함께 올랐다. 'OOF가 test 쪽보다 강하게 보인다'는 이유는 그대로 남는다
- **공개 예측 묶음 (같은 5-fold, OOF + test).** `goodpjw2008/s6e11-oof-bank` (CC0, 70개, folds.csv 포함, best 0.95151), `busyaprime/s6e11-33-own-members` (CC0, 52열 + TabM, best 0.95109), `sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs` (CC0, 13쌍, TabPFN 포함), `megayak/s6e11-target-first-lm` (CC0, 학습 스크립트 `lm_member.py` 포함), `goodpjw2008/s6e11-compact-lm-seed7` (CC0), `masayakawamata/s6e11-gpt2-target-first-oof` (CC BY 4.0, fold_ids 포함), mathsonchain의 단일 모델 17개 (CC BY 4.0, fold id 포함). `asteriospanoras/s6e11-public-board-files`는 public에 맞춘 제출 파일뿐이라 OOF가 없다. 이 묶음을 쓰는 것은 `허용 범위`의 외부 데이터 조건(공개, 누구나 무료)에 드는 것으로 본다(추론)
- **Board Model의 멤버 중 출처를 확인한 것 (2026-11-19, 노트북 소스를 받아 읽음).** 우리 규칙(같은 5-fold, 멈춤 시점은 학습 fold 안 holdout)에 맞는지가 기준이다.
  - XGBoost-on-GLM bag (davutkursun "One Model, No Public Inputs", OOF 0.95069, 단독 LB 0.95138): 대회 데이터만 쓴다. 키 62개(값 그대로 + 끝자리·소수 첫째 자리·센트·소수 한 자리까지·정수부·정수부/10·자릿수+앞 1·2자리)를 m=20으로 target encoding한다. 학습 행은 자기 fold와 바깥 fold를 뺀 행으로 센다. GLM은 LR C=0.5(TE logit + 분위수 정규화 수치 + 값 빈도 + 플래그)이고, 그 logit을 `base_margin`으로 둔 XGBoost(잎 4, lr 0.05, colsample 0.5)다. 멈춤은 학습 fold 안 10%. 인코더 분할 seed 4개를 순위 평균했다. test는 전체 train refit(트리 ×1.25)이다. GLM 0.94957 → 부스팅 0.95041 → bag 0.95069. 같은 5-fold, nested와 같은 멈춤이라 우리 규칙에 맞는다. OOF는 백분위 순위로 낸다
  - GLM boost 10-fold (sameershaikh27 "GLM Boost on Ten Folds", OOF 0.95159, refit LB 0.95118): LightGBM(잎 4, lr 0.02)을 `init_score` = GLM logit(LR C=0.3)으로 시작한다. 키 67개(값 24 + 자릿수 36 + 조합 7, 조합 예: merchant_category×merchant_risk_score)는 m=20, 안쪽 5-fold로 인코딩한다. 트리 입력에 키별 행 수를 넣고, 인코딩 seed 2개를 쓴다. **10-fold이고 멈춤을 채점 fold로 고른다**(`early_stopping(300)`, valid = 채점 fold). 저자도 public이 OOF보다 0.0004 낮았다고 적었다. 위 `CV를 부풀리는 멤버`에 해당한다
  - RealMLP PyTabKit (yekenot, Board Model은 v15 파일을 씀. API로는 최신판만 받힌다): RealMLP-TD, n_ens 16, 3 epoch, 같은 5-fold. 입력은 원본 + 소수부 4열 + 모든 수치의 정수부를 범주로 + 분위수 구간(risk 7칸, hours 500·1000칸) + 조합 2개(merchant_category×card_type×txn_count, merchant_category×customer_age) + 조합·hours의 sklearn TargetEncoder(smooth auto)다. 채점 fold를 `fit`의 검증 셋으로 넘긴다(pytabkit은 이 셋으로 best epoch를 고른다 — 우리 068·134가 `es_holdout`을 쓰는 이유). PyTorch판(v28)은 2 epoch 중 채점 fold AUC가 높은 epoch의 예측을 그대로 OOF로 쓴다
  - TabM (busyaprime, `s6e11-33-own-members`의 `tabm_oof.npy`·`tabm_test.npy`, OOF 0.93731): pytabkit TabM에 yekenot RealMLP의 입력을 넣었다. 같은 5-fold, 멈춤은 학습 fold 안 10%다. 학습 코드는 공개되지 않았고 데이터셋 설명에만 있다. RealMLP와 순위 상관은 약 0.90이다
  - GP-DVAE (daoviet): 데이터셋 `daoviet/s6e11-gp-dvae-orthogonal-apex`에는 제출 파일 2개(`submission_exact_095388.csv`, `submission_orthogonal_apex_095370plus.csv`)뿐이다. 코드·설명·OOF가 없고, busyaprime은 이것을 public에 맞춘 파일 목록에 넣었다. Board Model이 쓴 OOF는 amanatar의 q17 묶음(`rank1_q17_streams.npz`, 설명 없음)에서 왔다. 만든 방법을 확인할 수 없다
- **실험 기록형 노트북 셋 (2026-11-19 확인: davutkursun "What Worked & What Didn't" V16, mathsonchain "What Worked, What Didn't", goodpjw2008 Part 12).** 위 항목에 없는 것만 적는다.
  - 트리 크기: target encoding을 넣은 뒤에는 잎 2~3개가 가장 좋고, 64잎까지 꾸준히 떨어진다. davutkursun은 한 fold에서 31잎 → 4잎이 +0.0033이었는데, 이는 31잎에서 인코딩 전부가 더한 몫(+0.0025)보다 크다. goodpjw2008은 3잎이 4잎보다 5개 fold 모두 높았다
  - 인코더 분할 seed 평균: davutkursun 최고 모델이 seed 4개로 0.95041 → 0.95069(+0.00028)였다. 다만 블렌드의 public은 그대로였다
  - 학습 fold 전체 refit(안쪽 10%로 트리 수만 정하고 ×1/0.9로 80%에 다시 학습) + 키별 값 빈도 + GLM 조합 키 8개 (mathsonchain): `boost_j` 0.95069 → 0.95103(+0.00034, 5/5), `glm_j` +0.00050(4/5), LightGBM + 빈도 +0.00021(5/5). 저자는 "공개 노트북과의 차이는 모델이 아니라 학습 행 수였다"고 적었다
  - 멤버 풀의 폭: 12개 출처 200개 멤버의 수렴한 로지스틱 스택이 nested 0.95250이다(goodpjw2008, mathsonchain). goodpjw2008 핵심 멤버 20개 + LM 2개만으로 0.95196이다(davutkursun). mathsonchain·davutkursun 모두 넓은 풀에는 자기 모델이 더하는 것이 없다(±0.00001)고 적었다. 다섯 출처에서 포화로 보였던 풀이 열두 출처에서 +0.00047 더 올랐다
  - 스택 가중치 부호: 0 이상으로 묶은 스택은 90개 중 10개만 남기고 0.95256 → 0.95209(0/5)로 떨어졌다(davutkursun). 거의 같은 멤버 사이의 음수 가중치가 정보를 갖는다
  - 독립으로 만든 넓은 스택 둘의 평균: CV는 같고(0.95262) public +0.0002다(mathsonchain, Yash Teotia). 두 스택은 학습 행에서 21e-4, test 행에서 78e-4 다르다. test 예측이 refit이나 fold 평균이라 수백 개의 ± 가중치가 차이를 키운다는 설명이다. public 근거뿐이다
  - 사기 0건 구간 재검증(mathsonchain): `merchant_risk_score` < 13.1을 4개 fold로 다시 찾고 다섯째로 잰 것이 분할 3개 × 스택 2개, 15개 fold 모두 +0.000027~+0.000029였다. 상자 탐색으로 찾은 둘째 구간은 한 held-out fold에 사기 3건이 들어가 그 fold에서 −0.00077이었다
  - public 탐색의 비용(Yash Teotia 모의실험, 라벨 아는 행에서): 제출 50번으로 public +0.00027, private −0.00010
- **11-19 이후 새 노트북 (2026-11-25 확인, 14편의 소스를 받아 읽음).** 위 항목에 없는 것만 적는다.
  - board 사슬(0.9555~0.9557 띠): goodpjw2008 Board Model v45(public 0.95570, 방정식 236개, 걸음 A→AC)에서 Malyshev 이동, Areeb Ali clip(0.95568~0.95569, step AB 복사 재현), sriram00777 직교 잔차(0.95568), dennis6886 clip(0.95562)로 이어진다. 서로 바이트 복사이거나 0.00001 차이다. 저자들이 모두 "matched OOF 없음, private 모름"이라고 적었다. step F 이후는 public으로 골랐고, 남은 OOF replay는 대부분 음수다(F −11.7·J −23.6·N −15.2·O −17·P −14.6, 단위 0.00001, 0/5). 예외로 K +36.3·L +10.1(5/5)은 CV와 public이 함께 올랐다
  - private 추정(asteriospanoras, OOF를 60k/240k/240k로 나눠 69개 파일로 모의): public으로 고른 걸음은 public +5.0·private 0.0, CV로 고른 걸음은 public +0.8·private +0.3(단위 0.00001). 0.95504 파일은 0.95442 대비 public +62·OOF −37이다. 권고: 최종 2개 중 하나는 CV 파일
  - 정직한 CV 상한: davutkursun 92멤버 nested 0.9526(LB 0.95342, "public 최상단과의 0.0021은 60,000개 특정 행에 대한 지식"), mathsonchain 넓은 스택 셋의 평균 + 구간 후처리 약 0.95273(LB 0.95328), alexchilton 자기 스택 held-out 약 0.9526(LB 0.95299 — 단 트리 멈춤은 채점 fold), evgendvorkin 9멤버 nested 가중 0.95186(LB 0.95204). 우리 211(0.95225 / 0.95237)은 이 띠보다 0.0004~0.0005 낮다
  - 넓은 스택에 아직 더해지는 것(mathsonchain, 채택 문턱은 두 분할 모두 +0.0001 — 노이즈 멤버 40개 null 시험에서 한 분할만 쓰면 42%가 통과, 최대 가짜 이득 +0.000049): 독립으로 만든 다른 진영의 nested 스택(davutkursun `oof_wall_stack`·`test_wall_stack`)을 평균에 넣으면 +0.000057(15/15 held-out fold). 같은 진영의 스택을 더 넣으면 0
  - 사기 0건 구간 셋째(mathsonchain·goodpjw2008·alexchilton): 위험 플래그 8개(cvv_retry_count 0, prior_disputes 0, bool 6개 False)가 모두 꺼진 행에서 `velocity_score ≤ 4.1`이고 `merchant_risk_score < 34.8`(학습 22,573행, 사기 0건). zone 1 위에 +0.000013, 30/30 held-out 판독. 34.8 경계는 사기 2건이 지킨다. 플래그 조건 없는 둘째 구간(velocity ≤ 4.1 · risk ≤ 20)과 넷째(velocity ≤ 6.0 · risk ≤ 25)는 fold를 바꾸면 사기가 들어와 불안정하다. 열 쌍 전수 탐색의 0건 셀 21개는 4 fold로 찾아 다섯째에 대면 사기 62건·−0.00313로 대부분 우연이다
  - 안 된 것(새로 보고됨): 비선형 2단계 −0.00005(mathsonchain)·null(alexchilton), 구간별 별도 모델·재보정·구간별 스택 가중치(−0.00004~−0.0028), 예측 공간 kNN, typicality 피처, `max_bin` 4096 −0.000014, TabPFN-3.5·TabICLv2를 넓은 스택 옆에(−0.000004~−0.00001), BPE 자릿수 모델 7개(−0.000021~+0.000005), AODE, AUC 직접 최적화 스태커, LM 셋째 seed −0.000007, 자기 모델 7개를 넓은 풀에(0 이하), 누수 없앤 pseudo-label(+0.00001~+0.000028, 3~4/5). 독립 출처 6개(TabPFN·TabICL·next2060)를 넓은 스택에 3%씩: −0.000018(sriram00777)
  - 단일 모델·멤버 쪽 새 수치: megayak GPT-2 medium(355M, 압축 형식, T4 fold당 18 GPU시간)은 fold 0만 있다 — fold 0 단독 0.94799(small 0.94851)인데 블렌드는 0.95050 → 0.95066. 트리에 조합 키 8개를 넣으면 −0.0003(GLM에만 넣는다). evgendvorkin "거래 프로필"(범주 조합별 수치 평균·편차를 TE 위에) XGBoost +0.000102(fold 일관성 없음). 공개 단일 멤버 중 정직한 멈춤(학습 fold 안 holdout)을 쓴 것은 davutkursun·mathsonchain 계열이고, megayak·alexchilton의 트리는 채점 fold로 멈춘다
  - 새 공개 예측(같은 5-fold, OOF + test): `next2060/s6e11-next2060-oof`(CC0, GLM 시작 트리·RealMLP), `bizziberri/s6e11-digit-te-shallow-trees-oof`, `wenimohamed/s6e11-diverse-bpe-realmlp-tabm-oof-pack`(CC0, BPE 자릿수 LightGBM 0.95093 등), `megayak/s6e11-realmlp-member`, davutkursun "The 0.9526 Wall"의 출력(`oof_wall_stack.csv`·`test_wall_stack.csv`, 라이선스 표기 없음). `megayak/s6e11-target-first-lm`은 11-23에 GPT-2 medium fold 0 판을 더했다
  - 신경망 epoch와 test 예측을 공개 쪽은 어떻게 하나 (discussion·데이터셋 설명, 2026-11-26 확인): 고정 epoch로 마지막 epoch를 쓰고 test는 전체 행 refit을 쓰는 것이 흔하다. megayak `s6e11-realmlp-member`는 "채점 fold로 고르는 것이 없다 — 마지막 epoch의 모델을 쓴다"(2 epoch, seed 8개, test는 fold 모델 평균과 전체 행 refit의 순위 평균)이고, 4 epoch판은 "단독은 나쁘지만(0.9446) 블렌드에 더 보탠다"로 골랐다 — epoch 수를 안쪽 holdout이 아니라 블렌드 OOF로 정했다. davutkursun은 yekenot 설정의 RealMLP를 `stop_epoch=2`로 고정해 채점 fold가 아무것도 고르지 않게 했고 OOF가 같았다(0.95000 대 0.94999). 트리는 안쪽 분할로 멈춘다. Takehiro Yasuda(next2060)는 GLM 시작 트리에서 채점 fold로 멈춘 낙관을 +0.00002로, 학습 행의 10%를 떼어 멈춘 손해를 −0.0002로 쟀고(인코딩·트리가 행을 잃는다), fold 평균 대신 전체 행 refit을 쓰면 OOF는 같고 public LB가 +0.00020·+0.00017이었다(각각 한 번 잰 값). Anelie의 test도 전체 행 refit이다. 신경망 epoch 수를 안쪽 holdout으로 고른다고 적은 글은 찾지 못했다(busyaprime TabM만 학습 fold 안 10%로 멈춘다). CV 틀 자체는 거의 같다: 분할은 모두 `StratifiedKFold(5, shuffle=True, random_state=42)`(우리 folds.csv v1과 같다) 하나를 공유하고, target encoding은 fold 안에서만 만들며, 공개 글이 말하는 "nested CV"는 1단계 모델의 안쪽 선택이 아니라 스태커·블렌드 가중치를 다른 분할에서 정해 떼어 둔 행으로 점수를 매긴다는 뜻이다(Zohrab Ahundov "stacker CV on different splits (7/8/9)", Yash Teotia "scored on a second split", davutkursun "every stack is scored with nested CV"). 1단계 멈춤은 갈린다 — davutkursun·mathsonchain은 안쪽 분할, megayak·alexchilton·next2060의 트리는 채점 fold. 최종 선택은 CV 최고 하나 + public 최고 하나가 흔하다(davutkursun, Zohrab Ahundov)
- **public 상단이 만들어지는 방식 (2026-11-26 확인: 리더보드 CSV, 새 노트북 7편의 소스, 토론 /758700·/760288).** 3,184팀, 1위 0.97051, 10위 0.95974, 20위 0.95815, 100위 0.95688, 300위 0.95536, 500위 0.95355이고, 우리 best 제출 `326`(0.95324)은 약 585위다. 띠별 팀 수와 제출 횟수 중앙값: 0.958 이상 20팀·56.5회, 0.9569~0.958 76팀·39.5회, 0.9555~0.9569 190팀·17회, 0.9540~0.9555 141팀·14회, 0.9526~0.9540 361팀·10회.
  - board 사슬의 다음 걸음: goodpjw2008 Board Model v47 step AD·AE(0.95582·0.95597)와 v49 step AG(0.95687, step AC 대비 +0.00117). 점수가 알려진 파일 238~244개의 public 점수에 test 행마다 효과 하나를 맞추고(행 효과의 분산 p(1−p)), 그 효과만큼 행의 사기율을 옮겨 다시 정렬한다. 저자가 "public에서만 쟀다, OOF 판독 없음, CV가 받치는 파일은 여전히 step I"라고 적었다
  - 0.9569~0.9572 띠는 모델 없이 공개 파일 둘의 차이를 더 미는 외삽이다: daoviet `L(AG) + 0.45 × clip(L(AG) − L(AC), p99)` + 구간 넷(약 0.9572), monya1 `AG + 0.65 × (AG − 0.95552 파일)`과 dennis6886 파일의 평균에서 다시 0.06 외삽(0.95725), mzishran·dennis6886·areebbb는 그 파일의 바이트 복사다. daoviet도 "private는 CV로 검증한 모델과 짝지으라"고 적었다
  - 0.958 이상 20팀은 공개 노트북이 없어 방법을 확인하지 못했다. 토론(/758700)에 올라온 표로는 상위 16팀 중 9팀이 Kaggle 가입 8일 이내 계정이고, 3위 Sean Lee(0.96474, 제출 4회)는 제출 파일 하나만 든 데이터셋(`snleee/first-top-50-for-yall`, `submission_cv_ensemble.csv`)을 올렸다. 그 파일을 받아 우리 제출과 비교했다(2026-11-26, 제출하지 않음): 사기 0건 구간 1·2·3(15,684행)을 맨 아래에 둔 보통의 모델 앙상블로 보인다. test 순위 상관이 `269` 0.99324·`346` 0.98871·`326` 0.98621로 우리 멤버만의 스택에 가장 가깝고, 구간 밖에서 `326`과의 차이는 `269`와 `326`의 차이와 상관 0.746이다. 순위 비율 0.5 넘게 옮겨진 50행은 모두 구간 행을 내린 것이고, 파일의 상위 1.77%는 모두 `326`의 상위 3.4% 안이며, 차이의 크기는 id 20구간에서 고르다(logit 순위 차 표준편차 0.283~0.292). 소수 행을 크게 옮긴 흔적은 없다 — 여러 행에 조금씩 나눠 옮긴 맞춤은 이 비교로 가를 수 없다. `269`(LB 0.95140)와 이만큼 닮은 파일이 0.96474를 낼 수는 없다고 보므로(추론), 이 파일은 3위 점수를 낸 파일이 아니고 그 점수의 방법은 여전히 확인되지 않았다. 토론 참가자들의 CV는 0.9526 근처에서 멈춰 있고("0.96+는 CV가 받치지 않는다", Ravi Ramakrishnan), 이 점수대를 CV로 설명한 글은 없다
  - 공개 사슬 파일 다섯(goodpjw2008 step I 0.95504·AC 0.95570·AE 0.95597·AG 0.95687, monya1 0.95725)을 받아 우리 제출·위 3위 파일과 비교했다(2026-11-26, 제출하지 않음. 구간 넷 밖 283,254행의 순위로, 거리는 1 − 순위 상관 × 10⁴). 사슬끼리는 가깝다(I–AC 49.6, AC–AG 15.2, AG–monya1 15.6). 우리끼리도 가깝다(`326`–`211` 22.2, `326`–`346` 32.9, `326`–`269` 93.9). 사슬은 public 점수가 오를수록 `326`에서 멀어진다: I 152.4 → AC 183.3 → AE 187.5 → AG 201.5 → monya1 238.2. 3위 파일은 사슬 계열이 아니다(사슬과 312~377, `269`와 58.3, `326`과 137.4). 걸음의 성격이 모델 차이와 다르다 — 원본 24열로 설명되는 몫(3-fold LightGBM R²)이 모델끼리의 차이는 0.36~0.38(`326`−I, `269`−`326`, 3위 파일−`326`)인데 사슬 걸음은 AE−AC 0.056·AG−AC 0.074·monya1−AG 0.153이다. 걸음의 방향은 사슬에서 `326`으로 가는 방향과 무관하다(AG−AC와 `326`−I의 상관 −0.012). step AG는 13행을 logit 순위로 8.6~15만큼 맨 아래로 내렸는데 그 행들에 공통 규칙이 없다(`merchant_risk_score` 14.7~54.9, 플래그가 켜진 행 포함). 사슬 파일은 구간 넷을, 3위 파일은 구간 1·2·3을, 우리는 구간 1만 맨 아래에 둔다
  - 이전 대회에서 public 상단이 private에서 어떻게 됐나 (2026-11-26, Kaggle API로 받은 public 순위표 CSV와 최종 순위표를 팀 id로 맞춤). **S6E10**(3,735팀): 보통 팀(public 10~50%)은 private − public이 +0.00061이다. public 1~6위(0.96284~0.96473, 7위보다 0.0002~0.0021 위)는 private 58~539위·0.96233~0.96239로, 보통 팀 대비 −0.00109~−0.00298이었다. public 39위에 133팀이 같은 점수(0.96225)로 몰린 공유 파일은 private 최빈값 0.96211(1,044위, 보통 팀 대비 −0.00075)로, public 501~800위(중앙값 private 0.96237, 232위)보다 아래였다. public 21~200위의 87~94%가 100위 넘게 떨어졌고, public 300위 안의 public·private 순위 상관은 −0.19다. private 1~6위는 public 7~14위였다(보통 팀과 같은 폭으로 올랐다). **S6E9**(3,576팀)는 덜했다: public 300위 안 순위 상관 0.73, 공유 파일 묶음은 보통 팀 대비 −0.00003~−0.00021, public 1위(0.94945, 2위보다 0.0024 위)는 −0.00257이었지만 private 2위였다. 한계: 팀의 private 점수는 고른 둘 중 높은 쪽이라 public 최고 파일의 private 점수가 아닐 수 있고, 공유 파일의 private 점수는 묶음 안 최빈값(묶음의 20~60%)으로 읽은 것이다. 고른 둘 중 높은 쪽이 최종 점수라는 것은 이 대회 Rules 문구("select up to two (2) Final Submissions", "used for final placement")에 명시돼 있지 않다 — Kaggle의 일반 방식으로 알고 있는 것이고, S6E10 public 1~6위가 보통 팀 수준(0.96236 안팎)에서 멈춘 것과 맞는다
  - public에 맞추지 않은 사람들의 위치 (2026-11-26 07:11 UTC 순위표 3,187팀, 계정 이름으로 찾음. 팀의 best public만 보이므로 "맞춘 파일을 한 번도 안 냈다"는 것은 best가 자기 CV 파일 점수와 같은 경우에만 읽힌다). CV 파일이 곧 best인 사람: Georgy Mamarin 0.95352(514위), Yash Teotia 0.95326(584위, 제출 5회), Naji 0.95306(639위), megayak 0.95303(647위), Masaya Kawamata 0.95271(766위 — S6E10에서는 public 2위였다가 private 539위), Takehiro Yasuda 0.95243(823위), evgendvorkin 0.95204(908위), sidhaarthshree 0.95194(935위). 이전 대회 private 상위권 중 이번에 참가한 사람: S6E10 4위 Ole-Jakob 0.95330(573위), S6E10 2위·S6E9 4위 팀의 Psi 0.95321(595위), S6E10 12위 Millky 0.95306(638위), S6E10 8위·S6E9 5위 Maher el Ouahabi 0.95256(799위), S6E9 14위 haukesteffen 0.95208(904위), S6E10 10위 Vivillon 0.95201(914위). Chris Deotte는 참가하지 않았다. 맞추지 않은 것으로 읽히는 사람 중 0.9539 위는 찾지 못했다 — 우리 `326`(0.95324)은 이 무리의 위쪽, `346`(0.95235)은 가운데다. CV 작업을 공개하면서 best는 맞춘 파일인 사람(둘 다 내는 쪽): davutkursun 0.95558(CV 파일 0.95342), alexchilton 0.95502(0.95299), mathsonchain 0.95400(0.95328), Ravi Ramakrishnan 0.95597(토론에서 CV 0.9526·LB 0.9530), asteriospanoras 0.95552, busyaprime 0.95465. 이전 대회 상위권 중 지금 public 상단에 있는 사람: S6E10 private 6위 srikalyan 0.95974(11위, 제출 155회), S6E10 2위 팀의 Klem 0.95781(34위), S6E10 public 3위 → private 58위였던 Ahmet Bugrahan ALTUNOK 0.95986(9위)
  - 그 사람들이 쓴 방법 (2026-11-26, 노트북 6편의 소스와 토론 /759450을 읽음). 모두 같은 재료다 — 값·자릿수 target encoding, 잎 2~4개 트리, GLM logit에서 시작하는 부스팅, RealMLP, GPT-2 target-first LM, logit 위의 로지스틱 스택, 같은 5-fold와 nested 가중치, 전체 행 refit. 재료를 얼마나 쓰느냐로 세 층이 갈리고, 층마다 우리 수치가 같거나 조금 높다(nested OOF / public LB). (1) 자기 모델만: Takehiro Yasuda GLM 시작 부스팅 2 + RealMLP 0.95109 / 0.95137, Yash Teotia 자기 스택 0.95110 / 0.95110, sidhaarthshree 0.95154(LB) — 우리 `269` 0.95141 / 0.95140. (2) + 공개 LM: Takehiro Yasuda 같은 셋 + 공개 GPT-2 하나 0.95164 / 0.95170, Zohrab Ahundov GLM 시작 부스팅 + 공개 모델 38개 + GPT-2 하나 0.95190, evgendvorkin 자기 모델 8개 + 공개 `gb_bag5` 45% 0.95188 / 0.95204, Masaya Kawamata 공개 모델 8개 스택 0.9515 / 0.95137 — 우리 `346` 0.95204 / 0.95235. (3) + 공개 예측 전부: Yash Teotia 18명의 278개 모델 스택과 goodpjw2008 스택의 평균 0.95262 / 0.95306, Zohrab Ahundov + 공개 넓은 스택 0.95239 / 0.95285 — 우리 `326` 0.95259 / 0.95324. Zohrab Ahundov의 사다리: LightGBM + CatBoost 0.94657 → target encoding + digit key 0.94761 → GLM 시작 부스팅 0.95109 → 공개 모델 38개 +0.00017 → GPT-2 하나 +0.00064 → 넓은 스택 0.95239. 방법을 확인하지 못한 사람: Georgy Mamarin의 best 0.95352(노트북의 기본 판은 얕은 트리 0.95095), Psi 0.95321(공개한 것은 TabPFN-3.5 starter뿐), 노트북·글이 없는 Ole-Jakob·Millky·Naji·Maher el Ouahabi·haukesteffen·Vivillon. Zohrab Ahundov와 davutkursun은 최종 2개를 CV 최고 하나 + public 최고 하나로 고른다고 적었다
  - 같은 방식을 우리 제출로 해 본 결과 (2026-11-26, `src/board.py`, `376`~`378`). public AUC가 public 양성 행의 평균 순위에 선형이라는 점을 써서, 점수가 알려진 파일 41~43개(공개 사슬 4, 공개 CV 파일 1, 우리 제출 36 + 직전 걸음)로 행별 효과를 맞춰 369를 세 번 옮겼다: 0.95726 → 0.95777 → 0.95820 → 0.95847. 제출 전 예측(+50.1·+45.5·+27.7점)과 실제(+51·+43·+27점)가 세 번 모두 3점 안이었다. 0.958 위의 팀들이 공개 노트북 없이 올라간 방법이 이것일 수 있다(추론 — 확인하지 못했다). 걸음마다 예측 이득이 줄어, 가진 방정식의 정보는 거의 다 썼다. private에 대한 근거는 없다
  - public 상위 100팀의 공개 코드 (2026-11-26 07:54 UTC 순위표, 100팀 계정의 이 대회 노트북을 API로 조회하고 분류가 안 되는 것은 소스를 읽음). 100위는 0.95692다. CV로 받쳐지는 파일의 최고가 0.9539 아래이므로(위 항목) 100팀 모두 그보다 0.0030 이상 위다: 0.96 이상 8팀, 0.958~0.96 14팀, 0.9573~0.958 34팀, 0.9569~0.9573 44팀. 노트북을 하나라도 공개한 팀은 18팀, 82팀은 없다(우리 포함). 18팀 중 9팀은 공개한 코드가 public 맞춤 그 자체다 — goodpjw2008(22위, 공개 판 0.95687·팀 0.95815), daoviet(25위), Md. Hamid Hosen(42위, 사슬 step O에서 직교 걸음), monya1(43위), Moran Zavdi(61위, "LB-gradient ascent"), dennis6886(71위, 바이트 복사), MZ Ishran(74위), Knight Fork(77위, LM Ladder 위의 보정을 public 점수로 확인), Areeb Ali(85위). 나머지 9팀은 공개한 것이 EDA·분석·CV 모델뿐이라 팀 점수가 그 코드에서 나오지 않는다 — Weni Mohamed(3위 0.96487, 공개는 RealMLP·TabM 앙상블과 구간 EDA), Sean Lee(4위, 빈 노트북), BLACK EAGLE(14위, public·private 잡음 분석), starkhushi(19위, EDA), aphoristicartist(27위 0.95793, 공개 판 0.95096), The Taskers(28위 0.95792, 공개 판 0.953), ianchute(83위, 공개 판 0.94225), Luthfi Muthathohirin(89위, 노트북은 0.95700이라고 적었으나 입력 없는 LightGBM 코드다), Call Me Cipher(95위). 모델만으로 100위 안 점수를 내는 공개 코드는 하나도 없다. 100팀 중 47팀은 같은 점수를 3팀 이상이 공유하고(같은 파일), 제출 횟수 중앙값은 44회(10회 이하 13팀, 100회 이상 27팀)다. 우리는 CV 파일 0.95324에서 public 맞춤만으로 0.95847까지(+0.00523) 제출 4회에 갔다
  - 정직한 쪽 수치는 그대로다: 넓은 스택 nested 0.9526~0.9527·LB 0.9530~0.9534, 외부 예측 없는 스택 LB 0.9514~0.9515(davutkursun 0.95138, Takehiro Yasuda 0.95137, sidhaarthshree 0.95154 — 우리 `269` 0.95140과 같은 수준)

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
| 외부 예측 없는 쪽의 최종 후보에도 점검한 공개 target-first LM 예측 넷(`196-public-lm`)은 넣는다. 같은 LM을 직접 학습하던 `236`은 멈춘다(fold 0~2만 있음) (2026-11-22) | 사용자 결정. 그 쪽의 멤버 풀 262에서 몫이 남은 계열은 LM뿐이고(`268`·`272`: +0.00038~+0.00044, 다른 계열은 +0.00006 이하), 공개 LM 넷은 같은 5-fold이고 학습 방식이 공개돼 점검이 끝났다(`196`). 같은 종류의 LM을 직접 만들어도 공개 LM이 있는 풀에서는 몫이 작다(`270`: 둘째 +0.00009, 셋째 +0.00002). 최종 후보 둘의 차이는 "외부 예측 없음 / 있음"에서 "점검한 공개 LM 넷만 / 공개 예측 전부(출처 19곳, `209`)"로 바뀐다 — 확인할 수 없는 공개 멤버(멈춤 방식 미기재·채점 fold로 멈춤)에 대한 보험은 남고, 공개 LM 넷에 대한 보험은 없어진다 |
| 우리 멤버 쪽 작업 스택을 1단계 멤버 75개(`274`)에서 8개(`329-stack-prune-fwd8`)로 줄인다 (2026-11-26) | 사용자 결정("옮기자"). 스택 한 번이 약 7분에서 3분 50초로 준다. 줄이는 규칙을 fold마다 학습 fold 안에서 적용한 nested 비교(`327`)에서 L1 메타 점수가 같았고, 8개로 다시 쌓은 329의 OOF가 320과 같다(0.95187). 후처리를 붙인 `332`는 LB 0.95213으로 75개 판 `321`(0.95190)보다 높다. 상관만으로 줄이는 방식(0.98 묶음 대표)은 nested −0.0001로 잃어 쓰지 않는다 — 상관이 높은 묶음 안에도 메타가 쓰는 차이(음수 계수 보정 등)가 있다. 75개 풀의 예측 파일은 그대로 둔다 |
| 최종 제출 2개를 public 점수에 맞춘 파일 하나 + CV로 고른 파일 하나로 바꾼다 (2026-11-26) | 사용자 결정("하나는 저 사람들처럼 똑같이 public 점수에 맞게 하는 거고, 다른 하나는 그렇지 않고 돌리는 걸로 하자"). public 0.954 위는 모델이 아니라 public 점수를 따라 옮긴 파일들이고(`공개 노트북 방법`의 2026-11-26 항목), 그 띠에 서려면 같은 방식밖에 없다. public 쪽 후보는 공개 노트북 출력을 그대로 가져온 `369-public-board-monya1`(OOF 없음, 같은 날 제출 — 수치는 `exp/ensemble.md`). CV 쪽은 `346-zone-risk-344`(우리 멤버 + 점검한 공개 LM 넷)다 — 사용자가 같은 날 Kaggle에서 최종 2개를 `369`·`346`으로 선택했다. `326`(공개 넓은 스택 둘에 가중치 0.86)은 OOF가 `346`보다 +0.00056, public이 +0.00089 높지만 고르지 않았다 — 이전 대회 기록을 본 뒤 다시 물었을 때도 `346` 그대로로 정했다(같은 날). 이유: `369`도 공개 넓은 스택을 바탕으로 만든 파일이라, 공개 스택에 기대지 않는 쪽은 `346`뿐이다. 두 경우로 나눈다는 기준에 맞춘 선택이고, 그 대가는 `326`과의 OOF 차 0.00056이다. 그 뒤 사용자가 `326`은 더 쓰지 않는다고 했고(같은 날), 검증 점수를 조금 좋게 보이게 하는 공개 멤버(채점 fold 멈춤 등)가 섞이는 것까지는 괜찮다고 했다 — 선을 긋는 기준은 public 점수로 고쳤느냐다. 그 기준으로 `346`에 공개 CV 파일을 섞은 `372-blend-346-yash-wide`를 제출했다(수치는 `exp/ensemble.md`). 결과를 본 뒤 사용자가 CV 쪽 최종 선택을 `346`에서 `372`로 바꿨다(같은 날) — 지금 최종 2개는 `369` + `372`다. 이 조합에서는 두 파일 모두 공개 넓은 스택에 기대므로, `346`을 고를 때의 이유였던 "공개 스택에 기대지 않는 쪽"은 없어진다. 이전 계획(`211` + `275`: 공개 예측 전부 / 점검한 공개 LM 넷만)의 둘째 자리 보험은 없어진다. 최종 점수가 고른 둘 중 private가 높은 쪽으로 매겨진다는 것은 Kaggle의 일반 방식이고 이 대회 Rules에서 따로 확인하지 않았다 — 미확인 |
