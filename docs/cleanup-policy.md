# 정리 정책

세션 종료 시 수행한다.

목적은 디스크 절약이 아니라 **다음 판단을 흐리지 않는 것**이다. 어떤 산출물이 유효한 결과인지 판단하는 데 시간이 들고, 그 판단이 틀리면 잘못된 실험을 앙상블에 넣는다.

판정 값은 `exp/<축>.md` 항목 제목에 있다. `기준` / `채택` / `보류(유망)` / `보류(중립)` / `보류(불리)` / `기각` / `진행중` / `진행중(멤버)`. `진행중(멤버)`는 그 멤버를 쓴 앙상블 실험과 함께 판정한다(`CLAUDE.md` `판정` 절).

**삭제 대상은 `기각`뿐이다.** `보류`는 방향 표시(`유망`/`중립`/`불리`)와 무관하게 전부 보존한다. 방향 표시는 재판정 우선순위를 위한 정렬 정보이지 삭제 근거가 아니다.

기각 조건이 좁으므로 실제 삭제는 거의 일어나지 않는다. 이는 의도된 것이다. 부피의 대부분은 체크포인트이고, 그 보존 규칙(실험당 best 1개 + last 1개)은 판정과 무관하게 작동하므로 기각이 줄어도 누적되지 않는다.

## 보존 정책

| 대상 | 보존 | 삭제 |
|---|---|---|
| `EDA.md`, `exp/*.md`(축 파일), `pipelines/*.md` | 전부 영구 보존 | 삭제 금지 |
| `metrics.json` | 전부 보존 (용량 작음) | — |
| 검증 예측 · 테스트 예측 | `기각`을 제외한 전부 | `기각` 실험의 것 |
| `ckpt/` | best 1개 + last 1개 | 나머지 epoch 체크포인트 |
| `sub/*.csv` | 제출한 것 전부 | 제출하지 않은 것 |
| `data/processed/` | 재생성 스크립트가 있으면 최신만 | 중간 산출물 |

검증 예측 과잉 삭제에 주의한다. 앙상블 단계에서 필요하므로 `채택` 실험의 것은 반드시 남긴다.

## 절차

md 표·제목 파싱은 취약하다. **자동 삭제하지 않고 후보 목록을 만들어 사용자 확인을 받는다.** 유효한 산출물을 파싱 오류로 지우는 것이 정리를 안 하는 것보다 나쁘다.

### 1. 실험 문서에 기록되지 않은 디렉토리 탐지

기록 없이 만들어진 실험을 찾는다. 이런 디렉토리는 기록 규칙이 지켜지지 않았다는 신호다.

```bash
python - <<'EOF'
import re, glob, os
logged = set()
for f in [x for x in glob.glob('exp/*.md') if not x.endswith('TEMPLATE.md')]:
    for line in open(f):
        m = re.match(r'^## `([^`]+)`', line)
        if m:
            logged.add(m.group(1))
dirs = {d for d in os.listdir('exp') if os.path.isdir(f'exp/{d}')}
missing = sorted(dirs - logged)
print('기록 없는 실험 디렉토리:', missing or '없음')
EOF
```

결과가 있으면 삭제 전에 `metrics.json`을 읽어 실험 문서에 소급 기록할 수 있는지 먼저 확인한다. 유효한 실험을 기록 누락 때문에 버리는 것이 가장 큰 손실이다.

### 2. 기각 실험의 대용량 산출물 목록 생성

```bash
python - <<'EOF'
import re, glob, os
rejected = []
for f in [x for x in glob.glob('exp/*.md') if not x.endswith('TEMPLATE.md')]:
    for line in open(f):
        m = re.match(r'^## `([^`]+)`.*·\s*기각\s*$', line.strip())
        if m:
            rejected.append(m.group(1))
total = 0
for e in rejected:
    for p in glob.glob(f'exp/{e}/*.npy') + glob.glob(f'exp/{e}/*.npz') \
             + glob.glob(f'exp/{e}/*.parquet') + glob.glob(f'exp/{e}/ckpt/*'):
        size = os.path.getsize(p) / 1e6
        total += size
        print(f'{size:8.1f} MB  {p}')
print(f'합계 {total:.1f} MB · 기각 실험 {len(rejected)}개')
EOF
```

출력된 목록을 사용자에게 보여주고 확인받은 뒤 삭제한다.

### 2-1. 판정 세션

세션 종료는 판정을 모아서 하기 좋은 시점이다. 실험 직후에는 `진행중`으로만 기록되므로 여기서 확정한다.

판정 세션은 세션 종료 외에 **`진행중`이 5개 이상일 때 새 실험을 시작하기 전에도** 열린다. `CLAUDE.md`의 `실험을 시작하기 전` 참조. 대회 후반에는 제출도 정리도 강제성이 없어져 판정이 밀리므로, 실험 시작이라는 확실히 오는 시점을 트리거로 함께 쓴다.

```bash
grep -Hn "^## .*진행중" $(ls exp/*.md | grep -v TEMPLATE)
grep -Hn "^## .*보류" $(ls exp/*.md | grep -v TEMPLATE)
```

`진행중` 항목마다 세 신호가 어느 방향인지, 엇갈린다면 어디서 엇갈리는지, 판정을 가를 축과 그 비용을 정리해 사용자에게 제시하고 결정을 받는다. 신호가 명백히 한쪽인 항목만 단독으로 판정하고, 그 경우에도 무엇을 근거로 그렇게 판정했는지 함께 보고한다.

`보류` 항목은 **방향별로 묶어 전부 제시한다.** `유망`만 보여주면 `불리`가 시야에서 사라져 사실상 기각과 같아진다. 삭제되지 않을 뿐 다시 보지 않게 되는 것이 실제 손실이다.

```
보류(유망)  3건 — 재판정 값어치 큼
보류(중립)  7건
보류(불리)  4건 — 재시도 조건이 적힌 것이 있는지 확인
```

`보류`가 많은 것 자체는 정상이다. 기각 조건이 좁으므로 대부분의 실험이 여기 머문다. 다만 `보류(유망)`이 여러 개 쌓여 있으면 다음 실험을 늘리기보다 그중 하나를 해소하는 편이 낫다는 것을 알린다.

### 3. 계약 밖 파일 탐지

```bash
find . -maxdepth 2 -name '*.csv' -not -path './sub/*' -not -path './data/*'
find . \( -name '*final*' -o -name '*copy*' -o -name '*_v[0-9]*' -o -name '*수정*' \) \
     -not -path './.git/*'
```

여기서 걸린 파일도 삭제 전에 목록을 보여주고 확인받는다. 사용자가 의도적으로 만든 파일일 수 있다.

### 4. 헤딩 규약 점검

헤딩이 주소 단위이므로 헤딩만 훑으면 구조 이탈이 드러난다. 개수로 판정하지 않는다. `EDA.md`의 범주는 데이터에 따라 달라지므로 개수 기준선을 두면 정당한 조정까지 위반으로 잡힌다.

**시점 기반 헤딩 탐지** — 언제 썼는지를 가리키는 이름은 예외 없이 위반이다.

```bash
grep -n "^#\{2,3\} .*\(요약\|현황\|총평\|변경\|추가 분석\|업데이트\|[0-9]차\|재검토\|기타\)" \
     EDA.md exp/*.md pipelines/*.md
```

**스키마 이탈 탐지** — `pipelines/`는 다섯 개 이름이 고정이고, `pipelines/`·`exp/`는 `###`을 쓰지 않는다.

```bash
for f in pipelines/*.md; do
  [ "$(basename $f)" = TEMPLATE.md ] && continue
  echo "--- $f"
  diff <(grep '^## ' $f) <(printf '## 목적·가설\n## 입력 표현\n## 모델\n## 현재 상태\n## 다음 후보\n')
  grep -n '^### ' $f
done
for f in exp/*.md; do
  [ "$(basename $f)" = TEMPLATE.md ] && continue
  grep -Hn '^### ' $f
done
```

`diff` 출력이나 `###` 검출이 있으면 위반이다. `exp/`에서 `###`이 나오면 실험 항목 안에 하위 서술이 자란 것이므로 확정된 필드로 압축하거나 별도 실험으로 분리한다.

**중복 범주·축 탐지** — `EDA.md`의 헤딩 목록과 문서 파일 목록을 훑어 의미가 겹치는 것이 있는지 본다. 자동 판정이 어려우므로 눈으로 확인한다. `feature.md`와 `encoding.md`처럼 경계가 모호한 쌍이 생길 수 있다.

문서 파일은 사용자 승인 없이 만들 수 없으므로, 목록에 기억나지 않는 파일이 있으면 규칙이 지켜지지 않은 것이다. 사용자에게 확인한다.

```bash
grep -n "^#\{2,3\} " EDA.md
ls exp/*.md pipelines/*.md docs/*.md *.md
```

**슬롯 분량 확인** — 특정 슬롯에만 서술이 누적됐는지 본다.

```bash
python - <<'EOF'
import re, glob
for f in ['EDA.md'] + [x for x in glob.glob('pipelines/*.md') + glob.glob('exp/*.md')
                       if not x.endswith('TEMPLATE.md')]:
    lines = open(f).read().split('\n')
    idx = [i for i, l in enumerate(lines) if re.match(r'^#{2,3} ', l)]
    if not idx:
        continue
    print(f'\n{f}')
    for a, b in zip(idx, idx[1:] + [len(lines)]):
        n = b - a
        print(f'  {n:4d}줄  {lines[a][:60]}')
EOF
```

다른 슬롯 대비 유독 긴 것이 있으면 그 안에 서술이 누적된 것이다. 현재 상태만 남기고 나머지는 삭제하거나 `exp/`로 옮긴다. 마지막 슬롯이 유독 길면 헤딩 없는 꼬리 문단이 붙은 경우가 많다. 절대 기준선은 두지 않는다 — 문서마다 정당한 분량이 다르므로 슬롯 간 상대 비교로 판단한다.

## 완료 조건

- 실험 문서에 없는 `exp/<exp_id>/` 디렉토리가 없다
- 계약 밖 경로에 결과 파일이 없다
- `기각` 실험의 대용량 산출물이 (확인 후) 정리됐다
- `진행중` 항목이 사용자와 함께 판정됐거나, 판정에 필요한 정보가 제시됐다
- `보류` 실험의 산출물이 방향 표시와 무관하게 전부 보존돼 있고, 목록이 방향별로 전부 제시됐다
- `채택` 실험의 검증 예측이 보존돼 있다
- 시점 기반 헤딩이 없다
- `pipelines/*.md`의 `##`이 스키마 다섯 개와 일치하고, `pipelines/`·`exp/`에 `###`이 없다
