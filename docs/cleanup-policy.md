# 정리 정책

세션 종료 시 수행한다.

목적은 디스크 절약이 아니라 **다음 판단을 흐리지 않는 것**이다. 어떤 산출물이 유효한 결과인지 판단하는 데 시간이 들고, 그 판단이 틀리면 잘못된 실험을 앙상블에 넣는다.

판정 값은 `exp/<축>.md` 항목 제목에 있다. `기준` / `채택` / `보류(유망)` / `보류(중립)` / `보류(불리)` / `기각` / `진행중` / `진행중(멤버)`. `진행중(멤버)`는 그 멤버를 쓴 앙상블 실험과 함께 판정한다(`CLAUDE.md` `판정` 절).

**삭제 기준은 판정이 아니라 의존이다.** 실험 디렉토리 `exp/<exp_id>/`는 지금 무엇이 그것을 쓰는지로 남길지 정한다. 판정(`기각`/`보류`/`채택` 등)은 그 방향이 효과 있었는지의 기록이고, 삭제 여부와 연결하지 않는다.

판정과 보관을 한 값에 묶으면 둘 다 망가진다. 기각하면 산출물이 지워지니 기각의 문턱이 높아지고, 효과 없는 실험이 전부 `보류`에 쌓여 디렉토리가 줄지 않는다. 쓰이지 않는 디렉토리가 쌓이면 어느 것이 유효한지 판단하는 비용이 커진다 — 이 정책의 목적과 반대다.

실험의 내용은 지워지지 않는다. 결과와 해석은 `exp/<축>.md` 항목에 있고, 디렉토리 안의 추적 파일(`config.yaml`, `metrics.json`, `curves.png`, `importance.csv` 등)은 git 이력에 남는다. 지우면 사라지는 것은 추적하지 않는 예측(`*.npy`)·곡선 원자료(`*.npz`)·로그·체크포인트뿐이고, 필요해지면 git 이력의 `config.yaml`로 다시 만든다.

## 보존 정책

| 대상 | 보존 | 삭제 |
|---|---|---|
| `EDA.md`, `exp/*.md`(축 파일), `pipelines/*.md` | 전부 영구 보존 | 삭제 금지 |
| `exp/<exp_id>/` 디렉토리 | 쓰이는 실험 (아래 정의) | 어디에도 쓰이지 않는 실험의 디렉토리 전체. 추적 파일은 git 이력에 남는다 |
| `ckpt/` | 쓰이는 실험의 best 1개 + last 1개 | 나머지 epoch 체크포인트 |
| `sub/*.csv` | 제출한 것 전부 | 제출하지 않은 것 |
| `data/processed/` | 재생성 스크립트가 있으면 최신만 | 중간 산출물 |

**쓰이는 실험**은 다음 셋에서 출발해 참조를 끝까지 따라간 집합이다.

1. `pipelines/*.md` `현재 상태`의 `best:`·`기준:` 줄에 적힌 실험 — 현재 구조, best, 최종 제출 후보, 기준
2. 아직 판정 전인 실험 — `진행중`, `진행중(멤버)`
3. 위 실험의 `config.yaml`이 가리키는 실험 — 앙상블·스태킹의 `members`, 다른 실험의 파일을 읽는 키(`feature_keep.from` 등)

이 집합 밖이면 판정과 무관하게 지운다. `채택`이어도 대체된 옛 구조는 지우고, `보류(유망)`도 지금 쓰이지 않으면 지운다. 다시 볼 때는 축 파일의 기록을 읽고 git 이력에서 config를 꺼내 재실행한다.
남길 실험을 판정 대신 `현재 상태`로 정하므로, `pipelines/`의 `현재 상태`를 갱신하지 않은 채 정리하면 필요한 디렉토리가 지워진다. 정리 전에 `현재 상태`가 최신인지 먼저 본다.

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

### 2. 쓰이지 않는 실험 디렉토리 목록 생성

```bash
python - <<'EOF'
import re, glob, os
ID = re.compile(r'\b(\d{3}-[a-z0-9-]+)')
exps = {d for d in os.listdir('exp') if os.path.isdir(f'exp/{d}')}
used = set()
for f in [x for x in glob.glob('pipelines/*.md') if not x.endswith('TEMPLATE.md')]:
    sec = None
    for line in open(f, encoding='utf-8'):
        if line.startswith('## '):
            sec = line.strip()
        elif sec == '## 현재 상태' and re.match(r'^- (best|기준):', line):
            used |= set(ID.findall(line)) & exps
for f in [x for x in glob.glob('exp/*.md') if not x.endswith('TEMPLATE.md')]:
    for line in open(f, encoding='utf-8'):
        m = re.match(r'^## `([^`]+)`.*·\s*진행중', line)
        if m:
            used.add(m.group(1))
stack = list(used)
while stack:  # config.yaml에 적힌 exp_id(members, feature_keep.from 등)를 따라간다
    p = f'exp/{stack.pop()}/config.yaml'
    if os.path.exists(p):
        text = '\n'.join(l.split('#')[0] for l in open(p, encoding='utf-8'))  # 주석의 exp_id는 의존이 아니다
        for r in set(ID.findall(text)) & exps - used:
            used.add(r)
            stack.append(r)
unused = sorted(exps - used)
total = 0
for e in unused:
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(f'exp/{e}') for f in fs) / 1e6
    total += size
    print(f'{size:7.1f} MB  exp/{e}')
print(f'쓰이는 실험 {len(used)}개 · 쓰이지 않는 실험 {len(unused)}개 · 합계 {total:.1f} MB')
EOF
```

출력된 목록을 사용자에게 보여주고 확인받은 뒤 지운다. 추적 파일은 `git rm -r exp/<exp_id>`로, 남은 비추적 파일은 디렉토리째 지운다. 지운 실험을 되살릴 때는 `git checkout $(git rev-list -n 1 HEAD -- exp/<exp_id>/config.yaml)^ -- exp/<exp_id>`로 추적 파일을 꺼내고 그 config로 다시 실행한다.

### 2-1. 판정 세션

세션 종료는 판정을 모아서 하기 좋은 시점이다. 실험 직후에는 `진행중`으로만 기록되므로 여기서 확정한다.

판정 세션은 세션 종료 외에 **`진행중`이 5개 이상일 때 새 실험을 시작하기 전에도** 열린다. `CLAUDE.md`의 `실험을 시작하기 전` 참조. 대회 후반에는 제출도 정리도 강제성이 없어져 판정이 밀리므로, 실험 시작이라는 확실히 오는 시점을 트리거로 함께 쓴다.

```bash
grep -Hn "^## .*진행중" $(ls exp/*.md | grep -v TEMPLATE)
grep -Hn "^## .*보류" $(ls exp/*.md | grep -v TEMPLATE)
```

`진행중` 항목마다 세 신호가 어느 방향인지, 엇갈린다면 어디서 엇갈리는지, 판정을 가를 축과 그 비용을 정리해 사용자에게 제시하고 결정을 받는다. 신호가 명백히 한쪽인 항목만 단독으로 판정하고, 그 경우에도 무엇을 근거로 그렇게 판정했는지 함께 보고한다.

`보류` 항목은 **방향별로 묶어 전부 제시한다.** `유망`만 보여주면 `불리`가 시야에서 사라져 사실상 기각과 같아진다. 디렉토리가 있든 없든 다시 보지 않게 되는 것이 실제 손실이다.

```
보류(유망)  3건 — 재판정 값어치 큼
보류(중립)  7건
보류(불리)  4건 — 재시도 조건이 적힌 것이 있는지 확인
```

`보류`가 많은 것 자체는 정상이다. 기각 조건이 좁으므로 대부분의 실험이 여기 머문다. 삭제가 판정과 분리돼 있으므로 보류가 많아도 디렉토리는 쌓이지 않는다. 다만 `보류(유망)`이 여러 개 쌓여 있으면 다음 실험을 늘리기보다 그중 하나를 해소하는 편이 낫다는 것을 알린다.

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
- 어디에도 쓰이지 않는 실험 디렉토리가 (확인 후) 정리됐다
- `진행중` 항목이 사용자와 함께 판정됐거나, 판정에 필요한 정보가 제시됐다
- 쓰이는 실험(현재 구조·best·후보·기준·판정 전, 그리고 그것들이 참조하는 실험)의 디렉토리가 전부 남아 있다
- `보류` 목록이 방향별로 전부 제시됐다
- 시점 기반 헤딩이 없다
- `pipelines/*.md`의 `##`이 스키마 다섯 개와 일치하고, `pipelines/`·`exp/`에 `###`이 없다
