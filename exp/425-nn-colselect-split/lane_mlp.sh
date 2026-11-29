#!/bin/sh
# 425 MLP 줄(src/col_select.py): 스택에 든 mlp-valcat 먼저, 그다음 mlp-fe. 칸마다 열 선택(425) → 고른 열로 멤버(426). 끝에 스택 바꿔 넣기 427·428.
# 다른 줄(lane_ablate.sh)과 동시에 돈다. 스택(RAM 약 6GB)은 선택 두 개와 겹치지 않게 이 줄 끝에 둔다. 상태는 run_status.txt
cd "D:/projects/딥러닝 실습"
PY="/c/Users/강원우/AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONPATH="D:/projects/딥러닝 실습/.venv/Lib/site-packages"
ST=exp/425-nn-colselect-split/run_status.txt
for cell in mlp-valcat mlp-fe; do
  echo "start 425 $cell $(date +%H:%M)" >> $ST
  if "$PY" src/col_select.py exp/425-nn-colselect-split/$cell/config.yaml > exp/425-nn-colselect-split/$cell/run.log 2>&1; then
    echo "done 425 $cell $(date +%H:%M)" >> $ST
    "$PY" src/train.py exp/426-nn-colsel-split/$cell/config.yaml > exp/426-nn-colsel-split/$cell/train.log 2>&1 \
      && echo "done 426 $cell $(date +%H:%M)" >> $ST || echo "FAILED 426 $cell $(date +%H:%M)" >> $ST
  else
    echo "FAILED 425 $cell $(date +%H:%M)" >> $ST
  fi
done
for n in 427-stack-swap-mlpvalcat-split 428-stack-swap-mlpfe-split; do
  echo "start $n $(date +%H:%M)" >> $ST
  "$PY" src/seq_stack.py exp/$n/config.yaml > exp/$n/run.log 2>&1 && echo "done $n $(date +%H:%M)" >> $ST || echo "FAILED $n $(date +%H:%M)" >> $ST
done
