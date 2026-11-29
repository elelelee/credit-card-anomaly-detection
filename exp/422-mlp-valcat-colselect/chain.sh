#!/bin/sh
# 414가 끝나면 422 열 선택 → 423 멤버 → 424 스택 바꿔 넣기를 차례로. 상태는 이 디렉토리의 run_status.txt
cd "D:/projects/딥러닝 실습"
PY="/c/Users/강원우/AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONPATH="D:/projects/딥러닝 실습/.venv/Lib/site-packages"
ST=exp/422-mlp-valcat-colselect/run_status.txt
until tail -1 exp/413-mlp-colselect/run_status.txt 2>/dev/null | grep -qE "done 414|FAILED"; do sleep 60; done
echo "start 422 $(date +%H:%M)" >> $ST
"$PY" src/col_select.py exp/422-mlp-valcat-colselect/config.yaml > exp/422-mlp-valcat-colselect/run.log 2>&1 || { echo "FAILED 422 $(date +%H:%M)" >> $ST; exit 1; }
echo "done 422 $(date +%H:%M)" >> $ST
"$PY" src/train.py exp/423-mlp-valcat-colsel/config.yaml > exp/423-mlp-valcat-colsel/train.log 2>&1 || { echo "FAILED 423 $(date +%H:%M)" >> $ST; exit 1; }
echo "done 423 $(date +%H:%M)" >> $ST
"$PY" src/seq_stack.py exp/424-stack-swap-mlpvalcat-colsel/config.yaml > exp/424-stack-swap-mlpvalcat-colsel/run.log 2>&1 || { echo "FAILED 424 $(date +%H:%M)" >> $ST; exit 1; }
echo "done 424 $(date +%H:%M)" >> $ST
