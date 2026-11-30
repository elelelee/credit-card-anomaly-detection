#!/bin/sh
# 430(스택, RAM 약 6GB) 다음 429(DenseLight 결정적 재실행). 425 지우기 중요도 줄과 함께 돈다. 상태는 이 디렉토리의 run_status.txt
cd "D:/projects/딥러닝 실습"
PY="/c/Users/강원우/AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONPATH="D:/projects/딥러닝 실습/.venv/Lib/site-packages"
ST=exp/430-stack-t008-add-colsel-split/run_status.txt
echo "start 430 $(date +%H:%M)" >> $ST
"$PY" src/seq_stack.py exp/430-stack-t008-add-colsel-split/config.yaml > exp/430-stack-t008-add-colsel-split/run.log 2>&1 && echo "done 430 $(date +%H:%M)" >> $ST || echo "FAILED 430 $(date +%H:%M)" >> $ST
echo "start 429 $(date +%H:%M)" >> $ST
"$PY" src/train.py exp/429-denselight-fe-detrerun/config.yaml > exp/429-denselight-fe-detrerun/train.log 2>&1 && echo "done 429 $(date +%H:%M)" >> $ST || echo "FAILED 429 $(date +%H:%M)" >> $ST
