#!/bin/sh
# 412 세 칸을 차례로 (raw → valcat → fe). 기본 인터프리터 + venv 패키지로 실행(064 조건 참조)
cd "D:/projects/딥러닝 실습"
PY="/c/Users/강원우/AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONPATH="D:/projects/딥러닝 실습/.venv/Lib/site-packages"
for cell in raw valcat fe; do
  "$PY" src/train.py exp/412-denselight-seedavg/$cell/config.yaml > exp/412-denselight-seedavg/$cell/train.log 2>&1 || echo "FAILED $cell" >> exp/412-denselight-seedavg/run_status.txt
  echo "done $cell $(date +%H:%M)" >> exp/412-denselight-seedavg/run_status.txt
done
