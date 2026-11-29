#!/bin/sh
# 412(DenseLight 세 칸)가 끝나면 413 열 선택 → 414 멤버 학습을 차례로. RAM(15GB)이 둘을 함께 들지 못해 잇는다
cd "D:/projects/딥러닝 실습"
PY="/c/Users/강원우/AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONPATH="D:/projects/딥러닝 실습/.venv/Lib/site-packages"
until grep -q "done fe" exp/412-denselight-seedavg/run_status.txt 2>/dev/null; do sleep 30; done
echo "start 413 $(date +%H:%M)" >> exp/413-mlp-colselect/run_status.txt
"$PY" src/col_select.py exp/413-mlp-colselect/config.yaml > exp/413-mlp-colselect/run.log 2>&1 || { echo "FAILED 413 $(date +%H:%M)" >> exp/413-mlp-colselect/run_status.txt; exit 1; }
echo "done 413 $(date +%H:%M)" >> exp/413-mlp-colselect/run_status.txt
"$PY" src/train.py exp/414-mlp-fe-colsel/config.yaml > exp/414-mlp-fe-colsel/train.log 2>&1 || { echo "FAILED 414 $(date +%H:%M)" >> exp/413-mlp-colselect/run_status.txt; exit 1; }
echo "done 414 $(date +%H:%M)" >> exp/413-mlp-colselect/run_status.txt
