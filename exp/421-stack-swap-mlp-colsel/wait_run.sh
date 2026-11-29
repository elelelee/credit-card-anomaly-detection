#!/bin/sh
# 414가 끝나면 421을 돌린다
cd "D:/projects/딥러닝 실습"
PY="/c/Users/강원우/AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONPATH="D:/projects/딥러닝 실습/.venv/Lib/site-packages"
until tail -1 exp/413-mlp-colselect/run_status.txt 2>/dev/null | grep -qE "done 414|FAILED"; do sleep 60; done
tail -1 exp/413-mlp-colselect/run_status.txt | grep -q "done 414" || exit 1
"$PY" src/seq_stack.py exp/421-stack-swap-mlp-colsel/config.yaml > exp/421-stack-swap-mlp-colsel/run.log 2>&1
