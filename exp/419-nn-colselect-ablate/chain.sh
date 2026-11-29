#!/bin/sh
# 422→423→424(mlp-valcat 열 선택·멤버·바꿔 넣기, 사용자 결정 "TabM보다 먼저")가 끝나면 칸마다 419 열 선택 → 420 멤버 학습을 차례로. 한 칸이 실패해도 다음 칸으로 간다
cd "D:/projects/딥러닝 실습"
PY="/c/Users/강원우/AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONPATH="D:/projects/딥러닝 실습/.venv/Lib/site-packages"
ST=exp/419-nn-colselect-ablate/run_status.txt
until tail -1 exp/422-mlp-valcat-colselect/run_status.txt 2>/dev/null | grep -qE "done 424|FAILED"; do sleep 60; done
for cell in tabm-fe dcn-fe deepfm-fe denselight-fe mlpplr-fe resnet-fe realmlp-fe; do
  echo "start 419 $cell $(date +%H:%M)" >> $ST
  if "$PY" src/col_select_ablate.py exp/419-nn-colselect-ablate/$cell/config.yaml > exp/419-nn-colselect-ablate/$cell/run.log 2>&1; then
    echo "done 419 $cell $(date +%H:%M)" >> $ST
    "$PY" src/train.py exp/420-nn-fe-colsel/$cell/config.yaml > exp/420-nn-fe-colsel/$cell/train.log 2>&1 \
      && echo "done 420 $cell $(date +%H:%M)" >> $ST || echo "FAILED 420 $cell $(date +%H:%M)" >> $ST
  else
    echo "FAILED 419 $cell $(date +%H:%M)" >> $ST
  fi
done
