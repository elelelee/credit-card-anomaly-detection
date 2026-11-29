#!/bin/sh
# 425 지우기 중요도 줄(src/col_select_ablate.py): 칸마다 열 선택(425) → 고른 열로 멤버(426). lane_mlp.sh와 동시에 돈다. 한 칸이 실패해도 다음 칸으로 간다
cd "D:/projects/딥러닝 실습"
PY="/c/Users/강원우/AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
export PYTHONIOENCODING=utf-8 PYTHONPATH="D:/projects/딥러닝 실습/.venv/Lib/site-packages"
ST=exp/425-nn-colselect-split/run_status.txt
for cell in tabm-fe dcn-fe deepfm-fe denselight-fe mlpplr-fe resnet-fe realmlp-fe; do
  echo "start 425 $cell $(date +%H:%M)" >> $ST
  if "$PY" src/col_select_ablate.py exp/425-nn-colselect-split/$cell/config.yaml > exp/425-nn-colselect-split/$cell/run.log 2>&1; then
    echo "done 425 $cell $(date +%H:%M)" >> $ST
    "$PY" src/train.py exp/426-nn-colsel-split/$cell/config.yaml > exp/426-nn-colsel-split/$cell/train.log 2>&1 \
      && echo "done 426 $cell $(date +%H:%M)" >> $ST || echo "FAILED 426 $cell $(date +%H:%M)" >> $ST
  else
    echo "FAILED 425 $cell $(date +%H:%M)" >> $ST
  fi
done
