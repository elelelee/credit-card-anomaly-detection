"""Colab에서 언어 모델 실험(src/lm.py)을 돌릴 노트북과 데이터 묶음을 만든다. 실행: python src/colab_build.py <exp_id> ...

사용자 결정(2026-11-28): 로컬 GPU(8 GB)로는 LM 변형 다섯이 며칠 걸려 Colab의 큰 GPU에서 돌린다.

산출물(data/processed/colab/, 언제든 다시 만들 수 있다):
- s6e11_data.zip: folds.csv + data/raw의 train·test·sample_submission·원본 CSV. Drive(MyDrive/s6e11_lm)에 한 번 올리면 이후
  세션이 다시 쓴다
- s6e11_lm.ipynb: src의 lm.py·data.py·metric.py·curves.py와 실험 config를 그대로 담은 노트북. 노트북은 손으로 고치지 않는다 —
  코드나 config가 바뀌면 이 스크립트로 다시 만든다(같은 코드를 따로 관리하지 않으려고)

노트북이 하는 일
1. Drive를 붙이고 데이터 묶음을 찾는다. 없으면 업로드를 받아 Drive에 저장한다(sha256으로 같은 묶음인지 확인)
2. 코드를 /content/proj에 쓰고, 실험 디렉토리는 Drive(MyDrive/s6e11_lm/exp/<id>)에 둔다. 런타임이 끊겨도 fold 결과와
   학습 상태(lm.py의 resume 파일)가 Drive에 남아, 노트북을 다시 실행하면 이어 간다
3. 사전학습 모델을 Hugging Face 공식 저장소에서 받는다
4. 대기열을 한 GPU에 여러 개 함께 띄운다(GPU 메모리·CPU 수·RAM으로 개수를 정한다). 실패하면 두 번까지 다시 띄운다
5. 끝난(또는 fold 일부가 끝난) 실험의 결과를 zip으로 내려받는다. lpcol(열별 로그 가능도, fold당 0.4 GB)·ckpt·config는
   넣지 않는다 — config는 로컬이 원본이다. 로컬에서 풀기: unzip -o <zip> -d exp/
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "colab"
CODE = ["src/lm.py", "src/data.py", "src/metric.py", "src/curves.py"]
DATA = ["folds.csv", "data/raw/train.csv", "data/raw/test.csv", "data/raw/sample_submission.csv",
        "data/raw/original/credit_card_fraud_2026.csv"]
# 사전학습 모델 이름(config base) → Hugging Face 공식 저장소
HF_REPO = {"distilgpt2": "distilbert/distilgpt2", "gpt2": "openai-community/gpt2",
           "gpt2-medium": "openai-community/gpt2-medium", "distilroberta-base": "distilbert/distilroberta-base",
           "roberta-base": "FacebookAI/roberta-base"}
TRANSFORMERS = "5.24.0"  # 로컬 .venv와 같은 판


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_data():
    """데이터 묶음. 원본 파일보다 새것이면 다시 만들지 않는다."""
    z = OUT / "s6e11_data.zip"
    newest = max((ROOT / f).stat().st_mtime for f in DATA)
    if not z.exists() or z.stat().st_mtime < newest:
        tmp = z.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for f in DATA:
                zf.write(ROOT / f, f)
        tmp.replace(z)
    return z, sha256(z)


def cell(kind, text):
    lines = text.strip("\n").splitlines(keepends=True)
    c = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


SETUP = r'''
# 1. Drive · 데이터 묶음 · 코드
import hashlib, os, pathlib, shutil, subprocess, sys, time, zipfile
from google.colab import drive
drive.mount('/content/drive')
W = pathlib.Path('/content/drive/MyDrive/s6e11_lm')   # 결과·학습 상태가 남는 곳
P = pathlib.Path('/content/proj')                     # 코드·데이터(런타임 디스크)
(W / 'exp').mkdir(parents=True, exist_ok=True)
P.mkdir(exist_ok=True)

def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

dz = W / 's6e11_data.zip'
parts = sorted(W.glob('s6e11_data.p[0-9]'))  # Drive 커넥터는 한 번에 7 MB까지라 조각으로 올라온다
if (not dz.exists() or _sha(dz) != DATA_SHA) and parts:
    with open('/content/s6e11_data.zip', 'wb') as out:
        for p_ in parts:
            out.write(p_.read_bytes())
    if _sha('/content/s6e11_data.zip') == DATA_SHA:
        shutil.copy('/content/s6e11_data.zip', dz)
if not dz.exists() or _sha(dz) != DATA_SHA:
    from google.colab import files
    print('s6e11_data.zip을 골라 주세요 (처음 한 번만 — 이후에는 Drive의 것을 씁니다)')
    up = files.upload()
    name = next(iter(up))
    shutil.move(name, dz)
assert _sha(dz) == DATA_SHA, '데이터 묶음이 이 노트북을 만들 때의 것과 다릅니다. colab_build.py로 다시 만드세요'
if not (P / 'data/raw/train.csv').exists():
    zipfile.ZipFile(dz).extractall(P)

for rel, text in CODE.items():
    f = P / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding='utf-8')
(P / 'exp').mkdir(exist_ok=True)
for e, text in CONFIGS.items():
    d = W / 'exp' / e
    d.mkdir(exist_ok=True)
    c = d / 'config.yaml'
    started = any(d.glob('lp_valid_f*.npy')) or any(d.glob('ckpt/*.pt'))
    if c.exists() and c.read_text(encoding='utf-8') != text and started:
        print(f'[주의] {e}: Drive의 config가 다르고 이미 시작된 실험이라 바꾸지 않습니다')
    else:
        c.write_text(text, encoding='utf-8')
    link = P / 'exp' / e
    if not link.exists():
        link.symlink_to(d, target_is_directory=True)
(P / 'colab_queue.py').write_text(RUNNER, encoding='utf-8')
print('준비 끝:', ', '.join(CONFIGS))
'''

MODELS = r'''
# 2. 패키지 · 사전학습 모델 (Hugging Face 공식 저장소)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'transformers=={TRANSFORMERS}'], check=False)
from huggingface_hub import snapshot_download
for base, repo in BASES.items():
    d = P / 'data/raw/pretrained' / base
    if not (d / 'model.safetensors').exists():
        snapshot_download(repo, local_dir=str(d), allow_patterns=['*.json', '*.txt', 'model.safetensors'])
    print(base, '←', repo, sorted(x.name for x in d.iterdir() if x.is_file()))
'''

RUNNER = r'''
# 대기열 실행기 (/content/proj/colab_queue.py) — 노트북 셀과 따로 도는 프로세스. 셀이 비어 있어 상태 확인 셀을 돌릴 수 있다.
# 한 GPU에 여러 실험을 함께 띄우고, 실패한 실험은 두 번까지 다시 띄운다. 진행은 Drive의 queue.log에 남긴다
import json, os, pathlib, subprocess, sys, time
import torch
P = pathlib.Path(__file__).resolve().parent
cfg = json.loads((P / 'colab_queue.json').read_text(encoding='utf-8'))
W, QUEUE = pathlib.Path(cfg['W']), cfg['queue']
qlog = open(W / 'queue.log', 'a', encoding='utf-8')
def say(*a):
    qlog.write(time.strftime('%m-%d %H:%M ') + ' '.join(map(str, a)) + '\n')
    qlog.flush()
g = torch.cuda.get_device_properties(0)
mem = g.total_memory / 2**30
ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30
done = lambda e: (W / 'exp' / e / 'metrics.json').exists()
todo = [e for e in QUEUE if not done(e)]
# 실험 하나: GPU 약 4~7 GB(학습 상태 + 점수 batch), RAM 약 5 GB(문자열 읽기·토큰화), CPU 1코어(작은 batch라 kernel을 띄우는
# CPU 속도에 묶인다). 메모리 상한은 실험마다 GPU의 30%로 둔다 — 상한이지 예약이 아니다
N = max(1, min(len(todo), int(mem // 7), int(ram // 6), max(1, (os.cpu_count() or 2) - 1)))
say(f'시작 {g.name} · GPU {mem:.0f} GB · RAM {ram:.0f} GB · CPU {os.cpu_count()} → 동시에 {N}개: {todo}')
env = dict(os.environ, PYTHONIOENCODING='utf-8', LM_VRAM_FRACTION='0.3', OMP_NUM_THREADS='2',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TOKENIZERS_PARALLELISM='false')
running, tries = {}, {}
_log = lambda e: W / 'exp' / e / 'train.log'
_size = lambda f: f.stat().st_size if f.exists() else 0


def _loaded(e, offset):  # 데이터 읽기·토큰화(RAM 최대)가 끝났는가 — 다음 실험을 띄우기 전에 기다린다
    f = _log(e)
    if _size(f) <= offset:
        return False
    with open(f, 'rb') as fh:
        fh.seek(offset)
        return '행 길이 평균' in fh.read().decode('utf-8', errors='replace')


while todo or running:
    for e, (pr, fh, t0, off) in list(running.items()):
        if pr.poll() is None:
            continue
        fh.close()
        del running[e]
        if pr.returncode == 0 and done(e):
            say(e, '끝', f'({(time.time() - t0) / 3600:.1f}시간)')
        elif pr.returncode == 0:  # 정상 종료했는데 fold가 남았다(있을 수 없는 경우) → 다시
            todo.insert(0, e)
        else:
            tail = (W / 'exp' / e / 'run.log').read_text(encoding='utf-8', errors='replace')[-800:]
            say(e, f'실패(exit {pr.returncode}, 시도 {tries[e]})\n' + tail)
            if tries[e] < 3:
                todo.insert(0, e)
    starting = [e for e, (_, _, t0, off) in running.items() if not _loaded(e, off) and time.time() - t0 < 900]
    if todo and len(running) < N and not starting:
        e = todo.pop(0)
        tries[e] = tries.get(e, 0) + 1
        fh = open(W / 'exp' / e / 'run.log', 'a', encoding='utf-8')
        fh.write(f'\n===== {time.strftime("%m-%d %H:%M")} Colab {g.name} 시도 {tries[e]}\n')
        fh.flush()
        off = _size(_log(e))
        pr = subprocess.Popen([sys.executable, 'src/lm.py', f'exp/{e}/config.yaml'], cwd=P, env=env,
                              stdout=fh, stderr=subprocess.STDOUT)
        running[e] = (pr, fh, time.time(), off)
        say(e, '시작', f'(시도 {tries[e]})')
    time.sleep(20)
say('대기열 끝', {e: done(e) for e in QUEUE})
'''

START = r'''
# 3. 대기열 시작 — 실행기를 셀과 따로 띄운다(이미 돌고 있으면 그대로 둔다). 런타임이 끊긴 뒤에는 1·2·3번을 다시 실행하면 이어 간다
import json
(P / 'colab_queue.json').write_text(json.dumps({'W': str(W), 'queue': QUEUE}), encoding='utf-8')
alive = subprocess.run(['pgrep', '-f', 'colab_queue.py'], capture_output=True, text=True).stdout.split()
if alive:
    print('실행기가 이미 돌고 있습니다:', alive)
else:
    subprocess.Popen([sys.executable, str(P / 'colab_queue.py')], cwd=P, start_new_session=True,
                     stdout=open(W / 'queue_stdout.log', 'a'), stderr=subprocess.STDOUT)
    time.sleep(5)
    print((W / 'queue.log').read_text(encoding='utf-8')[-600:] if (W / 'queue.log').exists() else '(queue.log 아직 없음)')
'''

WATCH = r'''
# 4. 진행 보기 — 최대 50분 동안 10분마다 실험별 train.log 마지막 줄과 queue.log 새 줄을 보여 준다(셀이 도는 동안 런타임이 쉬지 않는다)
def _tail(f, n=1):
    return f.read_text(encoding='utf-8', errors='replace').strip().splitlines()[-n:] if f.exists() else []
q0 = 0
t_end = time.time() + 50 * 60
while True:
    alive = subprocess.run(['pgrep', '-f', 'colab_queue.py'], capture_output=True, text=True).stdout.split()
    print(time.strftime('%H:%M'), '실행기', '돎' if alive else '없음',
          subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip())
    for e in QUEUE:
        d = W / 'exp' / e
        st = '끝' if (d / 'metrics.json').exists() else f"fold {len(list(d.glob('lp_valid_f*.npy')))}/5"
        print(f'  {e} [{st}] ' + ' | '.join(x[:140] for x in _tail(d / 'train.log')))
    if (W / 'queue.log').exists():
        with open(W / 'queue.log', 'rb') as fh:
            fh.seek(q0)
            new = fh.read().decode('utf-8', errors='replace').strip()
        q0 = (W / 'queue.log').stat().st_size
        if new:
            print('  queue.log:\n    ' + new.replace(chr(10), chr(10) + '    '))
    if not alive or time.time() > t_end:
        break
    time.sleep(600)
'''

PACK = r'''
# 5. 결과 내려받기 — 끝난 실험과 fold 일부가 끝난 실험의 산출물(lpcol·ckpt·config 제외)
out = W / f'results_{time.strftime("%m%d_%H%M")}.zip'
n = 0
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for e in QUEUE:
        d = W / 'exp' / e
        if not any(d.glob('lp_valid_f*.npy')):
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and not f.name.startswith('lpcol_') and f.name != 'config.yaml' \
                    and f.suffix in ('.npy', '.json', '.npz', '.png', '.log'):
                z.write(f, f'{e}/{f.name}')
                n += 1
print(out, f'{n}개 파일, {out.stat().st_size / 2**20:.1f} MB')
from google.colab import files
files.download(str(out))
'''


def main(exp_ids):
    OUT.mkdir(parents=True, exist_ok=True)
    configs, bases = {}, {}
    for e in exp_ids:
        cfg_path = ROOT / "exp" / e / "config.yaml"
        text = cfg_path.read_text(encoding="utf-8")
        cfg = yaml.safe_load(text)
        assert cfg["exp_id"] == e and cfg["model"]["type"] == "lm", e
        base = cfg["model"]["params"]["base"]
        bases[base] = HF_REPO[base]
        configs[e] = text
    code = {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in CODE}
    dz, sha = build_data()
    head = (f"QUEUE = {exp_ids!r}\nRUNNER = {RUNNER!r}\nDATA_SHA = {sha!r}\nTRANSFORMERS = {TRANSFORMERS!r}\nBASES = {bases!r}\n"
            f"CODE = {code!r}\nCONFIGS = {configs!r}\n")
    intro = (
        "# S6E11 언어 모델 실험 (src/colab_build.py가 만든 노트북 — 손으로 고치지 말 것)\n\n"
        f"대기열: {', '.join(exp_ids)}\n\n"
        "1. 런타임 → 런타임 유형 변경 → GPU 선택\n"
        "2. 런타임 → 모두 실행. Drive 접근 허용 창이 뜨면 허용\n"
        "3. 처음 한 번은 업로드 창에서 `s6e11_data.zip`을 고른다(이후에는 Drive의 것을 쓴다)\n"
        "4. 3번 셀이 대기열이 끝날 때까지 돈다. 런타임이 끊기면 다시 '모두 실행' — 끝난 fold와 학습 상태는 Drive에 있어 이어 간다\n"
        "5. 4번 셀이 결과 zip을 내려받는다. 중간 결과가 필요하면 3번 셀을 멈추고 4번 셀만 실행한 뒤 3번을 다시 실행한다\n")
    nb = {"nbformat": 4, "nbformat_minor": 0,
          "metadata": {"colab": {"provenance": []}, "accelerator": "GPU",
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": [cell("markdown", intro), cell("code", "# 0. 이 노트북에 담긴 코드·설정\n" + head),
                    cell("code", SETUP), cell("code", MODELS), cell("code", START),
                    cell("code", WATCH), cell("code", PACK)]}
    # 같은 내용을 파일로도 둔다 — Drive에 올려 두면 Colab에서 exec(open(...).read())로 0번 셀을 대신한다
    (OUT / "s6e11_head.py").write_text(head, encoding="utf-8")
    nb_path = OUT / "s6e11_lm.ipynb"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{nb_path} ({nb_path.stat().st_size / 2**10:.0f} KB)\n{dz} ({dz.stat().st_size / 2**20:.1f} MB, sha256 {sha[:12]})")


if __name__ == "__main__":
    main(sys.argv[1:])
