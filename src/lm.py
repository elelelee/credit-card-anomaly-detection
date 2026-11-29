"""target-first 언어 모델 멤버 (03-nn, config model.type: lm). 실행: python src/lm.py exp/<exp_id>/config.yaml [--bench]

행을 라벨 먼저 쓴 토큰 열로 바꿔 사전학습 GPT-2(data/raw/pretrained/<base>)를 학습하고, 두 라벨에서의 로그 가능도
차로 점수를 낸다(생성형 분류기). 방법은 Chris Deotte(S6E10 1위)의 target-first GPT-2이고, 압축 형식은 megayak의
공개 설명(열마다 학습 토큰 하나 + 값의 GPT-2 BPE 토큰)을 따라 새로 구현했다(`docs/competition-spec.md` `공개 노트북 방법`).

행 형식: [BOS, 라벨] 다음에 24개 열을 행·epoch마다 새로 섞은 순서로 [열 토큰, 값 토큰들...]. 값 토큰은 CSV 문자열
그대로를 앞에 공백을 붙여 GPT-2 BPE로 자른 것이다(생성기가 쓴 "열 is 값, " 글의 값 토큰과 같다).
- 예측 대상: 열 토큰 자리에서 값의 첫 토큰, 값 토큰 자리에서 다음 값 토큰, 값의 마지막 토큰 자리에서 END.
  END가 있어야 " 5"와 " 5.5" 같은 접두 관계에서 확률이 정규화된다. 열 순서는 라벨과 무관하게 무작위라 열 토큰은 예측하지 않는다
- softmax는 train·test·원본에 실제로 나오는 값 토큰 + END로 제한한다. 출력 가중치는 입력 임베딩과 묶여 있다(GPT-2와 같다)
- 새 토큰 초기화: 열 토큰 = 열 이름 BPE 토큰 임베딩 평균, 라벨 = " False"/" True", END = ","(생성기의 구분자), BOS = <|endoftext|>

학습: (1) replica — 원본 데이터(Credit Card Fraud Detection 2026, 2만 행)로 replica_epochs. 생성기가 원본으로 학습된 것을
흉내 낸다. fold와 무관하므로 한 번 학습해 ckpt/replica.pt를 모든 fold가 쓴다. (2) fold — replica에서 시작해 바깥 fold k를 뺀
train 행으로 epochs. 학습률은 단계마다 warmup 후 선형 감쇠. epoch 수는 고정이고 멈춤 시점을 고르지 않는다(nested 규칙에서
고를 것이 없다). 곡선용으로 epoch마다 검증 fold 표본 2만 행·학습 행 표본 2만 행을 열 순서 1개로 매기지만 기록에만 쓴다.

점수: 행마다 열 순서 K개(검증 orders_valid, test orders_test)에서 log p(값들 | 라벨)를 두 라벨로 잰다(같은 순서를 두 라벨이
공유). log-odds = logsumexp_순서(True) − logsumexp_순서(False) + 학습 행의 사전 log-odds. test는 fold 모델 5개의 log-odds 평균.
변형 (params, 2026-11-28 — 공개 LM 넷과 다르게 틀리는 언어 모델을 만들려는 것):
- mode: gen(기본, 위의 생성형) | disc(판별형). disc는 라벨을 앞에 쓰지 않고 [BOS, BOS, 열 칸들..., CLS]를 읽은 뒤 CLS 자리의
  은닉 상태로 라벨 둘 중 하나를 맞힌다(출력 가중치는 라벨 토큰 임베딩 둘). 손실은 행마다 교차 엔트로피 하나다. 점수는 열 순서
  K개에서 낸 p(라벨 | 행)의 평균의 log-odds이고 사전 log-odds를 더하지 않는다(분류기가 이미 배운다). 열별 로그 가능도는 없다
- value_tokens: bpe(기본) | char. char는 숫자 값(-?digits[.digits])을 GPT-2 BPE 묶음이 아니라 글자 하나씩(0~9, '.', '-')의
  토큰으로 쓴다. 숫자가 아닌 값은 BPE 그대로다. 행이 길어져 학습·점수가 느려진다
- base: data/raw/pretrained/<base>의 모델. GPT-2 계열(왼쪽→오른쪽) 외에 RoBERTa 계열(양방향, 같은 byte-level BPE)도
  disc로만 쓸 수 있다 — 양방향 모델은 뒤의 토큰을 보므로 생성형 가능도를 낼 수 없다
- col_order: random(기본, 행·epoch마다 섞음) | fixed(train.csv 열 순서 그대로). fixed면 순서 K개가 모두 같으므로 orders 1을 쓴다
- amp: auto(기본) | bf16 | fp16. auto는 compute capability 8.0 이상(A100·L4·RTX 30xx~)이면 bf16, 아니면(Colab T4 7.5)
  fp16 + loss scaling이다. 로컬 RTX 5060은 bf16으로 이전과 같다
- keep_ckpt: true(기본) | false. false면 fold 점수를 저장한 뒤 그 fold 모델을, 모든 fold가 끝나면 replica를 지운다
  (Colab에서 Drive 용량을 아끼려고. 점수 파일이 있으면 fold를 건너뛰므로 이어 돌리기에는 필요 없다)
- 환경 변수 LM_VRAM_FRACTION: config vram_fraction을 덮어쓴다(한 GPU에 여러 실험을 함께 띄울 때 몫을 나눈다)
산출물: oof.npy·pred.npy(확률 = sigmoid(log-odds), float32), lp_valid_f{k}.npy(검증 행 [행, K, 2] 로그 가능도),
lp_test_f{k}.npy, lpcol_valid_f{k}.npy·lpcol_test_f{k}.npy(같은 값을 열별로 나눈 [행, K, 2, 24], 열은 train.csv 순서),
ckpt/fold{k}.pt(fold 모델), metrics.json, curves.npz·curves.png. fold 결과 파일이 있으면 그 fold는 건너뛴다(이어 돌리기).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import curves as curves_mod
from data import RAW, ROOT, TARGET, load_folds, load_test_ids
from metric import competition_metric

PRETRAINED = RAW / "pretrained"


def _dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_AMP = {"dtype": torch.bfloat16, "scale": False}  # main()이 장치에 맞게 정한다


def _set_amp(dev, want="auto"):
    """autocast 형식을 정한다. bf16은 compute capability 8.0 이상에서만 하드웨어로 돈다(T4는 7.5 → fp16 + GradScaler)."""
    if want == "auto":
        want = "bf16" if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] >= 8 else "fp16"
    if want not in ("bf16", "fp16"):
        raise ValueError(f"amp는 auto | bf16 | fp16: {want}")
    _AMP["dtype"] = torch.bfloat16 if want == "bf16" else torch.float16
    _AMP["scale"] = want == "fp16" and dev.type == "cuda"
    return want


def _autocast(dev):
    return torch.autocast(dev.type, dtype=_AMP["dtype"], enabled=dev.type == "cuda")


# ---------------------------------------------------------------- 토큰화


def load_frames():
    """(cols, train 문자열 DataFrame(folds.csv 순서), y, fold, test 문자열 DataFrame(sample_submission 순서), 원본 문자열, 원본 y)."""
    folds = load_folds()
    tr = pd.read_csv(RAW / "train.csv", dtype=str, keep_default_na=False)
    te = pd.read_csv(RAW / "test.csv", dtype=str, keep_default_na=False)
    og = pd.read_csv(RAW / "original" / "credit_card_fraud_2026.csv", dtype=str, keep_default_na=False)
    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    tr["id"] = tr["id"].astype(np.int64)
    tr = folds.merge(tr, on="id", how="left", validate="one_to_one")
    y = tr[TARGET].astype(float).astype(np.int8).to_numpy()
    fold = tr["fold"].to_numpy(np.int8)
    te["id"] = te["id"].astype(np.int64)
    te = te.set_index("id").loc[load_test_ids()].reset_index()
    y_og = og[TARGET].astype(float).astype(np.int8).to_numpy()
    return cols, tr[cols], y, fold, te[cols], og[cols], y_og


class Vocab:
    """값 문자열 → GPT-2 BPE 토큰. 새 토큰(열 24 + 라벨 2 + END)은 GPT-2 어휘 뒤에 붙인다."""

    def __init__(self, tokenizer, cols, frames, value_tokens="bpe"):
        self.tok = tokenizer
        self.cols = cols
        n0 = len(tokenizer)  # GPT-2 50257, RoBERTa 50265
        # GPT-2는 bos = eos = <|endoftext|>, RoBERTa는 <s>
        self.bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        self.col_id = {c: n0 + i for i, c in enumerate(cols)}
        self.label_id = [n0 + len(cols), n0 + len(cols) + 1]  # False, True
        self.end_id = n0 + len(cols) + 2
        self.cls_id = n0 + len(cols) + 3  # 판별형(mode: disc)에서 행 끝에 붙이는 토큰
        self.n_total = n0 + len(cols) + 4
        self.values = {}  # 열 → {문자열: 토큰 id 목록}
        if value_tokens not in ("bpe", "char"):
            raise ValueError(f"value_tokens는 bpe | char: {value_tokens}")
        import re

        num = re.compile(r"-?\d+(\.\d+)?$")
        ch = {c: tokenizer.convert_tokens_to_ids(c) for c in "0123456789.-"}
        assert all(isinstance(v, int) and v != tokenizer.unk_token_id for v in ch.values()), "글자 토큰이 어휘에 없다"
        for c in cols:
            uniq = pd.unique(pd.concat([f[c] for f in frames], ignore_index=True))
            enc = tokenizer([" " + s for s in uniq], add_special_tokens=False)["input_ids"]
            if value_tokens == "char":  # 숫자 값은 글자 하나가 토큰 하나
                enc = [[ch[x] for x in s] if num.match(s) else e for s, e in zip(uniq, enc)]
            self.values[c] = dict(zip(uniq, enc))
        used = sorted({t for c in cols for ids in self.values[c].values() for t in ids})
        self.out_ids = np.array(used + [self.end_id], dtype=np.int64)  # 제한 softmax의 토큰(full id)
        self.out_index = {t: i for i, t in enumerate(self.out_ids.tolist())}
        self.max_len = max(len(ids) for c in cols for ids in self.values[c].values())
        self.W = 1 + self.max_len  # 열 하나의 칸 폭: 열 토큰 + 값 토큰

    def encode(self, df):
        """(tok [n, 열, W] int32 — full id, 빈칸 0 / tgt [n, 열, W] int16 — 제한 softmax 번호, 빈칸 −1 / seglen [n, 열] int8)."""
        n, C, W = len(df), len(self.cols), self.W
        tok = np.zeros((n, C, W), np.int32)
        tgt = np.full((n, C, W), -1, np.int16)
        seglen = np.zeros((n, C), np.int8)
        for j, c in enumerate(self.cols):
            table = self.values[c]
            uniq, inv = np.unique(df[c].to_numpy(), return_inverse=True)
            ut = np.zeros((len(uniq), W), np.int32)
            ug = np.full((len(uniq), W), -1, np.int16)
            ul = np.zeros(len(uniq), np.int8)
            for u, s in enumerate(uniq):
                ids = table[s]
                ut[u, 0] = self.col_id[c]
                ut[u, 1:1 + len(ids)] = ids
                nxt = ids + [self.end_id]  # 열 토큰 자리 → 첫 값 토큰, ..., 마지막 값 토큰 자리 → END
                ug[u, :len(nxt)] = [self.out_index[t] for t in nxt]
                ul[u] = 1 + len(ids)
            tok[:, j], tgt[:, j], seglen[:, j] = ut[inv], ug[inv], ul[inv]
        return tok, tgt, seglen


# ---------------------------------------------------------------- 모델


class TargetFirstLM(torch.nn.Module):
    def __init__(self, base_dir, vocab):
        super().__init__()
        from transformers import AutoModel

        # GPT-2 계열은 GPT2Model(이전과 같은 모듈 이름이라 저장된 가중치를 그대로 읽는다), RoBERTa 계열은 RobertaModel
        self.body = AutoModel.from_pretrained(base_dir, attn_implementation="sdpa")
        old = self.body.get_input_embeddings().weight.data.clone()
        self.body.resize_token_embeddings(vocab.n_total)
        wte = self.body.get_input_embeddings().weight.data
        tk = vocab.tok

        def mean_emb(text):
            ids = tk(text, add_special_tokens=False)["input_ids"]
            return old[ids].mean(0)

        for c, i in vocab.col_id.items():
            wte[i] = mean_emb(" " + c.replace("_", " "))
        wte[vocab.label_id[0]] = mean_emb(" False")
        wte[vocab.label_id[1]] = mean_emb(" True")
        wte[vocab.end_id] = mean_emb(",")
        wte[vocab.cls_id] = mean_emb(" fraud")
        self.register_buffer("out_ids", torch.as_tensor(vocab.out_ids), persistent=False)
        self.register_buffer("lab_ids", torch.as_tensor(vocab.label_id), persistent=False)

    def _emb(self):
        return self.body.get_input_embeddings().weight

    def forward_disc(self, ids, attn):
        """판별형: 행 끝(CLS 자리)의 은닉 상태로 낸 log p(라벨 | 행) [B, 2] (False, True)."""
        h = self.body(input_ids=ids, attention_mask=attn).last_hidden_state
        last = attn.long().sum(1) - 1
        hc = h[torch.arange(ids.shape[0], device=ids.device), last]
        return torch.log_softmax((hc @ self._emb()[self.lab_ids].T).float(), dim=-1)

    def forward(self, ids, attn, tgt, colid=None, n_cols=0):
        """행별 로그 가능도 합 [B]와 대상 토큰 수 [B]. tgt −1은 건너뛴다.
        colid([B, L] 열 번호)를 주면 열별 로그 가능도 합 [B, n_cols]도 함께 돌려준다."""
        h = self.body(input_ids=ids, attention_mask=attn).last_hidden_state
        sel = tgt >= 0
        hs = h[sel]
        logits = hs @ self._emb()[self.out_ids].T
        lp = torch.log_softmax(logits.float(), dim=-1).gather(1, tgt[sel].long()[:, None])[:, 0]
        r_idx = sel.nonzero()[:, 0]
        row = torch.zeros(ids.shape[0], device=ids.device, dtype=torch.float32)
        row.index_add_(0, r_idx, lp)
        if colid is None:
            return row, sel.sum(1)
        per = torch.zeros(ids.shape[0] * n_cols, device=ids.device, dtype=torch.float32)
        per.index_add_(0, r_idx * n_cols + colid[sel], lp)
        return row, sel.sum(1), per.view(-1, n_cols)


def assemble(tok, tgt, seglen, labels, vocab, gen, with_col=False, disc=False, fixed=False):
    """GPU 위에서 행마다 열 순서를 섞어 [BOS, 라벨, 열 칸들...]을 왼쪽으로 붙인다. (ids, attn, tgt[, 열 번호]).
    disc면 라벨 자리에 BOS를 두고 마지막 값 토큰 바로 뒤에 CLS를 붙인다 ([BOS, BOS, 열 칸들..., CLS]) → (ids, attn, None).
    fixed면 섞지 않고 train.csv 열 순서 그대로 둔다(난수를 쓰지 않는다)."""
    B, C, W = tok.shape
    dev = tok.device
    if fixed:
        perm = torch.arange(C, device=dev).expand(B, C)
    else:
        perm = torch.argsort(torch.rand(B, C, device=dev, generator=gen), dim=1)
    idx3 = perm[:, :, None].expand(-1, -1, W)
    tok_p = torch.gather(tok, 1, idx3).reshape(B, C * W)
    tgt_p = torch.gather(tgt, 1, idx3).reshape(B, C * W)
    len_p = torch.gather(seglen, 1, perm)
    valid = (torch.arange(W, device=dev)[None, None, :] < len_p[:, :, None]).reshape(B, C * W)
    order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
    # 길이를 8의 배수로 올려 텐서 모양 종류를 줄인다(+2 머리 포함). 모양이 배치마다 다르면 캐시 할당기가 조각나
    # 몇 천 step 뒤 cuBLAS 내부 할당이 실패했다(2026-11-22, distilgpt2 replica 10 epoch에서 CUDA error: out of memory)
    L = min(C * W, -(-(int(valid.sum(1).max()) + 2) // 8) * 8 - 2)
    order = order[:, :L]
    v = torch.gather(valid, 1, order)
    ids = torch.where(v, torch.gather(tok_p, 1, order), torch.full_like(order, vocab.bos))
    tg = torch.where(v, torch.gather(tgt_p, 1, order).to(torch.int64), torch.full_like(order, -1))
    if disc:
        nv = v.sum(1)  # 행의 값·열 토큰 수 (모두 왼쪽에 붙어 있다)
        pad = torch.full((B, 8), vocab.bos, device=dev, dtype=ids.dtype)  # CLS가 들어갈 자리(길이는 8의 배수로 유지)
        ids = torch.cat([torch.full((B, 2), vocab.bos, device=dev, dtype=ids.dtype), ids, pad], 1)
        attn = torch.cat([torch.ones((B, 2), device=dev, dtype=ids.dtype), v.to(ids.dtype), torch.zeros_like(pad)], 1)
        at = (2 + nv)[:, None]
        ids.scatter_(1, at, torch.full_like(at, vocab.cls_id))
        attn.scatter_(1, at, torch.ones_like(at))
        return ids, attn, None
    lab = torch.as_tensor(vocab.label_id, device=dev)[labels.long()]
    pre = torch.stack([torch.full_like(lab, vocab.bos), lab], 1)
    ids = torch.cat([pre, ids], 1)
    tg = torch.cat([torch.full_like(pre, -1), tg], 1)
    attn = torch.cat([torch.ones_like(pre), v.to(pre.dtype)], 1)
    if not with_col:
        return ids, attn, tg
    col_p = perm[:, :, None].expand(-1, -1, W).reshape(B, C * W)  # 칸마다 원래 열 번호
    col = torch.where(v, torch.gather(col_p, 1, order), torch.zeros_like(order))
    return ids, attn, tg, torch.cat([torch.zeros_like(pre), col], 1)


class Data:
    """encode() 결과를 GPU에 올려 둔다 (int32·int16 → 필요할 때 int64)."""

    def __init__(self, tok, tgt, seglen, dev):
        self.tok = torch.as_tensor(tok, device=dev)
        self.tgt = torch.as_tensor(tgt, device=dev)
        self.seglen = torch.as_tensor(seglen.astype(np.int64), device=dev)

    def batch(self, rows):
        r = torch.as_tensor(rows, device=self.tok.device)
        return self.tok[r].long(), self.tgt[r], self.seglen[r]


# ---------------------------------------------------------------- 학습·점수


def train_stage(model, data, rows, labels, epochs, p, gen, log, tag, on_epoch=None, resume=None, extra=None):
    """rows(Data 안의 행 번호)·labels로 epochs만큼 학습한다. 학습률은 warmup 후 선형 감쇠.

    resume(경로)를 주면 ckpt_every step마다 모델·옵티마이저·스케줄러·난수 상태와 extra(dict, 곡선 기록 등)를 저장하고,
    그 파일이 있으면 그 지점부터 이어 간다. epoch 순서는 epoch 시작 때의 난수 상태로 다시 만들어 같은 batch부터 잇는다.
    CUDA 할당 오류로 두 번 멈춘 뒤(2026-11-22, 넓은 풀 probe와 RAM이 겹친 때) 넣었다. 끝나면 파일을 지운다.
    """
    dev = data.tok.device
    disc = p.get("mode", "gen") == "disc"
    fixed = p.get("col_order", "random") == "fixed"
    bs = p["batch_size"]
    steps_per_epoch = math.ceil(len(rows) / bs)
    total = max(1, int(round(epochs * steps_per_epoch)))
    warm = max(1, int(p.get("warmup", 0.02) * total))
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p.get("weight_decay", 0.0),
                            betas=(0.9, 0.999), fused=dev.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    # fp16(T4)에서만 켠다. 꺼져 있으면 scale·unscale_·step이 그대로 통과한다(bf16은 loss scaling이 필요 없다)
    scaler = torch.amp.GradScaler(dev.type, enabled=_AMP["scale"])
    lab_all = torch.as_tensor(np.asarray(labels, np.int64), device=dev)
    rows_t = torch.as_tensor(np.asarray(rows, np.int64), device=dev)
    rng = np.random.default_rng(p["seed"])
    step, t0 = 0, time.time()
    hist = []
    n_epochs = math.ceil(epochs)
    ep0, b0, tot_loss, tot_tok = 0, 0, 0.0, 0
    every = int(p.get("ckpt_every", 3000))
    if resume is not None and Path(resume).exists():
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng_epoch"]
        gen.set_state(ck["gen"].cpu())
        ep0, b0, step, hist, (tot_loss, tot_tok) = ck["ep"], ck["b"], ck["step"], ck["hist"], ck["tot"]
        if extra is not None:
            extra.update(ck["extra"])
        # 불러온 모델 사본(distilgpt2 0.3 GB)이 학습 내내 GPU에 남지 않게 한다. 스택의 XGBoost 메타와 GPU를 나눠 쓸 때
        # epoch 끝 기록 단계의 여유가 수백 MB였다(2026-11-28)
        del ck
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"[{tag}] 이어 감: epoch {ep0 + 1}, batch {b0}, step {step}/{total}")
    model.train()
    # step 안에서는 CPU ↔ GPU 복사·동기화를 하지 않는다: epoch 순서를 한 번만 올리고, 손실 합도 GPU에 둔다.
    # 매 step의 작은 복사가 RAM이 바닥난 순간 CUDA 할당 오류(cudaErrorMemoryAllocation)로 세 번 멈췄다(2026-11-22)
    loss_acc = torch.zeros((), device=dev, dtype=torch.float64)
    tok_acc = torch.zeros((), device=dev, dtype=torch.int64)
    for ep in range(ep0, n_epochs):
        rng_epoch = rng.bit_generator.state
        order = torch.as_tensor(rng.permutation(len(rows)), device=dev)
        n_steps = min(steps_per_epoch, total - (step - b0 if ep == ep0 else step))
        if ep != ep0:
            tot_loss, tot_tok = 0.0, 0
        loss_acc.fill_(tot_loss)
        tok_acc.fill_(tot_tok)
        for b in range(b0 if ep == ep0 else 0, n_steps):
            sel = order[b * bs:(b + 1) * bs]
            r = rows_t[sel]
            tok, tgt, seglen = data.tok[r].long(), data.tgt[r], data.seglen[r]
            ids, attn, tg = assemble(tok, tgt, seglen, lab_all[sel], data_vocab(), gen, disc=disc, fixed=fixed)
            with _autocast(dev):
                if disc:  # 행마다 교차 엔트로피 하나
                    ll = model.forward_disc(ids, attn).gather(1, lab_all[sel][:, None])[:, 0]
                    nt = torch.ones_like(ll, dtype=torch.int64)
                else:
                    ll, nt = model(ids, attn, tg)
            loss = -ll.sum() / nt.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)  # 자르기 전에 원래 크기로 되돌린다
            torch.nn.utils.clip_grad_norm_(model.parameters(), p.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            loss_acc -= ll.detach().sum().double()
            tok_acc += nt.sum()
            step += 1
            if step % 2000 == 0:
                el = time.time() - t0
                log(f"[{tag}] step {step}/{total} loss/token {float(loss_acc) / max(1, int(tok_acc)):.4f} "
                    f"{el / 60:.1f}분, 남은 {el / max(1, step) * (total - step) / 60:.1f}분")
            if resume is not None and step % every == 0 and step < total:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "scaler": scaler.state_dict(),
                            "rng_epoch": rng_epoch, "gen": gen.get_state(), "ep": ep, "b": b + 1, "step": step,
                            "hist": hist, "tot": (float(loss_acc), int(tok_acc)), "extra": dict(extra or {})},
                           str(resume) + ".tmp")
                Path(str(resume) + ".tmp").replace(resume)
        tot_loss, tot_tok = float(loss_acc), int(tok_acc)
        hist.append(tot_loss / max(1, tot_tok))
        log(f"[{tag}] epoch {ep + 1}/{n_epochs} loss/token {hist[-1]:.4f} ({(time.time() - t0) / 60:.1f}분)")
        if on_epoch is not None:
            on_epoch(ep + 1, hist[-1])
            model.train()
        if resume is not None and step < total:  # epoch 경계: 다음 epoch 처음부터 잇는다
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(),
                        "rng_epoch": rng.bit_generator.state, "gen": gen.get_state(), "ep": ep + 1, "b": 0,
                        "step": step, "hist": hist, "tot": (0.0, 0), "extra": dict(extra or {})}, str(resume) + ".tmp")
            Path(str(resume) + ".tmp").replace(resume)
        if step >= total:
            break
    if resume is not None and Path(resume).exists():
        Path(resume).unlink()
    return hist


_VOCAB = {}


def data_vocab():
    return _VOCAB["v"]


@torch.no_grad()
def score(model, data, rows, K, p, seed, per_col=False, partial=None):
    """행마다 열 순서 K개 × 라벨 2개의 로그 가능도 [len(rows), K, 2] (float32).
    per_col이면 열별 로그 가능도 [len(rows), K, 2, 열]도 함께 돌려준다 (행 합 = 열별 합).
    partial(경로)를 주면 약 score_ckpt_rows 행마다 그때까지의 결과와 난수 상태를 저장하고, 그 파일이 있으면 이어서 매긴다
    (점수 단계에서 CUDA 오류로 멈추면 처음부터 다시 매기지 않게. 끝나면 지운다)."""
    model.eval()
    dev = data.tok.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    disc = p.get("mode", "gen") == "disc"
    fixed = p.get("col_order", "random") == "fixed"
    # 한 번의 forward에 넣는 문장(행 × 순서)은 두 방식 모두 score_batch / 2개다(생성형은 라벨마다 따로 forward한다).
    # 판별형을 score_batch개로 넣었더니 학습 상태가 GPU에 남은 epoch 끝 기록 단계에서 OOM이 났다(2026-11-28, 406, 8 GB)
    R = max(1, p.get("score_batch", 1024) // (2 * K))
    C = data.tok.shape[1]
    # 결과는 GPU에 모았다가 끝에 한 번 옮긴다(배치마다 CPU로 복사하지 않는다 — train_stage 주석)
    out = torch.zeros((len(rows), K, 2), device=dev, dtype=torch.float32)
    cols_out = torch.zeros((len(rows), K, 2, C), device=dev, dtype=torch.float32) if per_col else None
    rows_t = torch.as_tensor(np.asarray(rows, np.int64), device=dev)
    vocab = data_vocab()
    s0 = 0
    if partial is not None and Path(partial).exists():
        ck = torch.load(partial, map_location="cpu", weights_only=False)
        s0 = ck["s"]
        out[:s0] = ck["out"].to(dev)
        if per_col:
            cols_out[:s0] = ck["cols"].to(dev)
        gen.set_state(ck["gen"])
        print(f"점수 이어 매김: {s0}/{len(rows)}행", flush=True)
    every = max(R, int(p.get("score_ckpt_rows", 40000)) // R * R)
    for s in range(s0, len(rows), R):
        if partial is not None and s > s0 and s % every == 0:
            torch.save({"s": s, "out": out[:s].cpu(), "cols": cols_out[:s].cpu() if per_col else None,
                        "gen": gen.get_state()}, str(partial) + ".tmp")
            Path(str(partial) + ".tmp").replace(partial)
        sel = rows_t[s:s + R]
        tok, tgt, seglen = data.tok[sel].long(), data.tgt[sel], data.seglen[sel]
        n = len(sel)
        # 같은 순서를 두 라벨이 공유하도록 순서 K개를 만든 뒤 라벨만 바꿔 두 번 쌓는다
        tokK = tok.repeat_interleave(K, 0)
        tgtK = tgt.repeat_interleave(K, 0)
        segK = seglen.repeat_interleave(K, 0)
        if disc:  # 한 번 읽어 두 라벨의 log p를 같이 낸다
            ids, attn, _ = assemble(tokK, tgtK, segK, None, vocab, gen, disc=True, fixed=fixed)
            with _autocast(dev):
                out[s:s + n] = model.forward_disc(ids, attn).view(n, K, 2)
            continue
        g_state = gen.get_state()
        res, resc = [], []
        for lab in (0, 1):
            gen.set_state(g_state)
            labs = torch.full((n * K,), lab, device=dev)
            if per_col:
                ids, attn, tg, col = assemble(tokK, tgtK, segK, labs, vocab, gen, with_col=True, fixed=fixed)
                with _autocast(dev):
                    ll, _, per = model(ids, attn, tg, col, C)
                resc.append(per.view(n, K, C))
            else:
                ids, attn, tg = assemble(tokK, tgtK, segK, labs, vocab, gen, fixed=fixed)
                with _autocast(dev):
                    ll, _ = model(ids, attn, tg)
            res.append(ll.view(n, K))
        out[s:s + n] = torch.stack(res, -1)
        if per_col:
            cols_out[s:s + n] = torch.stack(resc, 2)
    out = out.cpu().numpy()
    if partial is not None and Path(partial).exists():
        Path(partial).unlink()
    return (out, cols_out.cpu().numpy()) if per_col else out


def logodds(lp, prior):
    """[n, K, 2] → log-odds. logsumexp_순서(True) − logsumexp_순서(False) + 사전 log-odds."""
    lse = np.logaddexp.reduce(lp.astype(np.float64), axis=1)
    return lse[:, 1] - lse[:, 0] + prior


def _logloss(y, z):
    pr = np.clip(1 / (1 + np.exp(-z)), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr)))


# ---------------------------------------------------------------- 실행


def main(config_path, bench=False):
    from transformers import AutoTokenizer

    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    exp_dir = config_path.parent
    (exp_dir / "ckpt").mkdir(exist_ok=True)
    p = dict(cfg["model"]["params"])
    p["seed"] = cfg.get("seeds", [42])[0]
    log_f = open(exp_dir / "train.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    torch.manual_seed(p["seed"])
    dev = _dev()
    if dev.type == "cuda":  # 캐시 할당기가 VRAM을 다 잡지 않게 해 드라이버·cuBLAS 내부 할당 몫을 남긴다
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("LM_VRAM_FRACTION", p.get("vram_fraction", 0.85))))
    amp = _set_amp(dev, p.get("amp", "auto"))
    log(f"장치 {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'} · autocast {amp}"
        f"{' + loss scaling' if _AMP['scale'] else ''}")
    base_dir = PRETRAINED / p["base"]
    tk = AutoTokenizer.from_pretrained(base_dir)
    disc = p.get("mode", "gen") == "disc"
    from transformers import AutoConfig

    if not disc and AutoConfig.from_pretrained(base_dir).model_type != "gpt2":
        raise SystemExit(f"생성형(mode: gen)은 왼쪽→오른쪽 GPT-2 계열만 쓸 수 있다: {p['base']}")
    if p.get("col_order", "random") == "fixed" and max(p["orders_valid"], p["orders_test"]) > 1:
        raise SystemExit("col_order: fixed면 순서가 모두 같으므로 orders_valid·orders_test는 1이다")
    cols, tr, y, fold, te, og, y_og = load_frames()
    vocab = Vocab(tk, cols, [tr, te, og], p.get("value_tokens", "bpe"))
    _VOCAB["v"] = vocab
    log(f"어휘: 값 토큰 {len(vocab.out_ids) - 1}개 + END, 값 최대 {vocab.max_len}토큰, 열 {len(cols)}개")
    enc = [vocab.encode(d) for d in (tr, te, og)]
    n_tr, n_te = len(tr), len(te)
    del tr, te, og
    tok = np.concatenate([e[0] for e in enc])
    tgt = np.concatenate([e[1] for e in enc])
    seglen = np.concatenate([e[2] for e in enc])
    del enc
    data = Data(tok, tgt, seglen, dev)
    del tok, tgt
    avg_len = 2 + seglen[:n_tr].sum(1).mean()
    log(f"행 길이 평균 {avg_len:.1f}토큰 (최대 {2 + seglen.sum(1).max()})")
    rows_tr = np.arange(n_tr)
    rows_te = np.arange(n_tr, n_tr + n_te)
    rows_og = np.arange(n_tr + n_te, n_tr + n_te + len(y_og))
    K = int(fold.max()) + 1
    gen = torch.Generator(device=dev).manual_seed(p["seed"])

    if bench:
        model = TargetFirstLM(base_dir, vocab).to(dev)
        bp = dict(p, lr=1e-5)
        t0 = time.time()
        steps, n_sc = int(p.get("bench_steps", 300)), int(p.get("bench_rows", 4000))
        train_stage(model, data, rows_tr[:steps * p["batch_size"]], y[:steps * p["batch_size"]], 1, bp, gen, log, "bench")
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_train = (time.time() - t0) / (steps * p["batch_size"])
        t0 = time.time()
        z = logodds(score(model, data, rows_tr[:n_sc], p["orders_valid"], p, 0), 0.0)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_score = (time.time() - t0) / (n_sc * p["orders_valid"])
        log(f"bench: 점수 {len(z)}행, 유한한 값 {int(np.isfinite(z).sum())}개, 범위 [{z.min():.3f}, {z.max():.3f}]")
        n_fit = int(n_tr * (K - 1) / K)
        est = (len(y_og) * p["replica_epochs"] * t_train
               + K * (n_fit * p["epochs"] * t_train + (n_tr / K * p["orders_valid"] + n_te * p["orders_test"]) * t_score))
        log(f"bench: 학습 {1e3 * t_train:.3f} ms/행, 점수 {1e3 * t_score:.3f} ms/(행·순서), "
            f"GPU 메모리 최대 {(torch.cuda.max_memory_allocated() if dev.type == 'cuda' else 0) / 2**30:.2f} GB, 전체 예상 {est / 3600:.1f}시간")
        return

    # (1) replica: 원본 데이터로 생성기 흉내. fold와 무관하므로 한 번만
    rep_path = exp_dir / "ckpt" / "replica.pt"
    model = TargetFirstLM(base_dir, vocab).to(dev)
    if p.get("replica_epochs", 0) > 0:
        if rep_path.exists():
            model.load_state_dict(torch.load(rep_path, map_location=dev))
            log("replica: 저장된 가중치를 읽음")
        else:
            t0 = time.time()
            train_stage(model, data, rows_og, y_og, p["replica_epochs"], p, gen, log, "replica",
                        resume=exp_dir / "ckpt" / "resume_replica.pt")
            torch.save(model.state_dict(), rep_path)
            log(f"replica: {(time.time() - t0) / 60:.1f}분")
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    fold_curves = [None] * K
    curves_path = exp_dir / "curves_partial.json"
    saved_curves = json.loads(curves_path.read_text(encoding="utf-8")) if curves_path.exists() else {}
    fold_minutes = dict(saved_curves.get("minutes", {}))
    # 환경 변수 LM_FOLDS("1,3" 등)를 주면 그 fold만 돈다 — 한 GPU에 같은 실험의 fold를 여러 프로세스로 나눠 돌릴 때(Colab A100, 2026-11-29).
    # 결과는 fold마다 파일이라 겹치지 않고, 모든 fold의 점수 파일이 생긴 뒤 마지막에 끝난 프로세스가 OOF·test를 모은다
    only = {int(x) for x in os.environ["LM_FOLDS"].split(",")} if os.environ.get("LM_FOLDS") else None
    for k in range(K):
        fv, ft = exp_dir / f"lp_valid_f{k}.npy", exp_dir / f"lp_test_f{k}.npy"
        if fv.exists() and ft.exists():
            log(f"fold {k}: 결과가 있어 건너뜀")
            continue
        if only is not None and k not in only:
            continue
        t0 = time.time()
        model.load_state_dict({k_: v.to(dev) for k_, v in init_state.items()})
        fit = rows_tr[fold != k]
        val = rows_tr[fold == k]
        prior = 0.0 if disc else math.log(y[fit].mean() / (1 - y[fit].mean()))
        rs = np.random.default_rng(1000 + k)
        cv = np.sort(rs.choice(val, min(20000, len(val)), replace=False))
        cf = np.sort(rs.choice(fit, min(20000, len(fit)), replace=False))
        hist = {"valid_auc": [], "valid_logloss": [], "train_auc": [], "train_logloss": []}

        # 기록용 점수는 학습 상태(옵티마이저·기울기)가 GPU에 남은 채로 매기므로 batch를 4분의 1로 줄인다. 스택의 XGBoost 메타와 GPU를
        # 나눠 쓸 때 406이 이 단계에서 두 번 더 OOM으로 멈췄다(2026-11-29 04:17·06:05). 곡선에만 쓰는 값이라 결과에는 영향이 없다
        p_rec = dict(p, score_batch=max(2, p.get("score_batch", 1024) // 4))

        def on_epoch(ep, _loss):
            for name, rr in (("valid", cv), ("train", cf)):
                z = logodds(score(model, data, rr, 1, p_rec, 7), prior)
                hist[f"{name}_auc"].append(competition_metric(y[rr], z))
                hist[f"{name}_logloss"].append(_logloss(y[rr], z))
            log(f"[fold {k}] epoch {ep} 기록용 표본 AUC 검증 {hist['valid_auc'][-1]:.5f} · 학습 {hist['train_auc'][-1]:.5f}")

        pk = dict(p, seed=p["seed"] + k)
        fold_ck, hist_path = exp_dir / "ckpt" / f"fold{k}.pt", exp_dir / f"hist_f{k}.json"
        if fold_ck.exists() and hist_path.exists():  # 학습은 끝났고 점수 단계에서 멈춘 경우
            model.load_state_dict(torch.load(fold_ck, map_location=dev))
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            log(f"fold {k}: 학습된 가중치를 읽어 점수만 매김")
        else:
            train_stage(model, data, fit, y[fit], p["epochs"], pk, gen, log, f"fold {k}", on_epoch,
                        resume=exp_dir / "ckpt" / f"resume_f{k}.pt", extra=hist)
            torch.save(model.state_dict(), fold_ck)  # 다시 학습하지 않고 점수를 다시 매길 수 있게
            hist_path.write_text(json.dumps(hist), encoding="utf-8")
        if disc:  # 판별형에는 열별 로그 가능도가 없다
            lp_v = score(model, data, val, p["orders_valid"], p, 100 + k, partial=exp_dir / "ckpt" / f"score_valid_f{k}.pt")
            lp_t = score(model, data, rows_te, p["orders_test"], p, 200 + k, partial=exp_dir / "ckpt" / f"score_test_f{k}.pt")
        else:
            lp_v, lc_v = score(model, data, val, p["orders_valid"], p, 100 + k, per_col=True,
                               partial=exp_dir / "ckpt" / f"score_valid_f{k}.pt")
            lp_t, lc_t = score(model, data, rows_te, p["orders_test"], p, 200 + k, per_col=True,
                               partial=exp_dir / "ckpt" / f"score_test_f{k}.pt")
            np.save(exp_dir / f"lpcol_valid_f{k}.npy", lc_v)  # [행, 순서, 라벨, 열] 열별 로그 가능도 (열 순서는 config 아닌 train.csv 열 순서)
            np.save(exp_dir / f"lpcol_test_f{k}.npy", lc_t)
        np.save(fv, lp_v)
        np.save(ft, lp_t)
        if not p.get("keep_ckpt", True):  # 점수가 저장됐으니 이 fold는 다시 돌지 않는다
            fold_ck.unlink(missing_ok=True)
        z = logodds(lp_v, prior)
        fold_minutes[str(k)] = (time.time() - t0) / 60
        # 다른 프로세스가 그사이 쓴 fold를 지우지 않게 파일을 다시 읽어 합친다(LM_FOLDS로 나눠 돌 때)
        saved_curves = json.loads(curves_path.read_text(encoding="utf-8")) if curves_path.exists() else {}
        saved_curves[str(k)] = hist
        saved_curves["minutes"] = {**saved_curves.get("minutes", {}), str(k): fold_minutes[str(k)]}
        fold_minutes = dict(saved_curves["minutes"])
        curves_path.write_text(json.dumps(saved_curves), encoding="utf-8")
        log(f"fold {k}: AUC {competition_metric(y[val], z):.5f} ({fold_minutes[str(k)]:.1f}분)")

    if not all((exp_dir / f"lp_valid_f{k}.npy").exists() for k in range(K)):
        return
    if not p.get("keep_ckpt", True):
        rep_path.unlink(missing_ok=True)
    # 모든 fold가 끝나면 OOF·test를 모은다
    oof = np.zeros(n_tr)
    test = np.zeros(n_te)
    fold_auc = []
    for k in range(K):
        fit = fold != k
        prior = 0.0 if disc else math.log(y[fit].mean() / (1 - y[fit].mean()))
        z = logodds(np.load(exp_dir / f"lp_valid_f{k}.npy"), prior)
        oof[fold == k] = z
        fold_auc.append(competition_metric(y[fold == k], z))
        test += logodds(np.load(exp_dir / f"lp_test_f{k}.npy"), prior) / K
    sig = lambda a: (1 / (1 + np.exp(-a))).astype(np.float32)  # noqa: E731
    np.save(exp_dir / "oof.npy", sig(oof))
    np.save(exp_dir / "pred.npy", sig(test))
    oof_auc = competition_metric(y, oof)
    clipped = np.clip(1 / (1 + np.exp(-oof)), 1e-6, 1 - 1e-6)
    saved_curves = json.loads(curves_path.read_text(encoding="utf-8")) if curves_path.exists() else {}
    fold_minutes = dict(saved_curves.get("minutes", {}))
    for k in range(K):  # 곡선은 curves_partial.json에서, 없으면 fold마다 남긴 hist_f{k}.json에서
        h = saved_curves.get(str(k)) or json.loads((exp_dir / f"hist_f{k}.json").read_text(encoding="utf-8"))
        fold_curves[k] = {n: (np.arange(1, len(v) + 1), np.asarray(v)) for n, v in h.items()}
    curves_mod.save(fold_curves, exp_dir / "curves.npz")
    iters = [len(fold_curves[k]["valid_auc"][0]) for k in range(K)]
    curves_mod.plot(fold_curves, iters, f"{cfg['exp_id']} · fixed {p['epochs']} epochs · sampled 20k rows, 1 order · "
                    f"OOF AUC {oof_auc:.5f}", exp_dir / "curves.png", start_frac=0.0)
    metrics = {
        "exp_id": cfg["exp_id"], "oof_auc": round(oof_auc, 5), "fold_auc": [round(a, 5) for a in fold_auc],
        "fold_std": round(float(np.std(fold_auc, ddof=1)), 5),
        "oof_auc_clip1e-6": round(competition_metric(y, clipped), 5),
        "oof_logloss": round(_logloss(y, oof), 6),
        "minutes": round(sum(fold_minutes.values()), 1), "fold_minutes": {k_: round(v, 1) for k_, v in fold_minutes.items()},
        "iters": iters, "seeds": [{"seed": p["seed"], "oof_auc": round(oof_auc, 5)}],
        "vocab": {"value_tokens": int(len(vocab.out_ids) - 1), "max_value_tokens": int(vocab.max_len),
                  "row_tokens_mean": round(float(avg_len), 1)},
        "orders": {"valid": p["orders_valid"], "test": p["orders_test"]},
    }
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"OOF AUC {oof_auc:.5f} · fold {metrics['fold_auc']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    main(a.config, a.bench)
