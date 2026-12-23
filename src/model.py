"""Evac-SLM causal Transformer architecture and incremental KV-cache policy."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from .paths import PRIMARY_CHECKPOINT

VOCAB = (7, 5, 7, 4, 3, 3, 6, 4, 5)
NUM_FEATURES = 83
BLOCK_LEN = 8
HIDDEN_DIM = 384
NUM_HEADS = 6
NUM_LAYERS = 6


class CausalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(HIDDEN_DIM)
        self.norm2 = nn.LayerNorm(HIDDEN_DIM)
        self.qkv = nn.Linear(HIDDEN_DIM, 3 * HIDDEN_DIM)
        self.proj = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.ffn = nn.Sequential(
            nn.Linear(HIDDEN_DIM, 4 * HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(4 * HIDDEN_DIM, HIDDEN_DIM),
        )

    def forward(self, x):
        n, t, _ = x.shape
        head_dim = HIDDEN_DIM // NUM_HEADS
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(n, t, 3, NUM_HEADS, head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).reshape(n, t, HIDDEN_DIM))
        return x + self.ffn(self.norm2(x))


class EvacSLM(nn.Module):
    """Compact causal Transformer predicting departure and messaging distributions."""

    def __init__(self, num_features=NUM_FEATURES):
        super().__init__()
        self.emb = nn.Embedding(sum(VOCAB), 8)
        self.register_buffer("bases", torch.tensor([sum(VOCAB[:k]) for k in range(len(VOCAB))]))
        self.proj = nn.Linear(8 * len(VOCAB) + num_features, HIDDEN_DIM)
        self.core = nn.Sequential(*[CausalBlock() for _ in range(NUM_LAYERS)], nn.LayerNorm(HIDDEN_DIM))

        freq = torch.exp(-math.log(10000.0) * torch.arange(0, HIDDEN_DIM, 2) / HIDDEN_DIM)
        angles = torch.arange(32)[:, None] * freq
        self.register_buffer("pos", torch.stack([angles.sin(), angles.cos()], -1).flatten(1))

        self.act = nn.Linear(HIDDEN_DIM, 2)
        self.msg = nn.Linear(HIDDEN_DIM, 3)

    def forward(self, c, z):
        emb = self.emb(c + self.bases).flatten(-2)
        h = self.proj(torch.cat([emb, z], dim=-1))
        h = self.core(h + self.pos[: h.shape[1]].to(h.dtype))
        return self.act(h).float(), self.msg(h).float()


def resolve_device(device=None):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path: Path = PRIMARY_CHECKPOINT, device=None):
    dev = resolve_device(device)
    net = EvacSLM()
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    return net.to(dev).eval()


def distillation_loss(pred, targets, hard_weight=0.05):
    """Weighted sum of KL divergence to soft targets and cross-entropy on sampled choices."""
    p, y, valid, _, _, _, msg, online = targets.unbind(-1)

    def head_loss(logits, probs, labels, mask):
        log_q = torch.log_softmax(logits, dim=-1)
        kl = F.kl_div(log_q, probs, reduction="none").sum(-1)
        ce = -log_q.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
        combined = (1.0 - hard_weight) * kl + hard_weight * ce
        return (combined * mask).sum() / mask.sum().clamp(min=1.0)

    act_targets = torch.stack((1.0 - p, p), dim=-1)
    msg_targets = targets[:, :, 3:6]
    return head_loss(pred[0], act_targets, y, valid) + head_loss(pred[1], msg_targets, msg, online)


class Policy:
    """Stepwise inference wrapper caching key/value tensors within each 8-step block."""

    def __init__(self, net: EvacSLM, encode_table_fn=None):
        self.net = net
        self.device = next(net.parameters()).device
        self.use_bf16 = self.device.type == "cuda"
        self.encode_table_fn = encode_table_fn
        self.cache = []
        self.prev = None

    @torch.inference_mode()
    def __call__(self, ids, t, c, z):
        net = self.net
        k = t % BLOCK_LEN
        if k == 0:
            self.cache = []
            self.prev = np.array(ids)
        n = len(ids)
        if k > 0:
            pos = np.searchsorted(self.prev, ids)
            assert np.array_equal(self.prev[pos], ids)
            pos = torch.from_numpy(pos).to(self.device)
        self.prev = np.array(ids)

        cat = torch.as_tensor(c, dtype=torch.long, device=self.device)
        num = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        stack = []
        head_dim = HIDDEN_DIM // NUM_HEADS

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            h = net.proj(torch.cat((net.emb(cat + net.bases).flatten(-2), num), dim=-1))
            h = h + net.pos[k].to(h.dtype)
            for j, block in enumerate(net.core[:-1]):
                qkv = block.qkv(block.norm1(h)).view(n, 3, NUM_HEADS, 1, head_dim)
                q = qkv[:, 0]
                kv = qkv[:, 1:].contiguous()
                if k > 0:
                    kv = torch.cat((self.cache[j].index_select(0, pos), kv), dim=3)
                stack.append(kv)
                attn = F.scaled_dot_product_attention(q, kv[:, 0], kv[:, 1])
                h = h + block.proj(attn.reshape(n, HIDDEN_DIM))
                h = h + block.ffn(block.norm2(h))
            h = net.core[-1](h)
            p = net.act(h).float().softmax(-1)
            m = net.msg(h).float().softmax(-1)

        self.cache = stack
        out = torch.cat((p, m), dim=-1).cpu().numpy().astype(float)
        return out[:, 1], out[:, 2:] / out[:, 2:].sum(1, keepdims=True)

    def game(self, **kw):
        frame = pd.DataFrame(kw)
        c, z = self.encode_table_fn(frame, "game")
        return self(frame.pid.to_numpy(), int(frame.t.iloc[0]), c, z)
