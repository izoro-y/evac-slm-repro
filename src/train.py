"""Train Evac-SLM on synthetic decision histories with soft and hard targets."""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from .model import BLOCK_LEN, NUM_FEATURES, VOCAB, EvacSLM, distillation_loss, load_checkpoint, resolve_device
from .paths import CHECKPOINT_DIR, PRIMARY_SEED, SYNTHETIC_DIR
from .synthetic_data import TASKS

BATCH_SIZE = 768
EPOCHS = 10


def load_split_tensors(split: str, device: torch.device):
    inputs = []
    for name in TASKS:
        with np.load(SYNTHETIC_DIR / f"{split}_{name}.npz") as d:
            c, z, r = d["c"], d["z"], d["r"]
        assert c.shape[1:] == (BLOCK_LEN, len(VOCAB)) and z.shape[2] == NUM_FEATURES
        assert (c >= 0).all() and (c < np.array(VOCAB)).all()
        assert np.allclose(r[:, :, 3:6].sum(-1)[r[:, :, 7] == 1], 1.0, atol=1e-5)
        inputs.append(
            [
                torch.as_tensor(c, dtype=torch.long, device=device),
                torch.as_tensor(z, dtype=torch.float32, device=device),
                torch.as_tensor(r, dtype=torch.float32, device=device),
            ]
        )
    if split == "train":
        return [torch.cat(x) for x in zip(*inputs)]
    return inputs


@torch.inference_mode()
def evaluate_validation_kl(net: EvacSLM, val_splits, device: torch.device):
    net.eval()
    use_bf16 = device.type == "cuda"
    scores = []
    for c, z, r in val_splits:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            preds = [net(c[i : i + BATCH_SIZE], z[i : i + BATCH_SIZE]) for i in range(0, len(c), BATCH_SIZE)]
        merged = [torch.cat(x) for x in zip(*preds)]
        scores.append(distillation_loss(merged, r, hard_weight=0.0))
    return torch.stack(scores).cpu().numpy()


def train_model(seed: int = PRIMARY_SEED, max_lr: float = 2e-4, hard_weight: float = 0.05, out_dir=CHECKPOINT_DIR):
    device = resolve_device()
    use_bf16 = device.type == "cuda"
    train_ds = load_split_tensors("train", device)
    val_ds = load_split_tensors("valid", device)

    torch.manual_seed(seed)
    net = EvacSLM().to(device)
    opt_kwargs = {"lr": max_lr, "weight_decay": 0.01}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(net.parameters(), **opt_kwargs)

    n = len(train_ds[0])
    batches = math.ceil(n / BATCH_SIZE)
    best_kl = math.inf
    chosen_epoch = 0
    history = []
    ckpt_path = out_dir / f"evac_slm_{seed}.pt"
    start = time.perf_counter()

    for epoch in range(EPOCHS):
        net.train()
        total_loss = torch.zeros((), device=device)
        for j, idx in enumerate(torch.randperm(n, device=device).split(BATCH_SIZE)):
            step = epoch * batches + j + 1
            warm = min(80, max(1, EPOCHS * batches // 2))
            cosine = 0.5 + 0.5 * math.cos(math.pi * max(0, step - warm) / max(1, EPOCHS * batches - warm))
            lr = max_lr * min(1.0, step / warm) * (0.05 + 0.95 * cosine)
            opt.param_groups[0]["lr"] = lr

            c, z, r = [x.index_select(0, idx) for x in train_ds]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = distillation_loss(net(c, z), r, hard_weight=hard_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total_loss += loss.detach()

        val_scores = evaluate_validation_kl(net, val_ds, device)
        mean_kl = float(val_scores.mean())
        assert np.isfinite(mean_kl)
        if mean_kl < best_kl:
            best_kl = mean_kl
            chosen_epoch = epoch + 1
            torch.save(net.state_dict(), ckpt_path)

        rec = dict(
            seed=seed,
            epoch=epoch + 1,
            loss=float(total_loss) / batches,
            valid_kl=mean_kl,
            **dict(zip(TASKS, map(float, val_scores))),
            elapsed_s=time.perf_counter() - start,
        )
        history.append(rec)
        print(f"seed={seed} epoch={epoch + 1} loss={rec['loss']:.6f} valid_kl={mean_kl:.6f} ({rec['elapsed_s']:.1f}s)", flush=True)
        pd.DataFrame(history).to_csv(out_dir / f"fit_{seed}.csv", index=False)

    # Verify strict causal masking on the saved checkpoint.
    with torch.inference_mode():
        best_net = load_checkpoint(ckpt_path, device=device)
        c_chk, z_chk = train_ds[0][:10].clone(), train_ds[1][:10].clone()
        before = best_net(c_chk, z_chk)
        c_chk[:, 4:] = 0
        z_chk[:, 4:] = 1.0
        after = best_net(c_chk, z_chk)
        for x, y in zip(before, after):
            torch.testing.assert_close(x[:, :4], y[:, :4])

    summary = dict(
        seed=seed,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        selected_epoch=chosen_epoch,
        best_valid_kl=best_kl,
        parameters=sum(p.numel() for p in net.parameters()),
        max_lr=max_lr,
        hard_weight=hard_weight,
        seconds=time.perf_counter() - start,
    )
    (out_dir / f"train_summary_{seed}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Evac-SLM on synthetic decision histories.")
    parser.add_argument("--seed", type=int, default=PRIMARY_SEED)
    parser.add_argument("--hard-weight", type=float, default=0.05)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train_model(seed=args.seed, hard_weight=args.hard_weight)
