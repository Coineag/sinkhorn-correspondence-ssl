# Block 4: self-supervised training with the correspondence loss + evaluation
# Run in the same Kaggle notebook as Blocks 1-3. Required from earlier cells:
#   Block 1: ViT, device, root, test_tf, test_loader, train_loader
#   Block 2: log_sinkhorn
#   Block 3: make_views, photometric, encode_any, correspondence_loss, info_nce_loss, PATCH, CROP
# Copy each "# %%" section into its own cell.

# %% Cell 1: config, evaluation helpers
import json
import math
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader

EPOCHS = 10       # kNN accuracy is recorded after every epoch to get a curve
LR = 5e-4
WD = 0.05
WARMUP = 2        # epochs
EPS = 0.1         # Sinkhorn regularization
TAU = 0.1         # InfoNCE temperature
N_ITERS = 30      # Sinkhorn iterations
SEED = 0
use_amp = (device == "cuda")

# Training images without augmentation, used as the kNN reference set
train_eval_set = torchvision.datasets.CIFAR10(root, train=True, download=False, transform=test_tf)
train_eval_loader = DataLoader(train_eval_set, batch_size=512, shuffle=False, num_workers=2)


def center_crop(x):
    """Central 24x24 crop (6x6 patches), the same input format the model sees during SSL training."""
    return x[:, :, PATCH:PATCH + CROP * PATCH, PATCH:PATCH + CROP * PATCH]


@torch.no_grad()
def extract_features(model, loader):
    """One L2-normalized feature vector per image: mean over the patch features."""
    model.eval()
    feats, labels = [], []
    for x, y in loader:
        x = center_crop(x.to(device))
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            z = encode_any(model, x).mean(dim=1)
        feats.append(F.normalize(z.float(), dim=-1))
        labels.append(y.to(device))
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def knn_accuracy(model, k=20, temp=0.07):
    """Weighted kNN classification on frozen features (no labels were used for training)."""
    f_train, y_train = extract_features(model, train_eval_loader)
    f_test, y_test = extract_features(model, test_loader)
    correct = 0
    for i in range(0, len(f_test), 1000):
        sim = f_test[i:i + 1000] @ f_train.T                  # (1000, 50000)
        s, idx = sim.topk(k, dim=1)
        votes = torch.zeros(s.shape[0], 10, device=device)
        votes.scatter_add_(1, y_train[idx], (s / temp).exp())
        correct += (votes.argmax(1) == y_test[i:i + 1000]).sum().item()
    return correct / len(f_test)


@torch.no_grad()
def patch_match_accuracy(model, n_batches=10):
    """
    How often is the most similar patch in view B the correct one (plain cosine similarity,
    no Sinkhorn)? Uses fixed random seeds, so numbers are comparable across runs and epochs.
    """
    model.eval()
    devs = [torch.cuda.current_device()] if device == "cuda" else []
    py_state = random.getstate()
    accs = []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(123)
        random.seed(123)
        for bi, (x, _) in enumerate(test_loader):
            if bi >= n_batches:
                break
            x = x.to(device)
            xa, xb, ia, ib = make_views(x)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                za = encode_any(model, photometric(xa))
                zb = encode_any(model, photometric(xb))
            a = F.normalize(za.float()[:, ia], dim=-1)
            b = F.normalize(zb.float()[:, ib], dim=-1)
            pred = (a @ b.transpose(1, 2)).argmax(-1)            # (B, n)
            accs.append((pred == torch.arange(pred.shape[1], device=device)).float().mean().item())
    random.setstate(py_state)
    return sum(accs) / len(accs)


# %% Cell 2: training function
def run_ssl(loss_name, epochs=EPOCHS, seed=SEED):
    """Trains a fresh ViT with the chosen loss ('sinkhorn' or 'infonce'). Returns model and results."""
    assert loss_name in ("sinkhorn", "infonce")
    torch.manual_seed(seed)
    random.seed(seed)
    m = ViT().to(device)

    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    steps_per_epoch = len(train_loader)
    total = epochs * steps_per_epoch
    warm = min(WARMUP * steps_per_epoch, total // 5)

    def lr_at(step):
        if step < warm:
            return LR * (step + 1) / warm
        return LR * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    base_knn, base_pm = knn_accuracy(m), patch_match_accuracy(m)
    print(f"[{loss_name}] before training | patch-match acc {base_pm:.3f} | kNN acc {base_knn:.3f}")

    history, step, t0 = [], 0, time.time()
    for ep in range(epochs):
        m.train()
        running = 0.0
        for x, _ in train_loader:                                # labels are not used
            x = x.to(device)
            xa, xb, ia, ib = make_views(x)
            xa, xb = photometric(xa), photometric(xb)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                za = encode_any(m, xa)
                zb = encode_any(m, xb)
            # loss outside autocast: Sinkhorn needs float32
            if loss_name == "sinkhorn":
                loss = correspondence_loss(za, zb, ia, ib, eps=EPS, n_iters=N_ITERS)
            else:
                loss = info_nce_loss(za, zb, ia, ib, tau=TAU)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            running += loss.item()
            step += 1
        pm = patch_match_accuracy(m)
        knn_ep = knn_accuracy(m)
        history.append({"epoch": ep + 1, "loss": running / steps_per_epoch,
                        "patch_match": pm, "knn": knn_ep})
        print(f"[{loss_name}] epoch {ep + 1:2d}/{epochs} | loss {running / steps_per_epoch:.3f} "
              f"| patch-match acc {pm:.3f} | kNN acc {knn_ep:.3f} | {time.time() - t0:.0f}s")

    knn = history[-1]["knn"]
    print(f"[{loss_name}] after training  | patch-match acc {history[-1]['patch_match']:.3f} | kNN acc {knn:.3f}")
    torch.save(m.state_dict(), f"/kaggle/working/vit_ssl_{loss_name}.pt")
    return m, {"knn_before": base_knn, "patch_match_before": base_pm,
               "knn_after": knn, "patch_match_after": history[-1]["patch_match"], "history": history}


# %% Cell 3: the two runs
results = {}
m_sinkhorn, results["sinkhorn"] = run_ssl("sinkhorn")
m_infonce, results["infonce"] = run_ssl("infonce")


# %% Cell 4: summary and curves
print(f"{'':10s} {'patch-match':>12s} {'kNN acc':>9s}")
print(f"{'untrained':10s} {results['sinkhorn']['patch_match_before']:12.3f} {results['sinkhorn']['knn_before']:9.3f}")
for name in ("infonce", "sinkhorn"):
    r = results[name]
    print(f"{name:10s} {r['patch_match_after']:12.3f} {r['knn_after']:9.3f}")
if "evaluate" in globals():
    print(f"\nReference: supervised ViT from Block 1 reached {evaluate():.3f} test accuracy "
          "(different protocol, uses labels).")
print("Note: test accuracy is only monitored per epoch; no checkpoint was selected with it.")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for name in ("sinkhorn", "infonce"):
    h = results[name]["history"]
    xs = [0] + [e["epoch"] for e in h]
    ax[0].plot(xs, [results[name]["patch_match_before"]] + [e["patch_match"] for e in h], marker="o", label=name)
    ax[1].plot(xs, [results[name]["knn_before"]] + [e["knn"] for e in h], marker="o", label=name)
ax[0].set_title("Patch-matching accuracy (test)")
ax[1].set_title("kNN accuracy (test)")
for a in ax:
    a.set_xlabel("epoch (0 = untrained)")
    a.grid(alpha=0.3)
    a.legend()
plt.tight_layout()
plt.savefig("/kaggle/working/ssl_curves.png", dpi=150)
plt.show()

with open("/kaggle/working/ssl_results.json", "w") as f:
    json.dump(results, f, indent=2)
