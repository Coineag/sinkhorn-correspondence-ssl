# Block 3: two views with known patch correspondence + Sinkhorn correspondence loss
# Run in the same Kaggle notebook as Blocks 1 and 2. The cells of Block 1 (model, train_loader,
# device) and Block 2 (log_sinkhorn) must have been executed before.
# Copy each "# %%" section into its own cell.

# %% Cell 1: imports and constants
import math
import random
import torch
import torch.nn.functional as F

PATCH = 4    # patch size in pixels
GRID = 8     # 32 / 4 = 8 patches per side
CROP = 6     # each view covers 6x6 patches (= 24x24 pixels)


# %% Cell 2: create views
def make_views(x, p_flip=0.5, offsets=None, flip=None):
    """
    x: image batch (B, 3, 32, 32).
    Creates two crops (B, 3, 24, 24) aligned to the patch grid, plus the indices of the
    patches that appear in both crops.

    Returns: xa, xb, idx_a, idx_b.
    Patch idx_a[k] in view A shows the same image content as patch idx_b[k] in view B.
    Offsets and flipping are shared across the whole batch, so that the number of
    overlapping patches n is the same for every image.
    """
    if offsets is None:
        hi = GRID - CROP
        offsets = (random.randint(0, hi), random.randint(0, hi),
                   random.randint(0, hi), random.randint(0, hi))
    if flip is None:
        flip = random.random() < p_flip
    ay, ax, by, bx = offsets

    xa = x[:, :, ay * PATCH:(ay + CROP) * PATCH, ax * PATCH:(ax + CROP) * PATCH]
    xb = x[:, :, by * PATCH:(by + CROP) * PATCH, bx * PATCH:(bx + CROP) * PATCH]
    if flip:
        xb = xb.flip(3)                      # mirror view B horizontally

    # overlapping region in absolute patch coordinates
    rows = torch.arange(max(ay, by), min(ay, by) + CROP, device=x.device)
    cols = torch.arange(max(ax, bx), min(ax, bx) + CROP, device=x.device)

    # local coordinates inside each view
    la_r, la_c = rows - ay, cols - ax
    lb_r, lb_c = rows - by, cols - bx
    if flip:
        lb_c = CROP - 1 - lb_c               # after mirroring, the column order is reversed

    # patch index = row * CROP + column (this is the token order produced by PatchEmbed)
    idx_a = (la_r[:, None] * CROP + la_c[None, :]).reshape(-1)
    idx_b = (lb_r[:, None] * CROP + lb_c[None, :]).reshape(-1)
    return xa, xb, idx_a, idx_b


def photometric(x, strength=0.3):
    """Random brightness / color shift, independent per image and per view."""
    B = x.shape[0]
    gain = 1 + strength * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 2
    shift = strength * (torch.rand(B, 3, 1, 1, device=x.device) - 0.5) * 2
    return x * gain + shift


# %% Cell 3: encoder for crops and the two losses
def encode_any(model, x):
    """
    Like model.encode, but for images smaller than 32x32.
    Uses only the local part of the position embedding (top-left gh x gw patches).
    This way the position does not reveal where a patch was located in the original image,
    so the network has to match patches by content.
    """
    t = model.embed(x)                                   # (B, gh*gw, dim)
    p = model.embed.proj.kernel_size[0]
    gh, gw = x.shape[2] // p, x.shape[3] // p
    g = int(model.pos.shape[1] ** 0.5)                   # 8
    pos = model.pos.reshape(1, g, g, -1)[:, :gh, :gw].reshape(1, gh * gw, -1)
    t = t + pos
    for blk in model.blocks:
        t = blk(t)
    return model.norm(t)                                 # (B, gh*gw, dim)


def correspondence_loss(za, zb, idx_a, idx_b, eps=0.1, n_iters=30):
    """
    Sinkhorn correspondence loss.
    Cost = 1 - cosine similarity of patch features (overlapping patches only).
    Sinkhorn computes the plan P. The correct answer is the diagonal
    (patch k in A matches patch k in B).
    Loss = mean negative log of the row-normalized diagonal of P.
    """
    a = F.normalize(za.float()[:, idx_a], dim=-1)        # (B, n, dim)
    b = F.normalize(zb.float()[:, idx_b], dim=-1)
    C = 1 - a @ b.transpose(1, 2)                        # (B, n, n)
    log_P = log_sinkhorn(C, eps=eps, n_iters=n_iters)
    n = C.shape[1]
    diag = torch.diagonal(log_P, dim1=1, dim2=2)         # (B, n)
    return -(diag + math.log(n)).mean()                  # + log n: row sums of P are 1/n


def info_nce_loss(za, zb, idx_a, idx_b, tau=0.1):
    """Baseline without Sinkhorn: patch k in A should be most similar to patch k among all patches in B."""
    a = F.normalize(za.float()[:, idx_a], dim=-1)
    b = F.normalize(zb.float()[:, idx_b], dim=-1)
    logits = a @ b.transpose(1, 2) / tau                 # (B, n, n)
    B, n, _ = logits.shape
    target = torch.arange(n, device=logits.device).repeat(B)
    return F.cross_entropy(logits.reshape(B * n, n), target)


# %% Cell 4: tests (run on CPU, no model needed)
# Test 1: are the correspondence indices correct? Each patch gets its own number as content.
ids = torch.arange(GRID * GRID).reshape(GRID, GRID)
img = ids.repeat_interleave(PATCH, 0).repeat_interleave(PATCH, 1).float()
x = img[None, None].expand(2, 3, 32, 32).contiguous()

n_cases = 0
for offs in torch.cartesian_prod(*[torch.arange(0, GRID - CROP + 1)] * 4).tolist():
    for flip in (False, True):
        xa, xb, ia, ib = make_views(x, offsets=tuple(offs), flip=flip)
        pa = F.avg_pool2d(xa, PATCH).flatten(2)[:, 0][:, ia]   # patch numbers in A
        pb = F.avg_pool2d(xb, PATCH).flatten(2)[:, 0][:, ib]   # patch numbers in B
        assert torch.equal(pa, pb), (offs, flip)
        n_cases += 1
print(f"Test 1: correspondence correct in {n_cases} cases (all offsets, with and without flip)")

# Test 2: perfect features -> small loss
torch.manual_seed(0)
n = 36
f = torch.randn(4, n, 64)
idx = torch.arange(n)
loss_perfect = correspondence_loss(f, f.clone(), idx, idx)
print("Test 2: loss for identical features:", round(loss_perfect.item(), 4))
assert loss_perfect.item() < 0.1

# Test 3: independent random features -> large loss (order of magnitude log n = 3.58)
loss_random = correspondence_loss(torch.randn(4, n, 64), torch.randn(4, n, 64), idx, idx)
print("Test 3: loss for random features:", round(loss_random.item(), 3), "| log n =", round(math.log(n), 3))
assert loss_random.item() > 2.5

# Test 4: gradients reach the features
za = torch.randn(2, n, 64, requires_grad=True)
zb = torch.randn(2, n, 64)
correspondence_loss(za, zb, idx, idx).backward()
print("Test 4: gradient present:", za.grad.abs().sum().item() > 0, "| finite:", torch.isfinite(za.grad).all().item())
assert za.grad.abs().sum().item() > 0 and torch.isfinite(za.grad).all()

print("\nAll tests passed.")


# %% Cell 5: check with the real (untrained) ViT and real CIFAR images
x, _ = next(iter(train_loader))
x = x.to(device)
xa, xb, ia, ib = make_views(x)
print("View A:", tuple(xa.shape), "| view B:", tuple(xb.shape), "| overlapping patches n =", len(ia))

model.eval()
za = encode_any(model, photometric(xa))
zb = encode_any(model, photometric(xb))
print("Features A:", tuple(za.shape), "| features B:", tuple(zb.shape))

l_corr = correspondence_loss(za, zb, ia, ib)
l_nce = info_nce_loss(za, zb, ia, ib)
print(f"Correspondence loss: {l_corr.item():.3f} | InfoNCE: {l_nce.item():.3f} | log n = {math.log(len(ia)):.3f}")

model.train()
za = encode_any(model, photometric(xa))
zb = encode_any(model, photometric(xb))
correspondence_loss(za, zb, ia, ib).backward()
g = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
print("Gradients reached the ViT:", g > 0)
model.zero_grad()
