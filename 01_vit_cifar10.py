# Block 1: Small Vision Transformer + training loop (CIFAR-10)
# In Kaggle: copy each "# %%" section into its own cell.

# %% Cell 1: imports and setup
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)


# %% Cell 2: model
class PatchEmbed(nn.Module):
    """Image (B,3,32,32) -> patch tokens (B,64,dim) for patch size 4."""
    def __init__(self, patch=4, in_ch=3, dim=192):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)                    # (B, dim, 8, 8)
        return x.flatten(2).transpose(1, 2) # (B, 64, dim)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)           # each (B, heads, N, head_dim)
        x = F.scaled_dot_product_attention(q, k, v)    # (B, heads, N, head_dim)
        x = x.transpose(1, 2).reshape(B, N, D)
        return self.out(x)


class Block(nn.Module):
    """Pre-norm transformer block: attention + MLP, each with a residual connection."""
    def __init__(self, dim, heads, mlp_ratio=4, drop=0.1):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(drop),
            nn.Linear(dim * mlp_ratio, dim), nn.Dropout(drop),
        )

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    def __init__(self, patch=4, dim=192, depth=6, heads=3, n_classes=10, img=32):
        super().__init__()
        self.embed = PatchEmbed(patch, 3, dim)             # image -> patch tokens
        n_patches = (img // patch) ** 2                    # number of patches (64)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, dim))  # learnable position embedding
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])  # transformer blocks
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)              # classification layer: dim -> classes

    def encode(self, x):
        """Returns patch features (B, N, dim). Used later for SSL."""
        x = self.embed(x) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, x):
        return self.head(self.encode(x).mean(dim=1))  # mean pooling over patches


model = ViT().to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")


# %% Cell 3: data
mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)  # CIFAR-10 per-channel statistics
train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(mean, std)])
test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

root = "/kaggle/working/data"
train_set = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
test_set = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=test_tf)

train_loader = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=2, drop_last=True)
test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2)


# %% Cell 4: training (supervised sanity check)
EPOCHS = 20
LR = 1e-3
WARMUP = 2  # epochs

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
steps_per_epoch = len(train_loader)
total_steps = EPOCHS * steps_per_epoch
warmup_steps = WARMUP * steps_per_epoch

def lr_at(step):
    """Linear warmup, then cosine decay to zero."""
    if step < warmup_steps:
        return LR * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return LR * 0.5 * (1 + math.cos(math.pi * progress))

scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))


@torch.no_grad()
def evaluate():
    model.eval()
    correct = 0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(test_set)


step = 0
for epoch in range(EPOCHS):
    model.train()
    running = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running += loss.item()
        step += 1
    print(f"Epoch {epoch + 1:2d}/{EPOCHS} | loss {running / steps_per_epoch:.3f} | test acc {evaluate():.3f}")

torch.save(model.state_dict(), "/kaggle/working/vit_supervised.pt")
