# Block 2: Log-domain Sinkhorn (differentiable optimal transport) + tests
# In Kaggle: copy each "# %%" section into its own cell.

# %% Cell 1: imports
import math
import torch


# %% Cell 2: log-domain Sinkhorn
def log_sinkhorn(C, eps=0.1, n_iters=50):
    """
    Entropy-regularized optimal transport in the log domain.

    C:       cost matrix (B, N, M), e.g. 1 - cosine similarity
    eps:     regularization strength. Small = hard assignment, large = soft assignment
    n_iters: number of Sinkhorn iterations

    Returns log P (B, N, M), the transport plan in log space.
    Marginals: row sums of P = 1/N, column sums of P = 1/M.
    """
    if C.dtype in (torch.float16, torch.bfloat16):
        C = C.float()                  # only upcast half precision (mixed-precision training)
    B, N, M = C.shape
    log_a = -math.log(N)               # log of the uniform row mass 1/N
    log_b = -math.log(M)               # log of the uniform column mass 1/M
    logK = -C / eps                    # log of the kernel K = exp(-C/eps)

    f = torch.zeros(B, N, dtype=C.dtype, device=C.device)  # log scaling factors, rows
    g = torch.zeros(B, M, dtype=C.dtype, device=C.device)  # log scaling factors, columns

    for _ in range(n_iters):
        # rescale rows so that row sums = 1/N
        f = log_a - torch.logsumexp(logK + g.unsqueeze(1), dim=2)
        # rescale columns so that column sums = 1/M
        g = log_b - torch.logsumexp(logK + f.unsqueeze(2), dim=1)

    return logK + f.unsqueeze(2) + g.unsqueeze(1)


def naive_sinkhorn(C, eps=0.1, n_iters=50):
    """Naive version without log domain. Only used as a reference in the tests."""
    B, N, M = C.shape
    K = torch.exp(-C / eps)
    a = torch.full((B, N), 1.0 / N, dtype=C.dtype, device=C.device)
    b = torch.full((B, M), 1.0 / M, dtype=C.dtype, device=C.device)
    u = torch.ones_like(a)
    v = torch.ones_like(b)
    for _ in range(n_iters):
        u = a / (K @ v.unsqueeze(2)).squeeze(2)
        v = b / (K.transpose(1, 2) @ u.unsqueeze(2)).squeeze(2)
    return u.unsqueeze(2) * K * v.unsqueeze(1)


# %% Cell 3: tests
torch.manual_seed(0)

# Test 1: marginals are satisfied
C = torch.rand(4, 16, 16)
P = log_sinkhorn(C, eps=0.1, n_iters=200).exp()
print("Test 1: row sums, max deviation   :", (P.sum(2) - 1 / 16).abs().max().item())
print("        column sums, max deviation:", (P.sum(1) - 1 / 16).abs().max().item())
assert torch.allclose(P.sum(2), torch.full((4, 16), 1 / 16), atol=1e-4)
assert torch.allclose(P.sum(1), torch.full((4, 16), 1 / 16), atol=1e-4)

# Test 2: matches the naive version (at large eps, where the naive version is stable)
C = torch.rand(2, 8, 8, dtype=torch.float64)
P_log = log_sinkhorn(C, eps=0.5, n_iters=100).exp()
P_naive = naive_sinkhorn(C, eps=0.5, n_iters=100)
print("Test 2: max deviation from naive version:", (P_log - P_naive).abs().max().item())
assert torch.allclose(P_log, P_naive, atol=1e-5)

# Test 3: stability at small eps. The naive version underflows here.
C = torch.rand(1, 8, 8) * 100
P_log = log_sinkhorn(C, eps=0.01, n_iters=50).exp()
P_naive = naive_sinkhorn(C, eps=0.01, n_iters=50)
print("Test 3: log version finite:", torch.isfinite(P_log).all().item(),
      "| naive version finite:", torch.isfinite(P_naive).all().item())
assert torch.isfinite(P_log).all()

# Test 4: gradients (compared against numerical derivatives)
C = torch.rand(1, 5, 5, dtype=torch.float64, requires_grad=True)
ok = torch.autograd.gradcheck(lambda c: log_sinkhorn(c, eps=0.5, n_iters=20), (C,))
print("Test 4: gradcheck passed:", ok)

# Test 5: a known assignment is recovered
N = 12
perm = torch.randperm(N)
C = torch.ones(1, N, N)
C[0, torch.arange(N), perm] = 0.0      # cost 0 only on the correct assignment
P = log_sinkhorn(C, eps=0.05, n_iters=100).exp()
acc = (P[0].argmax(dim=1) == perm).float().mean().item()
print("Test 5: assignment recovered:", acc)
assert acc == 1.0

print("\nAll tests passed.")
