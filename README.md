# Sinkhorn Correspondence SSL

Self-supervised patch correspondence learning for a small Vision Transformer on CIFAR-10, using an own implementation of a differentiable, log-domain Sinkhorn layer in PyTorch.

This is a small exploration, not a state-of-the-art method. The goal was to build the pipeline end to end (ViT, differentiable optimal transport, correspondence loss, evaluation), test the parts, and report what happened, including a result that did not go the way one might hope (see [Results](#results)).

## Idea

Cutting two difffferent views from one image, placing the crops ourselves, hence we know exactly which patch in view A shows the same image content as which patch in view B. A ViT encodes both views into patch features. A Sinkhorn layer turns the feature similarities into a soft, balanced assignment between the patches of A and B. The loss rewards assignments that agree with the known correspondence. No labels are used.


```mermaid
flowchart LR
  I["CIFAR-10 image"] --> A["view A (24x24)"]
  I --> B["view B (24x24), mirrored with p=0.5"]
  A --> E["ViT encoder (patch features)"]
  B --> E
  E --> C["cost matrix C = 1 - cosine similarity"]
  C --> S["log-domain Sinkhorn, transport plan P"]
  S --> L["loss: -log of row-normalized diagonal of P"]
```

The smooth operations make the loss is differentiable: the error flows back through the transport plan and the cost matrix into the ViT weights.

## Method

**Views.** Two crops of 6x6 patches (24x24 pixels), aligned to the 4x4 patch grid of the 32x32 image, so patch correspondences are exact. They overlap in at least 16 patches. Only the overlapping patches enter the loss, since all others have no counterpart. View B is mirrored with probability 0.5, and both views get an independent random brightness and color shift. Offsets and mirroring are sampled once per batch so that every image has the same number of overlapping patches.

**Local positional embeddings.** Each crop uses only the local part (top-left 6x6) of the ViT's positional embedding. If both views used the position of a patch in the original image, the network could match patches by position alone and would not need to look at the content.

**Sinkhorn layer.** `log_sinkhorn` computes the entropy-regularized transport plan between the N patches of view A and the M patches of view B with uniform marginals (every patch has the same mass), entirely in the log domain, so that small regularization values do not underflow:

```python
logK = -C / eps
for _ in range(n_iters):
    f = log_a - torch.logsumexp(logK + g.unsqueeze(1), dim=2)   # rescale rows
    g = log_b - torch.logsumexp(logK + f.unsqueeze(2), dim=1)   # rescale columns
log_P = logK + f.unsqueeze(2) + g.unsqueeze(1)
```

**Loss.** With cost `C = 1 - cos(a_i, b_j)`, the correct assignment is the diagonal of `P`. The loss is the mean of `-log(n * P_ii)`. A random network scores about `log n`, a perfect one 0. Settings: eps = 0.1, 30 iterations.

**Baseline.** An InfoNCE loss on the same task (temperature 0.1), without the Sinkhorn balancing of rows and columns.

## Repository

| File | Content |
|---|---|
| `01_vit_cifar10.py` | ViT (patch embedding, attention, blocks), CIFAR-10 data, supervised training as a sanity check |
| `02_sinkhorn.py` | `log_sinkhorn`, a naive reference implementation, and five tests |
| `03_correspondence.py` | view generation with known correspondence, color augmentation, `encode_any`, correspondence loss, InfoNCE baseline, tests |
| `04_ssl_training.py` | self-supervised training for both losses, patch-matching and kNN evaluation, plots |

Each file consists of notebook cells separated by `# %%`. They share state (model, functions, data loaders), so they are meant to be run in order in one notebook.

## Results

Setup: ViT with patch size 4, embedding dimension 192, 6 blocks, 3 heads (about 2.69 M parameters). 10 epochs, batch size 256, AdamW (lr 5e-4, weight decay 0.05, 2 warmup epochs, cosine schedule), mixed precision, one seed per loss, about 24 s per epoch including evaluation on a Kaggle GPU (T4).

Evaluation on the CIFAR-10 test set:

- **Patch-matching accuracy:** how often the most similar patch (cosine similarity) in view B is the correct one.
- **kNN accuracy:** weighted kNN classification (k = 20, temperature 0.07) on frozen, mean-pooled features of the central 24x24 crop, with the training set as reference. Labels are used only for counting, never for training.

| Model | Patch-match acc | kNN acc after epoch 1 | kNN acc after epoch 10 |
|---|---|---|---|
| untrained | 0.527 | 0.315 | 0.315 |
| InfoNCE | 0.999 | 0.418 | 0.358 |
| Sinkhorn | 0.999 | 0.417 | 0.354 |

For reference, the same ViT trained supervised with labels for 20 epochs reaches 0.808 test accuracy (a different protocol, not directly comparable).

![Patch-matching and kNN accuracy over training epochs](assets/ssl_curves.png)

**What the results show**

- The pipeline works end to end. The loss decreases, gradients flow through the Sinkhorn layer into the ViT, and the network solves the matching task (99.9%).
- The task is too easy. Even the untrained network matches 52.7% of the patches correctly, and after one epoch it is above 99%. Within a pair of views, patches can be told apart by color and texture, so the network does not need to understand image content.
- The features help classification only briefly. kNN accuracy peaks after the first epoch (41.7%) and then declines steadily. A plausible explanation is that the features specialize in the matching cues and lose more general information. This was not tested.
- Sinkhorn and InfoNCE are indistinguishable here. The differences are below 0.01 and change sign across epochs, with one seed each. No claim is made that Sinkhorn is better or worse.
- The test set was monitored every epoch but not used to choose an epoch or hyperparameters. The whole curve is reported.

## Tests

- **Sinkhorn (`02_sinkhorn.py`):** row and column sums match the marginals (max deviation about 2e-8), agreement with a naive implementation (float64), numerical stability at eps = 0.01 where the naive version produces non-finite values, `gradcheck` in float64, and recovery of a known permutation.
- **Correspondence (`03_correspondence.py`):** the patch indices are correct for all 162 combinations of crop offsets and mirroring, the loss is close to 0 for identical features (0.004) and above `log n` for random features (4.14 vs. 3.58), and gradients are present and finite.

## Limitations and next steps

- One seed per loss and one dataset (CIFAR-10, 32x32 images), so small differences should not be interpreted.
- The matching task is easy (see above). A harder variant is the natural next step: patches from other images in the batch as additional negatives, stronger augmentation, and a smaller overlap, so that the features have to capture image content. Sinkhorn and InfoNCE would then be compared again with several seeds.
- Evaluation is limited to patch matching and kNN on a small ViT. Longer schedules, larger models, and other datasets were not tried.

## Running it

The code was run in a single Kaggle notebook with a GPU and internet access, by pasting the files cell by cell in the order `01` to `04`. File paths for the data (`/kaggle/working/data`) and outputs are Kaggle-specific and need to be changed for other environments.

Requirements: Python 3, PyTorch, torchvision, matplotlib.

## AI assistance

This project was developed with the help of an LLM (Claude Sonnet 5.5, Anthropic) used as a pair-programming and tutoring tool. The LLM drafted code and explanations. I set the project direction, ran and debugged all experiments, reviewed the code, and analyzed the results. The tests in each file document how correctness was checked.

## References

- M. Cuturi, *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*, NeurIPS 2013.
- A. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021.
- A. van den Oord et al., *Representation Learning with Contrastive Predictive Coding*, 2018.

## License

MIT
