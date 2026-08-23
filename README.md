# AdamG: Towards Reliability of Parameter-Free Optimization

Minimal PyTorch implementation of **AdamG**, the Adam-style parameter-free
optimizer introduced in:

> Yijiang Pang, Shuyang Yu, Bao Hoang, and Jiayu Zhou. *Towards Reliability of
> Parameter-Free Optimization*. Accepted at the 2026 SIAM International
> Conference on Data Mining (SDM 2026).

## Paper in brief

Learning-rate tuning has a major effect on the practical performance of deep
learning optimizers, but finding a good value can require many expensive
training runs. Parameter-free optimizers aim to remove this search while
remaining competitive with the best manually tuned optimizer.

The paper identifies an additional requirement for these methods:
**reliability**. A useful parameter-free optimizer should perform consistently
close to the best manually tuned Adam configuration across diverse and unseen
optimization problems—not only achieve strong results on selected tasks.

The paper derives a golden step size from AdaGrad-Norm and uses it to construct
GOG, a parameter-free AdaGrad-Norm variant. It then integrates the same idea
with Adam to obtain **AdamG**, a practical optimizer with momentum. Across the
paper's image-classification and language-model experiments, AdamG is more
reliable than the evaluated parameter-free baselines and performs close to
manually tuned Adam.

## How AdamG works

AdamG maintains Adam's exponential moving average of squared gradients `v`.
At every update, it evaluates the golden-step numerator

```text
s(v) = 0.2 * v^0.24
```

and smooths it with a third exponential moving average `r`. Instead of placing
`r` directly in the final update, AdamG uses it to scale the gradient entering
the first-moment estimate. The resulting bias-corrected first moment is divided
by Adam's bias-corrected second-moment denominator.

The update is capped by the schedule `min(lr, 1/sqrt(t))`. With the default
`lr=1`, AdamG is intended to be used without a task-specific learning-rate
search.

## Quick install

Python 3.9 or newer is required. From a clone of this repository:

```bash
python -m pip install .
```

For editable development:

```bash
python -m pip install -e .
```

PyTorch is the only runtime dependency. Install the appropriate PyTorch build
for your CPU or CUDA environment if needed.

## Quick start

```python
import torch
from adamg import AdamG

model = torch.nn.Linear(10, 1)
optimizer = AdamG(model.parameters())

for features, targets in data_loader:
    optimizer.zero_grad()
    prediction = model(features)
    loss = torch.nn.functional.mse_loss(prediction, targets)
    loss.backward()
    optimizer.step()
```

Important parameters:

| Parameter | Meaning | Default |
|---|---|---|
| `lr` | Upper bound for the `1/sqrt(t)` step schedule | `1.0` |
| `betas` | EMA rates for the first moment, second moment, and golden numerator | `(0.95, 0.999, 0.95)` |
| `eps` | Numerical-stability term | `1e-8` |
| `weight_decay` | L2 penalty | `0.0` |
| `amsgrad` | Use the AMSGrad second-moment maximum | `False` |

The default configuration is the parameter-free setting used by the optimizer.

## Citation

```bibtex
@inproceedings{pang2026reliability,
  title     = {Towards Reliability of Parameter-Free Optimization},
  author    = {Pang, Yijiang and Yu, Shuyang and Hoang, Bao and Zhou, Jiayu},
  booktitle = {Proceedings of the 2026 SIAM International Conference on Data Mining},
  year      = {2026}
}
```

## License

MIT
