# AdamO

AdamO is a tuning-free, Adam-style optimizer from **Towards Reliability of
Parameter-Free Optimization** by Yijiang Pang, Shuyang Yu, Bao Hoang, and
Jiayu Zhou. The paper studies a practical weakness of parameter-free
optimizers: strong results on some tasks do not necessarily translate into
reliable performance across diverse, previously unseen optimization problems.
It therefore introduces *reliability* as an evaluation criterion—how
consistently an optimizer stays close to the best manually tuned Adam baseline.

The manuscript names the proposed algorithm **AdamG**; this repository exposes
its reference implementation under the original code name **AdamO**.

## Method

AdamO embeds a golden-step numerator into Adam. Given the uncorrected
second-moment estimate `v`, it computes `s(v) = 0.2 v^0.24`, smooths this value
with a third exponential moving average, and incorporates the result into the
first moment. The parameter update uses Adam's bias-corrected denominator and
the schedule `min(lr, 1/sqrt(t))`. With the default `lr=1`, no task-specific
learning-rate search is intended.

## Install

From a local clone:

```bash
python -m pip install .
```

After replacing `OWNER` with the GitHub account or organization hosting this
repository, it can also be installed directly from GitHub:

```bash
python -m pip install git+https://github.com/OWNER/AdamO.git
```

## Quick start

```python
import torch
from adamo import AdamO

model = torch.nn.Linear(10, 1)
optimizer = AdamO(model.parameters())

for features, targets in data_loader:
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(features), targets)
    loss.backward()
    optimizer.step()
```

The defaults are `lr=1.0`, `betas=(0.95, 0.999, 0.95)`, and `eps=1e-8`.

## Citation

If this optimizer is useful in your work, please cite:

```bibtex
@inproceedings{pang2026reliability,
  title   = {Towards Reliability of Parameter-Free Optimization},
  author  = {Pang, Yijiang and Yu, Shuyang and Hoang, Bao and Zhou, Jiayu},
  year    = {2026}
}
```

## License

MIT

