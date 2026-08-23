"""PyTorch implementation of AdamO."""

import math
from typing import Callable, Iterable, Optional, Tuple

import torch
from torch import Tensor


class AdamO(torch.optim.Optimizer):
    """Tuning-free Adam-style optimizer using a golden-step numerator.

    Args:
        params: Iterable of parameters or parameter-group dictionaries.
        lr: Upper bound on the step-size schedule. The default is tuning-free.
        betas: EMA coefficients for the first moment, second moment, and
            golden-step numerator, respectively.
        eps: Numerical-stability term added to the denominator.
        weight_decay: L2 penalty coefficient.
        amsgrad: Whether to use the AMSGrad second-moment maximum.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1.0,
        betas: Tuple[float, float, float] = (0.95, 0.999, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if len(betas) != 3 or any(not 0.0 <= beta < 1.0 for beta in betas):
            raise ValueError(f"Invalid beta parameters: {betas}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _numerator(second_moment: Tensor) -> Tensor:
        # s(x) = p*x^q with the values used by the reference implementation.
        return 0.2 * second_moment.pow(0.24)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Tensor]] = None):
        """Perform one optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2, beta3 = group["betas"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamO does not support sparse gradients")
                if group["weight_decay"] != 0:
                    grad = grad.add(param, alpha=group["weight_decay"])

                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                    state["numerator"] = torch.zeros_like(param)
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = torch.zeros_like(param)

                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                numerator = state["numerator"]

                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                if group["amsgrad"]:
                    max_exp_avg_sq = state["max_exp_avg_sq"]
                    torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    second_moment = max_exp_avg_sq
                else:
                    second_moment = exp_avg_sq

                denominator = second_moment.sqrt().div(
                    math.sqrt(1 - beta2**step)
                ).add_(group["eps"])
                numerator.mul_(beta3).add_(
                    self._numerator(exp_avg_sq), alpha=1 - beta3
                )
                exp_avg.mul_(beta1).addcmul_(
                    grad, numerator, value=1 - beta1
                )

                bias_corrected_avg = exp_avg / (1 - beta1**step)
                step_size = min(group["lr"], 1 / math.sqrt(step))
                param.addcdiv_(bias_corrected_avg, denominator, value=-step_size)

        return loss

