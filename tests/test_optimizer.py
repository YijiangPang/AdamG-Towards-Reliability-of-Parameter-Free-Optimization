import torch

from adamg import AdamG


def test_optimizer_reduces_quadratic_loss():
    parameter = torch.nn.Parameter(torch.tensor([3.0]))
    optimizer = AdamG([parameter])
    initial_loss = parameter.square().item()

    for _ in range(100):
        optimizer.zero_grad()
        loss = parameter.square().sum()
        loss.backward()
        optimizer.step()

    assert parameter.square().item() < initial_loss


def test_state_dict_round_trip():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    optimizer = AdamG([parameter], amsgrad=True)
    parameter.square().sum().backward()
    optimizer.step()

    restored = AdamG([torch.nn.Parameter(parameter.detach().clone())], amsgrad=True)
    restored.load_state_dict(optimizer.state_dict())
    assert restored.param_groups[0]["betas"] == (0.95, 0.999, 0.95)
