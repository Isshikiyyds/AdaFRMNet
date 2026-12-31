"""Minimal synthetic traffic forecasting demo. Requires PyTorch 2.x."""

import torch
from torch import Tensor


def scan_reference(phi: Tensor, retention: Tensor, write: Tensor) -> tuple[Tensor, Tensor]:
    numerator = torch.zeros_like(write[:, 0])
    mass = torch.zeros_like(numerator)
    numerators = []
    masses = []
    for activation, keep, new in zip(phi.unbind(1), retention.unbind(1), write.unbind(1)):
        numerator = keep * numerator + new * activation.unsqueeze(-1)
        mass = keep * mass + new
        numerators.append(numerator)
        masses.append(mass)
    return torch.stack(numerators, dim=1), torch.stack(masses, dim=1)


def ellipse_score(points, center, radii, angle):
    row, col = (points - center).unbind(-1)
    cos, sin = angle.cos(), angle.sin()
    axes = torch.stack((cos * row + sin * col, -sin * row + cos * col), dim=-1) / radii
    return (1 - torch.linalg.vector_norm(axes, dim=-1)).relu()


def features(window):
    # Input: batch x history x cells, with the target cell first.
    local = window[:, :, 0]
    offsets = window.new_tensor([[0., 1.], [1., 0.], [0., -1.], [-1., 0.]])
    scores = ellipse_score(offsets, window.new_tensor([0., 0.5]),
                           window.new_tensor([1.5, 2.]), window.new_tensor(0.))
    spatial = scores / scores.sum().clamp_min(1e-12)
    nearby = window[:, :, 1:] @ spatial

    # Three overlapping flow levels, with synthetic centers in flow units.
    centers = window.new_tensor([30., 50., 70.])
    phi = (-0.5 * ((local[..., None] - centers) / 12.).square()).softmax(-1)
    change = local.diff(dim=1, prepend=local[:, :1]).abs()
    # A simple input-dependent gate replaces the learned controller in this demo.
    keep = torch.exp(-0.15 - change / 12.)[:, :, None, None].expand(*phi.shape, 1)
    total, mass = scan_reference(phi, keep, 1 - keep)
    states = (total / mass.clamp_min(1e-12))[:, -1, :, 0]

    # Expand the recurrence to recover the contribution of each observation.
    reverse = keep.flip(1)
    survival = torch.cat([torch.ones_like(reverse[:, :1]),
                          reverse[:, :-1].cumprod(1)], dim=1).flip(1)
    history = ((1 - keep) * survival / mass[:, -1:])[:, :, :, 0]
    torch.testing.assert_close((history * phi).sum(1), states)

    # Each rule has a linear consequent. Fit them together by ridge regression.
    basis = torch.stack([torch.ones_like(local[:, -1]), local[:, -1] / 50.,
                         nearby[:, -1] / 50., (local[:, -1] - local[:, -2]) / 10.], -1)
    return (states[..., None] * basis[:, None]).flatten(1), history[:, :, 0], spatial


def demo():
    torch.manual_seed(20260907)
    torch.set_num_threads(1)
    t = torch.arange(240, dtype=torch.float32)[:, None]
    offsets = torch.tensor([0., 2., -1., 4., -3.])
    flows = 50 + 17 * torch.sin((t + offsets) * (2 * torch.pi / 48))
    flows += 2 * torch.randn_like(flows)
    windows = flows.unfold(0, 36, 1).transpose(1, 2)
    # Split by time before fitting. The last training target precedes test inputs.
    train, test = windows[:145], windows[180:]
    x, _, _ = features(train[:, :24])
    target = train[:, 24:, 0]
    coef = torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.size(1)), x.T @ target)
    inputs, history, spatial = features(test[:, :24])
    estimate = inputs @ coef
    assert estimate.shape == (len(test), 12) and torch.isfinite(estimate).all()
    print('Synthetic 12-step forecast:', [round(v, 2) for v in estimate[0].tolist()])
    print('Largest memory weight at index (0 = oldest):', history[0].argmax().item())
    print('Location weights in input order:', [round(v, 4) for v in spatial.tolist()])
    print('Synthetic test MAE:', (estimate - test[:, 24:, 0]).abs().mean().item())


if __name__ == '__main__':
    demo()
