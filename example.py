"""Two AdaFRMNet operations on synthetic inputs. Requires PyTorch 2.x."""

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


def demo():
    # Activations [batch, time, group]. Controls add a final memory-state axis.
    phi = torch.tensor([[[0.2], [0.8], [0.4]]])
    write = torch.ones(1, 3, 1, 3)
    keep = torch.tensor([0.25, 0.5, 0.9]).expand_as(write)
    totals, mass = scan_reference(phi, keep, write)
    history = totals[:, -1] / mass[:, -1]
    weights = keep[0, 0, 0].unsqueeze(1) ** torch.arange(2, -1, -1)
    torch.testing.assert_close(history.flatten(), weights @ phi.flatten() / weights.sum(1))
    print("Memory averages:", history.flatten().tolist())

    # Four cell offsets in (row, column) order. Geometry is illustrative.
    offsets = torch.tensor([[0., 1.], [1., 0.], [0., -1.], [-1., 0.]])
    scores = ellipse_score(offsets, torch.tensor([0., 0.5]),
                           torch.tensor([1.5, 2.]), torch.tensor(0.))
    relative = scores / scores.sum().clamp_min(1e-12)
    torch.testing.assert_close(relative.sum(), torch.tensor(1.))
    print("Normalized location weights:", relative.tolist())


if __name__ == "__main__":
    demo()
