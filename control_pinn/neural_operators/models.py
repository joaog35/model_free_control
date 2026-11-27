"""Feedback operators for the archived Brauer P1 plant."""
import torch
from torch import nn
from torch.nn import functional as F

from deeponet_model import mlp
from mionet_supervised import interpolation_matrix


def centers(z):
    full = F.pad(z, (1, 1))
    return (full[..., :-1] + full[..., 1:]) * .5


def fit(mean, scale, samples, floor):
    mean.copy_(samples.mean(0))
    scale.copy_(samples.std(0, correction=0).clamp_min(floor))


class PNO(nn.Module):
    def __init__(self, model, settings):
        super().__init__()
        width = settings['width']
        sensors = interpolation_matrix(model.config, settings['reference_sensors'])
        self.register_buffer('sensors', torch.from_numpy(sensors))
        for name, count in [('state', model.n), ('reference', len(sensors))]:
            self.register_buffer(name + '_mean', torch.zeros(count))
            self.register_buffer(name + '_scale', torch.ones(count))
            setattr(self, name + '_branch', mlp(count, [width], width, 'tanh'))
        self.time_branch = mlp(1, [width], width, 'tanh')
        self.value_head = mlp(3 * width, [width, width], 1, 'tanh')
        self.eta_head = mlp(3 * width, [width, width], model.n, 'tanh')
        nn.init.zeros_(self.eta_head[-1].weight)
        self.register_buffer('value_scale', torch.ones(()))
        self.register_buffer('adjoint_scale', torch.ones(()))

    def fit(self, z, r, value, adjoint, floor):
        fit(self.state_mean, self.state_scale, z.flatten(0, 1), floor)
        fit(self.reference_mean, self.reference_scale, r @ self.sensors.T, floor)
        self.value_scale.copy_(value.square().mean().sqrt().clamp_min(floor))
        self.adjoint_scale.copy_(adjoint.square().mean().sqrt().clamp_min(floor))

    def features(self, z, r, t):
        state = self.state_branch((z - self.state_mean) / self.state_scale)
        reference = self.reference_branch((r @ self.sensors.T - self.reference_mean)
                                          / self.reference_scale)
        time = self.time_branch(t.unsqueeze(-1))
        return torch.cat((state, reference, time), dim=-1)

    def value(self, z, r, t):
        return self.value_scale * self.value_head(self.features(z, r, t)).squeeze(-1)

    def eta(self, z, r, t):
        return self.adjoint_scale * self.eta_head(self.features(z, r, t))

    def action(self, plant, z, r, t, k):
        eta = self.eta(z, r, t)
        # B_d = A(z)^(-1) D. Apply its transpose via an adjoint solve.
        pullback = input_pullback(plant, z, eta)
        return -.5 * torch.linalg.solve(
            plant.weights[k] * plant.R, pullback.unsqueeze(-1)).squeeze(-1)


def input_pullback(plant, z, covector):
    dual = torch.linalg.solve_ex(plant.brauer_lhs(z).transpose(-2, -1),
                                 covector.unsqueeze(-1))[0].squeeze(-1)
    return dual @ plant.discrete_load


class SpectralBlock(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        # Store real/imaginary components so module.to(dtype=...) preserves both.
        self.weight = nn.Parameter(torch.randn(width, width, modes, 2) / width)
        self.local = nn.Conv1d(width, width, 1)

    def forward(self, x):
        spectrum = torch.fft.rfft(x)
        weight = torch.view_as_complex(self.weight)
        low = torch.einsum('bim,iom->bom', spectrum[..., :self.modes], weight)
        filtered = F.pad(low, (0, spectrum.shape[-1] - self.modes))
        return F.gelu(self.local(x) + torch.fft.irfft(filtered, n=x.shape[-1]))


class FNO(nn.Module):
    def __init__(self, model, settings):
        super().__init__()
        width = settings['width']
        self.padding = settings['padding']
        self.register_buffer('position', torch.from_numpy(model.x_control / model.config.length))
        for name in ('state', 'reference', 'control'):
            self.register_buffer(name + '_mean', torch.zeros(model.m))
            self.register_buffer(name + '_scale', torch.ones(model.m))
        modes = min(settings['modes'], (model.m + 2 * self.padding) // 2 + 1)
        self.lift = nn.Conv1d(4, width, 1)
        self.blocks = nn.Sequential(*(SpectralBlock(width, modes) for _ in range(settings['blocks'])))
        self.project = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(),
                                     nn.Conv1d(width, 1, 1))

    def fit(self, z, r, u, floor):
        fit(self.state_mean, self.state_scale, centers(z.flatten(0, 1)), floor)
        fit(self.reference_mean, self.reference_scale, centers(r), floor)
        fit(self.control_mean, self.control_scale, u.flatten(0, 1), floor)

    def forward(self, z, r, t):
        state = (centers(z) - self.state_mean) / self.state_scale
        ref = (centers(r) - self.reference_mean) / self.reference_scale
        features = torch.stack((state, ref, self.position.expand_as(state),
                                t[:, None].expand_as(state)), dim=1)
        x = self.blocks(F.pad(self.lift(features), (self.padding, self.padding)))
        return self.project(x[..., self.padding:self.padding + state.shape[-1]]).squeeze(1)

    def action(self, plant, z, r, t, k):
        return self.control_mean + self.control_scale * self(z, r, t)
