# Shared TALP PRO utilities extracted unchanged from the historical runner.
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DATASETS = {
    "hopper-simple": "mujoco/hopper/simple-v0",
    "hopper-medium": "mujoco/hopper/medium-v0",
    "hopper-expert": "mujoco/hopper/expert-v0",
    "walker2d-simple": "mujoco/walker2d/simple-v0",
    "walker2d-medium": "mujoco/walker2d/medium-v0",
    "walker2d-expert": "mujoco/walker2d/expert-v0",
    "halfcheetah-simple": "mujoco/halfcheetah/simple-v0",
    "halfcheetah-medium": "mujoco/halfcheetah/medium-v0",
    "halfcheetah-expert": "mujoco/halfcheetah/expert-v0",
    "ant-medium": "mujoco/ant/medium-v0",
}


REFS = {"hopper": (-20.272305, 3234.3), "walker2d": (1.629008, 4592.3),
        "halfcheetah": (-280.178953, 12135.0), "ant": (-325.6, 3879.7)}


class Data:
    pass


class Sampler:
    """Mỗi seed một Generator riêng: minibatch của seed s không phụ thuộc seed khác."""

    def __init__(self, idx_lists: list[np.ndarray], seeds: list[int], dev: torch.device, salt: int) -> None:
        L = max(len(x) for x in idx_lists)
        pad = np.zeros((len(idx_lists), L), np.int64)
        for s, x in enumerate(idx_lists):
            pad[s, :len(x)] = x
        self.pad = torch.as_tensor(pad, device=dev)
        self.lens = [len(x) for x in idx_lists]
        self.gens = [torch.Generator(device=dev).manual_seed(int(sd) * 7919 + salt) for sd in seeds]
        self.dev = dev

    def __call__(self, n: int) -> torch.Tensor:          # [S, n] chỉ số toàn cục
        rows = [self.pad[s, torch.randint(0, self.lens[s], (n,), generator=g, device=self.dev)]
                for s, g in enumerate(self.gens)]
        return torch.stack(rows)


class BLinear(nn.Module):
    """G lớp Linear độc lập chạy bằng một baddbmm. Khởi tạo riêng theo seed từng nhóm."""

    def __init__(self, G: int, i: int, o: int, gseeds: list[int], salt: int, scale: float = 1.0) -> None:
        super().__init__()
        bound = 1.0 / math.sqrt(i)
        w, b = torch.empty(G, i, o), torch.empty(G, 1, o)
        for g in range(G):
            gen = torch.Generator().manual_seed(int(gseeds[g]) * 100_003 + salt)
            w[g] = (torch.rand(i, o, generator=gen) * 2 - 1) * bound * scale
            b[g] = (torch.rand(1, o, generator=gen) * 2 - 1) * bound * scale
        self.w, self.b = nn.Parameter(w), nn.Parameter(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [G,B,i] -> [G,B,o]
        return torch.baddbmm(self.b, x, self.w)


class BMLP(nn.Module):
    def __init__(self, G: int, i: int, o: int, hidden: int, depth: int, gseeds: list[int], salt: int,
                 tanh_out: bool = False, out_scale: float = 1.0) -> None:
        super().__init__()
        dims = [i] + [hidden] * depth
        self.layers = nn.ModuleList(BLinear(G, dims[k], dims[k + 1], gseeds, salt * 97 + k) for k in range(depth))
        self.out = BLinear(G, hidden, o, gseeds, salt * 97 + 50, out_scale)
        self.tanh_out = tanh_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = F.silu(F.layer_norm(layer(x), (layer.w.shape[-1],)))
        x = self.out(x)
        return torch.tanh(x) if self.tanh_out else x


def grouped(x: torch.Tensor, per: int) -> torch.Tensor:
    """[S,M,f] -> [S*per,M,f] (nhóm g = s*per + p nhận input của seed s)."""
    S, M, f = x.shape
    return x.unsqueeze(1).expand(S, per, M, f).reshape(S * per, M, f)


def gather_seed(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [S,N,f] theo seed, idx [S,M] -> [S,M,f]."""
    return x[torch.arange(x.shape[0], device=x.device)[:, None], idx]


def boot_ci(x: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    rng = np.random.default_rng(seed)
    mm = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))


def iqm(x: np.ndarray) -> float:
    x = np.sort(x)
    k = int(np.floor(len(x) * .25))
    return float(x[k:len(x) - k].mean()) if len(x) - 2 * k > 0 else float(x.mean())
