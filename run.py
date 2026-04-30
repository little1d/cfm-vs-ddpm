import argparse
import math
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

try:
    from scipy.optimize import linear_sum_assignment

    SCIPY_AVAILABLE = True
except Exception:
    linear_sum_assignment = None
    SCIPY_AVAILABLE = False


DATASETS = ("two_moons", "eight_gaussians")
N_TRAINS = (128, 256, 512, 1024)
SEEDS = (0, 1, 2)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sample_eight_gaussians(n, rng):
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    centers = np.stack([2.0 * np.cos(angles), 2.0 * np.sin(angles)], axis=1)
    labels = rng.integers(0, 8, size=n)
    x = centers[labels] + 0.12 * rng.normal(size=(n, 2))
    return x.astype(np.float32), labels.astype(np.int64), centers.astype(np.float32)


def make_dataset(name, n_train, n_test, seed):
    rng = np.random.default_rng(seed)
    if name == "two_moons":
        x_train, _ = make_moons(n_samples=n_train, noise=0.08, random_state=seed)
        x_test, _ = make_moons(n_samples=n_test, noise=0.08, random_state=seed + 10_000)
        centers = None
    elif name == "eight_gaussians":
        x_train, _, centers = sample_eight_gaussians(n_train, rng)
        x_test, _, _ = sample_eight_gaussians(n_test, np.random.default_rng(seed + 10_000))
    else:
        raise ValueError(f"Unknown dataset: {name}")

    x_train = x_train.astype(np.float32)
    x_test = x_test.astype(np.float32)
    standardizer = Standardizer(x_train.mean(axis=0), x_train.std(axis=0) + 1e-6)
    return {
        "train_raw": x_train,
        "test_raw": x_test,
        "train": standardizer.transform(x_train).astype(np.float32),
        "test": standardizer.transform(x_test).astype(np.float32),
        "standardizer": standardizer,
        "centers": centers,
    }


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        if t.ndim == 1:
            t = t[:, None]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000) * torch.arange(half, device=t.device) / max(half - 1, 1)
        )
        args = t * freqs[None, :] * 2 * math.pi
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TimeConditionedMLP(nn.Module):
    def __init__(self, hidden_size=128, num_layers=3, time_dim=64):
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        layers = []
        in_dim = 2 + time_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_size))
            layers.append(nn.SiLU())
            in_dim = hidden_size
        layers.append(nn.Linear(hidden_size, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, self.time_embed(t)], dim=-1))


class ReplacementSampler:
    def __init__(self, x, batch_size, device):
        self.x = torch.as_tensor(x, dtype=torch.float32, device=device)
        self.batch_size = batch_size
        self.device = device

    def sample(self):
        idx = torch.randint(0, len(self.x), (self.batch_size,), device=self.device)
        return self.x[idx]


class DDPMSchedule:
    def __init__(self, T, device):
        self.T = T
        self.betas = torch.linspace(1e-4, 2e-2, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        prev = torch.cat([torch.ones(1, device=device), self.alpha_bars[:-1]])
        self.posterior_var = self.betas * (1.0 - prev) / (1.0 - self.alpha_bars)
        self.posterior_var = torch.clamp(self.posterior_var, min=1e-20)


def train_ddpm(x_train, args, device):
    model = TimeConditionedMLP(args.hidden_size, args.num_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sampler = ReplacementSampler(x_train, args.batch_size, device)
    schedule = DDPMSchedule(args.T, device)
    pbar = tqdm(range(args.training_steps), desc="ddpm", leave=False, disable=not os.isatty(2))
    losses = []

    for _ in pbar:
        x0 = sampler.sample()
        bsz = x0.shape[0]
        ti = torch.randint(0, args.T, (bsz,), device=device)
        eps = torch.randn_like(x0)
        a_bar = schedule.alpha_bars[ti][:, None]
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * eps
        t = (ti.float() + 1.0) / args.T
        pred = model(xt, t)
        loss = F.mse_loss(pred, eps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return model, float(np.mean(losses[-100:]))


@torch.no_grad()
def sample_ddpm(model, n, args, device):
    model.eval()
    schedule = DDPMSchedule(args.T, device)
    x = torch.randn(n, 2, device=device)
    for i in reversed(range(args.T)):
        ti = torch.full((n,), i, device=device, dtype=torch.long)
        t = (ti.float() + 1.0) / args.T
        eps = model(x, t)
        beta = schedule.betas[i]
        alpha = schedule.alphas[i]
        alpha_bar = schedule.alpha_bars[i]
        mean = (x - beta / torch.sqrt(1.0 - alpha_bar) * eps) / torch.sqrt(alpha)
        if i > 0:
            x = mean + torch.sqrt(schedule.posterior_var[i]) * torch.randn_like(x)
        else:
            x = mean
    return x.cpu().numpy()


def ot_pair(x0, x1):
    if not SCIPY_AVAILABLE:
        return x0, x1
    with torch.no_grad():
        cost = torch.cdist(x0, x1).detach().cpu().numpy()
        row, col = linear_sum_assignment(cost)
        row = torch.as_tensor(row, device=x0.device, dtype=torch.long)
        col = torch.as_tensor(col, device=x0.device, dtype=torch.long)
    return x0[row], x1[col]


def train_ot_cfm(x_train, args, device):
    if not SCIPY_AVAILABLE:
        warnings.warn("scipy is not available; OT-CFM falls back to random pairing CFM.")
    model = TimeConditionedMLP(args.hidden_size, args.num_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sampler = ReplacementSampler(x_train, args.batch_size, device)
    pbar = tqdm(range(args.training_steps), desc="ot_cfm", leave=False, disable=not os.isatty(2))
    losses = []

    for _ in pbar:
        x0 = sampler.sample()
        x1 = torch.randn_like(x0)
        x0, x1 = ot_pair(x0, x1)
        t = torch.rand(x0.shape[0], 1, device=device)
        xt = (1.0 - t) * x0 + t * x1
        target_v = x1 - x0
        pred_v = model(xt, t.squeeze(-1))
        loss = F.mse_loss(pred_v, target_v)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return model, float(np.mean(losses[-100:]))


@torch.no_grad()
def sample_ot_cfm(model, n, args, device):
    model.eval()
    x = torch.randn(n, 2, device=device)
    dt = 1.0 / args.ode_steps
    for i in reversed(range(args.ode_steps)):
        t_val = (i + 1) / args.ode_steps
        t = torch.full((n,), t_val, device=device)
        x = x - dt * model(x, t)
    return x.cpu().numpy()


def mmd_rbf(x, y, sigmas=(0.05, 0.1, 0.2, 0.5, 1.0, 2.0), max_points=3000):
    if len(x) > max_points:
        rng = np.random.default_rng(123)
        x = x[rng.choice(len(x), max_points, replace=False)]
    if len(y) > max_points:
        rng = np.random.default_rng(456)
        y = y[rng.choice(len(y), max_points, replace=False)]
    dxx = pairwise_distances(x, x, squared=True)
    dyy = pairwise_distances(y, y, squared=True)
    dxy = pairwise_distances(x, y, squared=True)
    val = 0.0
    for sigma in sigmas:
        gamma = 1.0 / (2.0 * sigma * sigma)
        val += np.exp(-gamma * dxx).mean()
        val += np.exp(-gamma * dyy).mean()
        val -= 2.0 * np.exp(-gamma * dxy).mean()
    return float(val / len(sigmas))


def coverage(test, gen):
    test_nn = NearestNeighbors(n_neighbors=6).fit(test)
    nn_dist = test_nn.kneighbors(test, return_distance=True)[0][:, 5]
    radius = 2.0 * np.median(nn_dist)
    gen_nn = NearestNeighbors(n_neighbors=1).fit(gen)
    d = gen_nn.kneighbors(test, return_distance=True)[0][:, 0]
    return float((d <= radius).mean())


def mode_coverage_eight_gaussians(gen, centers):
    d = pairwise_distances(gen, centers)
    nearest = d.argmin(axis=1)
    covered = set()
    for mode in range(len(centers)):
        if np.any((nearest == mode) & (d[:, mode] < 0.35)):
            covered.add(mode)
    return len(covered)


def plot_comparison(dataset, n_train, seed, train_raw, test_raw, ddpm_raw, cfm_raw, out_dir):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), sharex=True, sharey=True)
    panels = [
        ("training samples", train_raw, min(len(train_raw), 1200), 14, 0.85),
        ("test samples", test_raw, 2500, 3, 0.35),
        ("DDPM generated", ddpm_raw, 2500, 3, 0.35),
        ("OT-CFM generated", cfm_raw, 2500, 3, 0.35),
    ]
    for ax, (title, data, max_n, size, alpha) in zip(axes, panels):
        shown = data[:max_n]
        ax.scatter(shown[:, 0], shown[:, 1], s=size, alpha=alpha, linewidths=0)
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{dataset}, n_train={n_train}, seed={seed}")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{dataset}_n{n_train}_seed{seed}.png", dpi=180)
    plt.close(fig)


def update_csvs(results, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.csv"
    new_df = pd.DataFrame(results)
    if results_path.exists():
        old_df = pd.read_csv(results_path)
        df = pd.concat([old_df, new_df], ignore_index=True)
        keys = ["dataset", "n_train", "seed", "method"]
        df = df.drop_duplicates(subset=keys, keep="last")
    else:
        df = new_df
    for col in ["mmd", "coverage", "mode_coverage", "final_train_loss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values(["dataset", "n_train", "seed", "method"])
    df.to_csv(results_path, index=False)

    summary = (
        df.groupby(["dataset", "n_train", "method"])
        .agg(
            mmd_mean=("mmd", "mean"),
            mmd_std=("mmd", "std"),
            coverage_mean=("coverage", "mean"),
            coverage_std=("coverage", "std"),
            mode_coverage_mean=("mode_coverage", "mean"),
            mode_coverage_std=("mode_coverage", "std"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "summary.csv", index=False)


def run_one(dataset, n_train, seed, args, device):
    set_seed(seed)
    data = make_dataset(dataset, n_train, args.n_test, seed)
    print(f"\nRunning dataset={dataset}, n_train={n_train}, seed={seed}, device={device}")

    set_seed(seed)
    ddpm, ddpm_loss = train_ddpm(data["train"], args, device)
    set_seed(seed)
    cfm, cfm_loss = train_ot_cfm(data["train"], args, device)

    gen_n = args.n_test
    set_seed(seed + 50_000)
    ddpm_std = sample_ddpm(ddpm, gen_n, args, device)
    set_seed(seed + 50_000)
    cfm_std = sample_ot_cfm(cfm, gen_n, args, device)
    ddpm_raw = data["standardizer"].inverse(ddpm_std)
    cfm_raw = data["standardizer"].inverse(cfm_std)

    rows = []
    for method, samples, loss in (
        ("ddpm", ddpm_raw, ddpm_loss),
        ("ot_cfm", cfm_raw, cfm_loss),
    ):
        mode_cov = np.nan
        if dataset == "eight_gaussians":
            mode_cov = mode_coverage_eight_gaussians(samples, data["centers"])
        rows.append(
            {
                "dataset": dataset,
                "n_train": n_train,
                "seed": seed,
                "method": method,
                "mmd": mmd_rbf(data["test_raw"], samples),
                "coverage": coverage(data["test_raw"], samples),
                "mode_coverage": mode_cov,
                "final_train_loss": loss,
            }
        )

    plot_comparison(
        dataset,
        n_train,
        seed,
        data["train_raw"],
        data["test_raw"],
        ddpm_raw,
        cfm_raw,
        args.out_dir / "figures",
    )
    update_csvs(rows, args.out_dir)
    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, default="two_moons")
    parser.add_argument("--n_train", type=int, choices=N_TRAINS, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--training_steps", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--ode_steps", type=int, default=100)
    parser.add_argument("--n_test", type=int, default=10_000)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.quick:
        args.training_steps = 1000
    return args


def main():
    args = parse_args()
    args.out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not SCIPY_AVAILABLE:
        print("WARNING: scipy is not available; OT-CFM will use random pairing.")

    if args.all:
        jobs = [(d, n, s) for d in DATASETS for n in N_TRAINS for s in SEEDS]
    else:
        jobs = [(args.dataset, args.n_train, args.seed)]

    all_rows = []
    for dataset, n_train, seed in jobs:
        all_rows.extend(run_one(dataset, n_train, seed, args, device))

    print(f"\nWrote {args.out_dir / 'results.csv'}")
    print(f"Wrote {args.out_dir / 'summary.csv'}")
    print(f"Wrote figures to {args.out_dir / 'figures'}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
