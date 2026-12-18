"""Train both unconditional generators with explicit PyTorch optimization loops."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from models import (
    LATENT_DIM,
    VAE,
    Discriminator,
    Generator,
    initialize_dcgan,
    load_images,
)
from split_data import split_data

ROOT = Path(__file__).resolve().parent
BETA = 0.012


def vae_terms(model, images, noise=None):
    reconstructed, mu, logvar = model(images, noise)
    recon = F.mse_loss(reconstructed, images)
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
    return recon + BETA * kl, recon, kl


@torch.inference_mode()
def evaluate_vae(model, images, noise, batch_size):
    if not len(images) or noise.shape != (len(images), LATENT_DIM):
        raise ValueError("Expected one noise vector per image")
    model.eval()
    total = images.new_zeros(3)
    for x, eps in zip(images.split(batch_size), noise.split(batch_size), strict=True):
        total += len(x) * torch.stack(vae_terms(model, x, eps))
    return (total / len(images)).tolist()


def train_vae(model, optimizer, images):
    optimizer.zero_grad(set_to_none=True)
    loss, recon, kl = vae_terms(model, images)
    loss.backward()
    optimizer.step()
    return torch.stack((loss, recon, kl)).detach()


def train_gan(generator, discriminator, optim_g, optim_d, images, noise):
    fake = generator(noise)
    optim_d.zero_grad(set_to_none=True)
    jitter = 0.12
    real_logits = discriminator(images + jitter * torch.randn_like(images))
    fake_logits = discriminator(fake.detach() + jitter * torch.randn_like(fake))
    real_loss = F.binary_cross_entropy_with_logits(real_logits, torch.full_like(real_logits, 0.9))
    fake_loss = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
    d_loss = (real_loss + fake_loss) / 2
    d_loss.backward()
    optim_d.step()

    optim_g.zero_grad(set_to_none=True)
    discriminator.requires_grad_(False)
    logits = discriminator(fake + jitter * torch.randn_like(fake))
    g_loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
    g_loss.backward()
    optim_g.step()
    discriminator.train().requires_grad_(True)
    return torch.stack((g_loss, d_loss)).detach()


def save_candidate(model, name, epoch, fixed_z, artifacts, checkpoints, writer):
    model.eval()
    with torch.inference_mode():
        generated = model.decode(fixed_z) if name == "vae" else model(fixed_z)
        grid = make_grid(generated.cpu().add(1).div(2).clamp(0, 1), nrow=8, padding=1)
    writer.add_image("samples/fixed_noise", grid, epoch)
    filename = f"{name}_e{epoch:03d}"
    to_pil_image(grid).save(artifacts / "grids" / f"{filename}.png")
    tmp = checkpoints / f"{filename}.tmp"
    torch.save(model.state_dict(), tmp)
    tmp.replace(checkpoints / f"{filename}.pt")


def fit(name, datasets, args):
    seed = args.seed
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = datasets["train"].device
    artifacts = args.artifacts
    fixed_rng = torch.Generator().manual_seed(seed + 11)
    fixed_z = torch.randn(64, LATENT_DIM, generator=fixed_rng).to(device)
    model = (VAE() if name == "vae" else Generator()).to(device, memory_format=torch.channels_last)
    if name == "vae":
        optim = torch.optim.Adam(model.parameters(), lr=0.001)
        eval_noise = torch.randn(len(datasets["val"]), LATENT_DIM, generator=fixed_rng).to(device)
        keys = [f"{split}_{metric}" for split in ("train", "val")
                for metric in ("loss", "recon", "kl")]
    else:
        model.apply(initialize_dcgan)
        disc = Discriminator().to(device, memory_format=torch.channels_last).apply(initialize_dcgan)
        optim = torch.optim.Adam(model.parameters(), lr=0.0003, betas=(0.5, 0.999))
        optim_d = torch.optim.Adam(disc.parameters(), lr=0.0001, betas=(0.5, 0.999))
        keys = ["g_loss", "d_loss"]

    train = datasets["train"]
    order_rng = torch.Generator().manual_seed(seed + 29)
    best_val, stale = float("inf"), 0
    run_directory = artifacts / "tensorboard" / name / uuid4().hex[:12]
    with SummaryWriter(str(run_directory)) as writer, \
            (artifacts / f"{name}.csv").open("w", newline="") as file:
        csvlog = csv.DictWriter(file, ["epoch", *keys, "seconds"])
        csvlog.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            sampler = torch.randperm(len(train), generator=order_rng)
            total = train.new_zeros(3 if name == "vae" else 2)
            tic = time.perf_counter()
            for indexes in sampler.split(args.batch_size):
                x = train.index_select(0, indexes.to(device)).contiguous(memory_format=torch.channels_last)
                if name == "vae":
                    step = train_vae(model, optim, x)
                else:
                    noise = torch.randn(len(x), LATENT_DIM, device=device)
                    step = train_gan(model, disc, optim, optim_d, x, noise)
                total += step * len(x)
            values = (total / len(train)).tolist()
            seconds = time.perf_counter() - tic
            if name == "vae":
                values.extend(evaluate_vae(model, datasets["val"], eval_noise, args.batch_size))
            metrics = dict(zip(keys, values, strict=True))
            if not all(np.isfinite(v) for v in values):
                raise FloatingPointError(f"Nonfinite {name} metric in epoch {epoch}")
            if name == "vae":
                if metrics["val_loss"] < best_val - 0.0001:
                    best_val, stale = metrics["val_loss"], 0
                else:
                    stale += 1
            should_stop = name == "vae" and stale >= args.patience
            csvlog.writerow(dict(epoch=epoch, **metrics, seconds=seconds))
            file.flush()
            for key, value in metrics.items():
                writer.add_scalar(key, value, epoch)
            writer.add_scalar("timing/train_seconds", seconds, epoch)
            if epoch == 1 or epoch % args.interval == 0 or should_stop or epoch == args.epochs:
                save_candidate(model, name, epoch, fixed_z, artifacts, args.checkpoints, writer)
                writer.flush()
                print(f"{name} epoch {epoch}: {metrics}, train {seconds:.2f} s", flush=True)
            if should_stop:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["both", "vae", "gan"], default="both")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, help="Override the model-specific maximum epoch count")
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--interval", type=int, help="Override the model-specific checkpoint interval")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / ".training/checkpoints")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    for key in ("epochs", "interval", "batch_size", "threads", "patience"):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    (args.artifacts / "grids").mkdir(parents=True, exist_ok=True)
    if not (ROOT / "data/split.csv").exists():
        split_data(ROOT)
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    splits = {"train"} if args.model == "gan" else {"train", "val"}
    rows, x = load_images(ROOT, splits=splits)
    datasets = {s: x[[i for i, r in enumerate(rows) if r["split"] == s]].to(
        device, memory_format=torch.channels_last) for s in splits}
    names = ("vae", "gan") if args.model == "both" else (args.model,)
    for name in names:
        if any(args.checkpoints.glob(f"{name}_e*.pt")):
            parser.error(f"Existing {name} candidates in {args.checkpoints}. Choose a fresh --checkpoints directory.")
    for name in names:
        run = argparse.Namespace(**vars(args))
        if run.epochs is None:
            run.epochs = 180 if name == "vae" else 100
        if run.interval is None:
            run.interval = 15 if name == "vae" else 10
        settings = {k: v for k, v in vars(run).items() if k not in ("checkpoints", "artifacts")}
        settings.update(model=name, device=device, torch_version=str(torch.__version__), beta=BETA)
        (run.artifacts / f"{name}_config.json").write_text(json.dumps(settings, indent=2))
        fit(name, datasets, run)


if __name__ == "__main__":
    main()
