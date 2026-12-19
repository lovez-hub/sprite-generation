"""Select checkpoints on validation FID-64 and report held-out generation metrics."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image.fid import FrechetInceptionDistance

from model_bundle import publish, recover, saved_snapshot
from models import LATENT_DIM, VAE, Generator, load_images

ROOT = Path(__file__).resolve().parent


def images_for_split(rows, images, split):
    indices = [i for i, row in enumerate(rows) if row["split"] == split]
    if len(indices) < 2:
        raise ValueError(f"{split} requires at least two images")
    return images[indices]


def uint8_rgb(images):
    if not torch.isfinite(images).all():
        raise ValueError("Images must contain only finite pixel values")
    return images.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)


def prepare_fid(real, dimensions, weights):
    metric = FrechetInceptionDistance(
        feature=dimensions, reset_real_features=False,
        feature_extractor_weights_path=str(weights) if weights else None,
    )
    for batch in real.split(16):
        metric.update(uint8_rgb(batch), real=True)
    return metric


def score(metric, fake):
    metric.reset()
    for batch in fake.split(16):
        metric.update(uint8_rgb(batch), real=False)
    return float(metric.compute())


def noise(count, seed):
    return torch.randn(count, LATENT_DIM, generator=torch.Generator().manual_seed(seed))


def generate(model, kind, z):
    return torch.cat([model.decode(batch) if kind == "vae" else model(batch)
                      for batch in z.split(32)])


def load_model(kind, file):
    model = VAE() if kind == "vae" else Generator()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model.eval()


def candidates(options: argparse.Namespace) -> dict[str, list[tuple[int, Path]]]:
    models = {}
    if options.saved:
        summary = json.loads((options.artifacts / "evaluation.json").read_text())
    for kind in ("vae", "gan"):
        if options.saved:
            files = [(summary["models"][kind]["epoch"], options.artifacts / f"{kind}.pt")]
        else:
            files = sorted((int(file.stem.split("_e")[-1]), file)
                           for file in options.checkpoints.glob(f"{kind}_e*.pt"))
        if not files or any(not path.is_file() for _, path in files):
            raise FileNotFoundError(f"No {kind} checkpoints available")
        models[kind] = files
    return models


def evaluate(options: argparse.Namespace) -> dict:
    if options.threads < 1:
        raise ValueError("threads must be positive")
    if options.saved:
        with saved_snapshot(options.artifacts) as snapshot:
            return _evaluate(argparse.Namespace(**(vars(options) | {"artifacts": snapshot})))
    return _evaluate(options)


@torch.inference_mode()
def _evaluate(options: argparse.Namespace) -> dict:
    files = candidates(options)
    torch.set_num_threads(options.threads)
    rows, images = load_images(ROOT, splits={"val", "test"})
    validation = images_for_split(rows, images, "val")
    test = images_for_split(rows, images, "test")
    validation_fid = prepare_fid(validation, 64, options.weights)
    z = noise(len(validation), 806)
    results = {"n_val": len(validation), "n_test": len(test), "selection": [], "models": {}}
    selected = {}
    tracker = nullcontext() if options.saved else SummaryWriter(str(options.artifacts / "tensorboard/evaluation"))
    with tracker as writer:
        for kind, entries in files.items():
            scores = []
            for epoch, file in entries:
                model = load_model(kind, file)
                fid = score(validation_fid, generate(model, kind, z))
                if not torch.isfinite(torch.tensor(fid)):
                    raise ValueError(f"Nonfinite FID for {file}")
                scores.append((fid, epoch, file))
                results["selection"].append({"model": kind, "epoch": epoch, "val_fid64": fid})
                if writer:
                    writer.add_scalar(f"{kind}/val_fid64", fid, epoch)
                print(f"{kind} epoch {epoch} val FID-64 {fid:.4f}", flush=True)
            fid, epoch, file = min(scores)
            selected[kind] = file
            results["models"][kind] = {"epoch": epoch, "val_fid64": fid}
        z_test = noise(len(test), 1093)
        samples = {}
        for kind, values in results["models"].items():
            model = load_model(kind, selected[kind])
            samples[kind] = generate(model, kind, z_test)
            if kind == "vae":
                recon = torch.cat([model.decode(model.encode(batch)[0]) for batch in test.split(32)])
                values["test_reconstruction_mse"] = (recon - test).square().mean().item()
        for dimensions in (64, 2048):
            test_fid = prepare_fid(test, dimensions, options.weights)
            for kind, samples_for_model in samples.items():
                fid = score(test_fid, samples_for_model)
                if not torch.isfinite(torch.tensor(fid)):
                    raise ValueError(f"Nonfinite test FID-{dimensions} for {kind}")
                results["models"][kind][f"test_fid{dimensions}"] = fid
                if writer:
                    writer.add_scalar(f"{kind}/test_fid{dimensions}", fid, results["models"][kind]["epoch"])
                print(f"{kind} test FID-{dimensions} {fid:.4f}", flush=True)
    if options.saved:
        print(json.dumps(results["models"], indent=2, allow_nan=False))
    else:
        publish(options.artifacts, selected, results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / ".training/checkpoints")
    parser.add_argument("--weights", type=Path, help="Local torch-fidelity Inception weights")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--saved", action="store_true", help="Re-evaluate saved models without writing results")
    mode.add_argument("--recover", action="store_true", help="Restore the last bundle after an interrupted publication")
    args = parser.parse_args()
    if args.recover:
        recover(args.artifacts)
    else:
        evaluate(args)
