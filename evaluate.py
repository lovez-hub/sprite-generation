"""Select checkpoints on validation FID-64 and report held-out generation metrics."""
import argparse
import json
import shutil
from pathlib import Path

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torch.utils.tensorboard import SummaryWriter

from models import Generator, LATENT_DIM, VAE, load_images

ROOT = Path(__file__).resolve().parent


def images_for_split(rows, images, split):
    indices = [i for i, row in enumerate(rows) if row["split"] == split]
    if len(indices) < 2:
        raise ValueError(f"{split} requires at least two images")
    return images[indices]


def uint8_rgb(images):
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


@torch.inference_mode()
def evaluate(options):
    torch.set_num_threads(options.threads)
    rows, images = load_images(ROOT)
    validation = images_for_split(rows, images, "val")
    test = images_for_split(rows, images, "test")
    validation_fid = prepare_fid(validation, 64, options.weights)
    z = noise(len(validation), 806)
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    results = dict(n_val=len(validation), n_test=len(test), selection=[], models={})
    with SummaryWriter(str(artifacts / "tensorboard/evaluation")) as writer:
        for kind in ("vae", "gan"):
            candidates = sorted(options.checkpoints.glob(f"{kind}_e*.pt"))
            if not candidates:
                raise FileNotFoundError(f"No {kind} checkpoints in {options.checkpoints}")
            best = None
            for file in candidates:
                epoch = int(file.stem.split("_e")[-1])
                model = load_model(kind, file)
                fid = score(validation_fid, generate(model, kind, z))
                if not torch.isfinite(torch.tensor(fid)):
                    raise ValueError(f"Nonfinite FID for {file}")
                results["selection"].append(dict(model=kind, epoch=epoch, val_fid64=fid))
                writer.add_scalar(f"{kind}/val_fid64", fid, epoch)
                print(f"{kind} epoch {epoch} val FID-64 {fid:.4f}", flush=True)
                if best is None or fid < best[0]:
                    best = (fid, epoch, file)
            fid, epoch, file = best
            shutil.copyfile(file, artifacts / f"{kind}.pt")
            results["models"][kind] = dict(epoch=epoch, val_fid64=fid)
        z_test = noise(len(test), 1093)
        samples = {}
        for kind, values in results["models"].items():
            model = load_model(kind, artifacts / f"{kind}.pt")
            samples[kind] = generate(model, kind, z_test)
            if kind == "vae":
                recon = torch.cat([model.decode(model.encode(batch)[0]) for batch in test.split(32)])
                values["test_reconstruction_mse"] = (recon - test).square().mean().item()
        for dimensions in (64, 2048):
            test_fid = prepare_fid(test, dimensions, options.weights)
            for kind, samples_for_model in samples.items():
                fid = score(test_fid, samples_for_model)
                results["models"][kind][f"test_fid{dimensions}"] = fid
                writer.add_scalar(f"{kind}/test_fid{dimensions}", fid, results["models"][kind]["epoch"])
                print(f"{kind} test FID-{dimensions} {fid:.4f}", flush=True)
    (artifacts / "evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / ".training/checkpoints")
    parser.add_argument("--weights", type=Path, help="Local torch-fidelity Inception weights")
    parser.add_argument("--threads", type=int, default=4)
    evaluate(parser.parse_args())
