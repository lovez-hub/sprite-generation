"""Create deterministic, class-stratified partitions with no shared sprite groups."""
import csv
import tempfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from dataset import FIELDS, read_manifest, validate_split


def split_data(root: Path) -> None:
    rows = read_manifest(root)
    labels, groups = ([r[key] for r in rows] for key in ("label", "group"))
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=2026)
    names = np.full(len(rows), "train", dtype=object)
    folds = splitter.split(np.zeros(len(rows)), labels, groups)
    for name in ("test", "val"):
        _, ix = next(folds)
        names[ix] = name
    split = [{**row, "split": name} for row, name in zip(rows, names, strict=True)]
    validate_split(split, rows)
    target = root / "data/split.csv"
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        pending = Path(temp) / target.name
        with pending.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=[*FIELDS, "split"])
            writer.writeheader()
            writer.writerows(split)
        pending.replace(target)
    print({name: int((names == name).sum()) for name in sorted(set(names))})


if __name__ == "__main__":
    split_data(Path(__file__).resolve().parent)
