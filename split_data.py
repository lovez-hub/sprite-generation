"""Create deterministic, class-stratified partitions with no shared sprite groups."""
import csv
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def split_data(root):
    with (root / "data/manifest.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    labels, groups = ([r[key] for r in rows] for key in ("label", "group"))
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=2026)
    names = np.full(len(rows), "train", dtype=object)
    folds = splitter.split(np.zeros(len(rows)), labels, groups)
    for name in ("test", "val"):
        _, ix = next(folds)
        names[ix] = name
    with (root / "data/split.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=[*rows[0], "split"])
        writer.writeheader()
        writer.writerows(dict(row, split=name) for row, name in zip(rows, names))
    print(dict(zip(*np.unique(names, return_counts=True))))


if __name__ == "__main__":
    split_data(Path(__file__).resolve().parent)
