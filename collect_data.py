"""Rebuild the curated 32 px DCSS sprite set from the public CC0 export."""
import argparse
import csv
import hashlib
import io
import re
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from PIL import Image

COMMIT = "a6ea1655db5c044829d9eea19a232fa6fcac87b0"
URL = f"https://codeload.github.com/crawl/tiles/zip/{COMMIT}"
ROOT = Path(__file__).resolve().parent
RELEASE = "releases/Nov-2015"
CLASSES = {"mon": "monster", "item": "item"}
VARIANTS = set(("red green blue yellow black white grey gray cyan magenta gold golden "
                "silver copper pink purple orange brown dark light metallic metal "
                "north south west east left right shell").split())


def family_key(path):
    parts = re.sub(r"\d+", "", path.stem.lower()).split("_")
    stem = "_".join(p for p in parts if p and p not in VARIANTS)
    return str(path.parent / (stem or path.stem))


def group_variants(rows):
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in (("name", row["family"]), ("shape", row["mask"])):
            j = seen.setdefault(key, i)
            parents[root(i)] = root(j)
    for i, row in enumerate(rows):
        row["group"] = rows[root(i)]["source"]


def collect(archive, dest):
    rows = []
    hashes = set()
    with zipfile.ZipFile(archive) as source:
        if source.comment.decode() != COMMIT:
            raise ValueError("Unexpected source revision")
        archive_root = source.namelist()[0].split("/")[0]
        prefix = f"{archive_root}/{RELEASE}/"
        for name in sorted(source.namelist()):
            if not name.startswith(prefix) or not name.lower().endswith(".png"):
                continue
            tile = PurePosixPath(name[len(prefix):])
            if tile.parts[0] not in CLASSES:
                continue
            original = Image.open(io.BytesIO(source.read(name))).convert("RGBA")
            box = original.getchannel("A").getbbox()
            if box is None:
                continue
            sprite = original.crop(box)
            scale = 28 / max(sprite.size)
            size = tuple(max(1, round(d * scale)) for d in sprite.size)
            sprite = sprite.resize(size, Image.Resampling.NEAREST)
            xy = tuple((32 - d) // 2 for d in size)
            canvas = Image.new("RGB", (32, 32))
            canvas.paste(sprite, xy, sprite.getchannel("A"))
            digest = hashlib.sha256(canvas.tobytes()).hexdigest()
            if digest in hashes or canvas.getbbox() is None:
                continue
            hashes.add(digest)
            mask = Image.new("L", (32, 32))
            mask.paste(sprite.getchannel("A"), xy)
            path = Path("data/images") / tile
            (dest / path).parent.mkdir(parents=True, exist_ok=True)
            canvas.save(dest / path)
            rows.append(dict(path=path.as_posix(), source=tile.as_posix(),
                             label=CLASSES[tile.parts[0]], family=family_key(tile),
                             mask=hashlib.sha256(mask.tobytes()).hexdigest(), sha256=digest))
        (dest / "data/ARTISTS.md").write_bytes(source.read(f"{archive_root}/ARTISTS.md"))
    group_variants(rows)
    with (dest / "data/manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["path", "group", "label", "source", "sha256"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} unique sprites, {len(set(r['group'] for r in rows))} groups")
    print(dict(Counter(r["label"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local copy of the upstream commit ZIP")
    parser.add_argument("--dest", type=Path, default=ROOT)
    options = parser.parse_args()
    if options.archive:
        collect(options.archive, options.dest)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "crawl.zip"
            urllib.request.urlretrieve(URL, archive)
            collect(archive, options.dest)
