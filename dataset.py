import csv
import re
from pathlib import Path, PurePosixPath

FIELDS = ('path', 'group', 'label', 'source', 'sha256')
SPLITS = frozenset({'train', 'val', 'test'})


def image_path(root: Path, relative: str) -> Path:
    path = PurePosixPath(relative)
    images = root.resolve() / 'data' / 'images'
    if (path.parts[:2] != ('data', 'images') or '..' in path.parts or '\\' in relative
            or path.suffix.lower() != '.png' or path.as_posix() != relative):
        raise ValueError(f'Invalid image path: {relative}')
    target = (root / path).resolve()
    if not target.is_relative_to(images):
        raise ValueError(f'Image path outside the dataset: {relative}')
    return target


def read_table(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f'Unexpected columns in {path.name}')
        rows = list(reader)
    if not rows or any(None in row or not all(row.values()) for row in rows):
        raise ValueError(f'Missing data in {path.name}')
    return rows


def read_manifest(root: Path) -> list[dict[str, str]]:
    rows = read_table(root / 'data/manifest.csv', FIELDS)
    paths, hashes = set(), set()
    for row in rows:
        path = image_path(root, row['path'])
        digest = row['sha256']
        if path in paths or digest in hashes:
            raise ValueError(f"Duplicate path or pixel checksum: {row['path']}")
        if not re.fullmatch('[a-f0-9]{64}', digest) or row['label'] not in {'item', 'monster'}:
            raise ValueError(f"Invalid manifest entry: {row['path']}")
        paths.add(path)
        hashes.add(digest)
    return rows


def validate_split(rows: list[dict[str, str]], manifest: list[dict[str, str]]) -> None:
    indexed = {row['path']: row for row in manifest}
    groups = {}
    for row in rows:
        split = row['split']
        if split not in SPLITS:
            raise ValueError(f'Unknown split: {split}')
        if indexed.pop(row['path'], None) != {key: row[key] for key in FIELDS}:
            raise ValueError(f"Split does not match manifest: {row['path']}")
        if groups.setdefault(row['group'], split) != split:
            raise ValueError(f"Sprite group found in multiple splits: {row['group']}")
    if indexed:
        raise ValueError('Split omits rows from the manifest')
    if set(groups.values()) != SPLITS:
        raise ValueError('Every split must contain at least one group')


def read_split(root: Path) -> list[dict[str, str]]:
    manifest = read_manifest(root)
    rows = read_table(root / 'data/split.csv', (*FIELDS, 'split'))
    validate_split(rows, manifest)
    return rows
