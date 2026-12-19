import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

FILES = ("vae.pt", "gan.pt", "evaluation.json")
BACKUP = ".evaluation-backup"
INTERRUPTED = "Publication in progress or interrupted. If no writer is running, use --recover."


@contextmanager
def saved_snapshot(artifacts: Path):
    journal = artifacts / BACKUP
    report = artifacts / "evaluation.json"
    if journal.exists():
        raise RuntimeError(INTERRUPTED)
    with tempfile.TemporaryDirectory() as temporary:
        snapshot = Path(temporary)
        with report.open("rb") as source:
            (snapshot / report.name).write_bytes(source.read())
            for name in FILES[:-1]:
                shutil.copyfile(artifacts / name, snapshot / name)
            if journal.exists() or not os.path.samestat(os.fstat(source.fileno()), report.stat()):
                raise RuntimeError("The published models changed while reading them. Retry.")
        yield snapshot


def _finish(journal: Path) -> None:
    with tempfile.TemporaryDirectory(dir=journal.parent, prefix=".evaluation-done-") as work:
        journal.rename(Path(work) / "complete")


def recover(artifacts: Path) -> None:
    journal = artifacts / BACKUP
    if not journal.is_dir() or journal.is_symlink():
        raise RuntimeError("No interrupted publication to recover")
    manifest = journal / "previous.json"
    stage = journal / "staged"
    names = {p.name for p in journal.iterdir() if p != stage}
    allowed = {*FILES, manifest.name}
    if not names.issubset(allowed) or stage.is_symlink():
        raise RuntimeError("Unexpected files in the recovery directory")
    if stage.exists() and any(p.name not in allowed or p.is_symlink() for p in stage.iterdir()):
        raise RuntimeError("Unexpected files in the staging directory")
    if manifest.is_file():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if sorted(names - {manifest.name}) != previous:
            raise RuntimeError("Incomplete backup. Previous files were not restored.")
        for name in previous:
            shutil.copyfile(journal / name, stage / name)
        for name in FILES:
            if name in previous:
                (stage / name).replace(artifacts / name)
            else:
                (artifacts / name).unlink(missing_ok=True)
    _finish(journal)


def publish(artifacts: Path, selected: dict[str, Path], results: dict) -> None:
    report = json.dumps(results, indent=2, allow_nan=False) + "\n"
    journal = artifacts / BACKUP
    try:
        journal.mkdir(parents=True)
    except FileExistsError as error:
        raise RuntimeError(INTERRUPTED) from error
    try:
        stage = journal / "staged"
        stage.mkdir()
        for kind in ("vae", "gan"):
            shutil.copyfile(selected[kind], stage / f"{kind}.pt")
        (stage / "evaluation.json").write_text(report, encoding="utf-8")
        previous = sorted(name for name in FILES if (artifacts / name).exists())
        for name in previous:
            shutil.copyfile(artifacts / name, journal / name)
        manifest = stage / "previous.json"
        manifest.write_text(json.dumps(previous), encoding="utf-8")
        manifest.rename(journal / manifest.name)
        for name in FILES:
            (stage / name).replace(artifacts / name)
        _finish(journal)
    except BaseException:
        if journal.exists():
            recover(artifacts)
        raise
