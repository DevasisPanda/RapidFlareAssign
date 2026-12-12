"""Publish complete, immutable catalog revisions for local readers."""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


def digest(path: Path) -> str:
    if path.suffix == ".json":
        # Git can convert text line endings on checkout.
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_exports(database: Path, workbook: Path, catalog: Path) -> None:
    """The database, published last, commits the identity of both companion files."""
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE catalog_exports (kind TEXT PRIMARY KEY, sha256 TEXT NOT NULL)")
        db.executemany("INSERT INTO catalog_exports VALUES (?, ?)",
                       [("xlsx", digest(workbook)), ("json", digest(catalog))])


def verify_exports(database: Path, workbook: Path, catalog: Path) -> None:
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        expected = dict(db.execute("SELECT kind, sha256 FROM catalog_exports"))
    if expected != {"xlsx": digest(workbook), "json": digest(catalog)}:
        raise ValueError("Catalog files come from different builds. Rebuild the catalog.")


def pin_catalog(database: Path, workbook: Path, catalog: Path, root: Path) -> Path:
    """Resolve the active database once. A request keeps this path even during a rescan."""
    revision = digest(database)
    folder = root / revision
    pinned = folder / database.name
    if not pinned.exists():
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as scratch:
            stage = Path(scratch) / "revision"
            stage.mkdir()
            for source in (database, workbook, catalog):
                shutil.copyfile(source, stage / source.name)
            if digest(stage / database.name) != revision:
                raise ValueError("Catalog changed during snapshot creation. Retry the operation.")
            verify_exports(stage / database.name, stage / workbook.name, stage / catalog.name)
            try:
                stage.rename(folder)
            except FileExistsError:
                # Another reader may just have published the same immutable contents.
                if not pinned.is_file():
                    raise
    if digest(pinned) != revision:
        raise ValueError("Unexpected changes to the pinned catalog database.")
    verify_exports(pinned, folder / workbook.name, folder / catalog.name)
    return pinned
