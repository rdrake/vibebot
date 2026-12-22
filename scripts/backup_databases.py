#!/usr/bin/env python3
"""Back up every SQLite database under a data directory, while the bot runs.

Each run writes one compressed archive, ``vibebot-YYYY-MM-DD.tar.gz``, and
then deletes all but the ``--keep`` newest. A second run on the same day
replaces that day's archive.

Two things keep it from filling the disk: ``--keep`` caps the number of
archives, and a run that could leave less than ``--min-free-mb`` free stops
before it writes anything. A run that fails leaves the older archives alone
and exits 1.

Standard library only, so the file can be copied to a server by itself::

    python3 backup_databases.py /srv/vibebot/config/data /srv/vibebot/backups
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import tarfile
import tempfile
from contextlib import closing
from datetime import date
from pathlib import Path

ARCHIVES = "vibebot-????-??-??.tar.gz"
# In the destination, so the finished archive can be renamed into place.
WORK_PREFIX = ".partial-"
MB = 1024 * 1024


class BackupError(Exception):
    """Nothing was backed up, for the reason given."""


def find_databases(data: Path) -> list[Path]:
    """The SQLite files under ``data``. Some Limnoria plugins use ``.db`` for
    formats of their own, so the header decides."""
    found = []
    for path in sorted(data.rglob("*.db")):
        with path.open("rb") as file:
            if file.read(16) == b"SQLite format 3\x00":
                found.append(path)
    return found


def size_with_wal(database: Path) -> int:
    wal = database.with_name(database.name + "-wal")
    return database.stat().st_size + (wal.stat().st_size if wal.exists() else 0)


def copy_database(source: Path, target: Path) -> None:
    """Copy one database with SQLite's online backup, and check the copy."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as live,
        closing(sqlite3.connect(target)) as copy,
    ):
        live.backup(copy)
        result = copy.execute("PRAGMA quick_check").fetchone()[0]
    if result != "ok":
        raise BackupError(f"the copy of {source} is damaged: {result}")


def back_up(data: Path, dest: Path, *, keep: int, min_free: int, today: date) -> Path:
    """Write today's archive, delete the oldest ones, and return the new one."""
    # A run that was killed leaves its working copies behind.
    for leftover in dest.glob(f"{WORK_PREFIX}*"):
        shutil.rmtree(leftover)

    databases = find_databases(data)
    if not databases:
        raise BackupError(f"no SQLite databases under {data}")

    # The copies and the archive exist side by side until the run ends.
    needed = 2 * sum(size_with_wal(database) for database in databases)
    free = shutil.disk_usage(dest).free
    if free - needed < min_free:
        raise BackupError(
            f"{free // MB} MB free, and the backup needs up to {needed // MB} MB "
            f"while leaving {min_free // MB} MB"
        )

    archive = dest / f"vibebot-{today.isoformat()}.tar.gz"
    with tempfile.TemporaryDirectory(dir=dest, prefix=WORK_PREFIX) as work:
        copies = Path(work, "data")
        for database in databases:
            copy_database(database, copies / database.relative_to(data))
        unfinished = Path(work, archive.name)
        with tarfile.open(unfinished, "w:gz") as tar:
            tar.add(copies, arcname="data")
        unfinished.replace(archive)

    for old in sorted(dest.glob(ARCHIVES))[:-keep]:
        old.unlink()
    return archive


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("data", type=Path, help="the bot's data directory")
    parser.add_argument("dest", type=Path, help="where the archives go; it must exist")
    parser.add_argument("--keep", type=positive, default=14, help="archives to keep (default: 14)")
    parser.add_argument(
        "--min-free-mb",
        type=positive,
        default=2048,
        help="free space the backup must leave (default: 2048)",
    )
    args = parser.parse_args(argv)

    # The databases hold private conversations.
    os.umask(0o077)
    try:
        archive = back_up(
            args.data,
            args.dest,
            keep=args.keep,
            min_free=args.min_free_mb * MB,
            today=date.today(),
        )
    except (BackupError, OSError, sqlite3.Error) as exc:  # fmt: skip
        print(f"Backup failed: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {archive} ({archive.stat().st_size / MB:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
