"""The nightly database backup, ``scripts/backup_databases.py``."""

from __future__ import annotations

import importlib.util
import sqlite3
import tarfile
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "scripts" / "backup_databases.py"
TODAY = date(2026, 12, 22)


@pytest.fixture(scope="module")
def backup():
    spec = importlib.util.spec_from_file_location("backup_databases", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def data(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    (data / "verse").mkdir(parents=True)
    for name in ("LLM.db", "verse/#afternet.db"):
        with closing(sqlite3.connect(data / name)) as db:
            db.execute("CREATE TABLE notes (text TEXT)")
            db.execute("INSERT INTO notes VALUES (?)", (name,))
            db.commit()
    return data


@pytest.fixture
def dest(tmp_path: Path) -> Path:
    dest = tmp_path / "backups"
    dest.mkdir()
    return dest


def restore(archive: Path, into: Path) -> dict[str, list[str]]:
    """Unpack an archive and read every database in it."""
    with tarfile.open(archive) as tar:
        tar.extractall(into, filter="data")
    root = into / "data"
    notes = {}
    for path in root.rglob("*.db"):
        with closing(sqlite3.connect(path)) as db:
            rows = db.execute("SELECT text FROM notes ORDER BY rowid").fetchall()
        notes[path.relative_to(root).as_posix()] = [text for (text,) in rows]
    return notes


def old_archives(dest: Path, *days: int) -> None:
    for day in days:
        (dest / f"vibebot-2026-12-{day:02}.tar.gz").write_text("old")


def test_it_includes_writes_still_in_the_wal_of_an_open_database(backup, data, dest, tmp_path):
    with closing(sqlite3.connect(data / "LLM.db")) as bot:
        bot.execute("PRAGMA journal_mode=WAL")
        bot.execute("INSERT INTO notes VALUES ('just now')")
        bot.commit()
        assert (data / "LLM.db-wal").stat().st_size > 0

        archive = backup.back_up(data, dest, keep=7, min_free=0, today=TODAY)

    assert restore(archive, tmp_path / "restored") == {
        "LLM.db": ["LLM.db", "just now"],
        "verse/#afternet.db": ["verse/#afternet.db"],
    }


def test_only_the_newest_archives_and_unrelated_files_stay(backup, data, dest):
    old_archives(dest, 18, 19, 20, 21)
    (dest / "LLM.db.bak").write_text("someone's own copy")

    backup.back_up(data, dest, keep=3, min_free=0, today=TODAY)

    assert sorted(path.name for path in dest.iterdir()) == [
        "LLM.db.bak",
        "vibebot-2026-12-20.tar.gz",
        "vibebot-2026-12-21.tar.gz",
        "vibebot-2026-12-22.tar.gz",
    ]


@pytest.mark.parametrize(("spare", "runs"), [(0, True), (-1, False)])
def test_it_writes_nothing_when_the_disk_would_get_too_full(
    backup, data, dest, mocker, spare, runs
):
    """The copies and the archive can each be as big as the databases."""
    old_archives(dest, 21)
    needed = 2 * sum(path.stat().st_size for path in data.rglob("*.db"))
    mocker.patch.object(backup.shutil, "disk_usage").return_value.free = 5000 + needed + spare

    if runs:
        backup.back_up(data, dest, keep=1, min_free=5000, today=TODAY)
        assert [path.name for path in dest.iterdir()] == ["vibebot-2026-12-22.tar.gz"]
    else:
        with pytest.raises(backup.BackupError, match="free"):
            backup.back_up(data, dest, keep=1, min_free=5000, today=TODAY)
        assert [path.name for path in dest.iterdir()] == ["vibebot-2026-12-21.tar.gz"]


def test_a_damaged_database_fails_the_run_and_keeps_the_old_archives(backup, data, dest, capsys):
    old_archives(dest, 20, 21)
    size = (data / "LLM.db").stat().st_size
    with (data / "LLM.db").open("r+b") as file:
        file.seek(100)
        file.write(b"\xff" * (size - 100))

    assert backup.main([str(data), str(dest), "--keep", "1", "--min-free-mb", "1"]) == 1

    assert "Backup failed" in capsys.readouterr().err
    assert sorted(path.name for path in dest.iterdir()) == [
        "vibebot-2026-12-20.tar.gz",
        "vibebot-2026-12-21.tar.gz",
    ]


def test_copies_left_by_a_killed_run_are_removed(backup, data, dest):
    stale = dest / ".partial-abc" / "data"
    stale.mkdir(parents=True)
    (stale / "LLM.db").write_text("half")

    backup.back_up(data, dest, keep=7, min_free=0, today=TODAY)

    assert [path.name for path in dest.iterdir()] == ["vibebot-2026-12-22.tar.gz"]


def test_a_db_file_that_is_not_sqlite_is_skipped(backup, data, dest, tmp_path):
    (data / "Quotes.db").write_text("1:a flat file")

    archive = backup.back_up(data, dest, keep=7, min_free=0, today=TODAY)

    assert "Quotes.db" not in restore(archive, tmp_path / "restored")


def test_an_empty_data_directory_is_an_error(backup, dest, tmp_path):
    """A wrong path must not quietly age out the good archives."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(backup.BackupError, match="no SQLite databases"):
        backup.back_up(empty, dest, keep=7, min_free=0, today=TODAY)


def test_the_archive_is_private(backup, data, dest):
    """It holds conversations."""
    assert backup.main([str(data), str(dest), "--min-free-mb", "1"]) == 0
    (archive,) = dest.iterdir()
    assert archive.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("keep", ["0", "-1"])
def test_it_never_keeps_fewer_than_one(backup, data, dest, keep):
    with pytest.raises(SystemExit):
        backup.main([str(data), str(dest), "--keep", keep])
