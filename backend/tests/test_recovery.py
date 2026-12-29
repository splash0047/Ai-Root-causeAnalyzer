import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from app.recovery import Snapshots, StorageUnavailable


@pytest.fixture
def storage(tmp_path):
    db = tmp_path / "local.db"
    with closing(sqlite3.connect(db)) as c:
        c.execute("CREATE TABLE queue (payload TEXT)")
        c.execute("INSERT INTO queue VALUES ('do not expose this incident')")
        c.commit()
    return Snapshots(tmp_path, db, "k" * 32)


def test_initialized_deployment_rejects_unexpected_blank_volume(storage):
    with pytest.raises(StorageUnavailable):
        storage.restore(require_existing=True)
    assert storage.path.exists()
    assert not any(p.exists() for p in storage.slots)


def test_new_disk_recovers_latest_and_keeps_two_images(storage):
    storage.save()
    for i in range(3):
        with closing(sqlite3.connect(storage.path)) as c:
            c.execute("INSERT INTO queue VALUES (?)", (str(i),))
            c.commit()
        storage.save()
    assert all(
        b"expose this incident" not in slot.read_bytes() for slot in storage.slots
    )
    storage.path.unlink()
    recovered = Snapshots(storage.marker.parent, storage.path, "k" * 32)
    recovered.restore()
    assert recovered.restored and recovered.generation == 4 and recovered.check()
    with closing(sqlite3.connect(storage.path)) as c:
        assert c.execute("SELECT count(*) FROM queue").fetchone() == (4,)


def test_no_silent_reset_for_lost_mount_or_changed_key(storage):
    storage.save()
    with pytest.raises(StorageUnavailable):
        Snapshots(storage.marker.parent, storage.path, "x" * 32).restore()
    with pytest.raises(StorageUnavailable):
        Snapshots(storage.marker.parent / "missing", storage.path, "k" * 32)
    storage.slots[1].unlink()
    assert not storage.check()
    with pytest.raises(StorageUnavailable):
        Snapshots(storage.marker.parent, storage.path, "k" * 32).restore()


def test_interrupted_write_does_not_replace_last_good_snapshot(storage, monkeypatch):
    storage.save()
    previous = storage.slots[1].read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", lambda path, data: 0)
        with pytest.raises(StorageUnavailable):
            storage.save()
    assert storage.failed and storage.slots[1].read_bytes() == previous
    storage.save()
    assert storage.check() and not storage.failed
    storage.slots[0].write_bytes(b"truncated")
    assert not storage.check()
    with pytest.raises(StorageUnavailable):
        Snapshots(storage.marker.parent, storage.path, "k" * 32).restore()
