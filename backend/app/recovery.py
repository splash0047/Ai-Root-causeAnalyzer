"""Single-writer SQLite recovery for a private object-storage mount.

SQLite only operates on local files. Never rely on POSIX locks or atomic renames
on the remote filesystem. Alternate two authenticated images, read after write,
and withhold success from callers while the newest commit is unprotected.
"""

import logging
import os
import sqlite3
import tempfile
import threading
import time
import zlib
from contextlib import closing
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

LIMIT = 64 * 1024 * 1024
DOMAIN = b"rootcause.sqlite.snapshot.v1"


class StorageUnavailable(RuntimeError):
    pass


FAILURES = (
    OSError,
    sqlite3.Error,
    InvalidTag,
    ValueError,
    zlib.error,
    StorageUnavailable,
)


class Snapshots:
    domain = DOMAIN
    limit = LIMIT

    def __init__(self, directory, database, secret):
        if len(secret) < 32 or not Path(directory).is_dir():
            raise StorageUnavailable(
                "Mount the recovery volume and supply its original key."
            )
        self.path = Path(database).resolve()
        self.slots = [Path(directory) / f"snapshot-{i}.rca" for i in range(2)]
        self.marker = Path(directory) / "initialized"
        self.cipher = AESGCM(
            HKDF(
                algorithm=hashes.SHA256(), length=32, salt=None, info=self.domain
            ).derive(secret.encode())
        )
        self.lock = threading.Lock()
        self.generation = 0
        self.restored = False
        self.pending = False
        self.failed = False
        self.last_verified = None

    def read(self, slot):
        with slot.open("rb") as stream:
            data = stream.read(self.limit + 65536)
        plain = self.cipher.decrypt(data[:12], data[12:], self.domain)
        return int.from_bytes(plain[:8], "big"), zlib.decompress(plain[8:])

    def restore(self, *, require_existing=False):
        # Only at startup, before the first SQLAlchemy connection.
        latest = None
        for slot in self.slots:
            try:
                version, image = self.read(slot)
            except FileNotFoundError:
                continue
            except FAILURES as exc:
                raise StorageUnavailable(
                    "Invalid snapshot. Check the vault key and recovery files."
                ) from exc
            if version > self.generation:
                self.generation, latest = version, image
        if latest is not None and self.marker.exists():
            expected = int(self.marker.read_text())
            if self.generation < expected:
                raise StorageUnavailable("The latest committed snapshot is missing.")
        if latest is None:
            if require_existing or self.marker.exists():
                raise StorageUnavailable("Expected recovery volume has no snapshots.")
            return
        self.install(latest)
        self.restored = True
        self.last_verified = time.time()

    def install(self, latest):
        with tempfile.TemporaryDirectory(dir=self.path.parent) as folder:
            candidate = Path(folder) / "restore.db"
            candidate.write_bytes(latest)
            with closing(sqlite3.connect(candidate)) as conn:
                if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise StorageUnavailable("Snapshot failed SQLite checks.")
            os.replace(candidate, self.path)
            for suffix in ("-wal", "-shm", "-journal"):
                Path(str(self.path) + suffix).unlink(missing_ok=True)

    def capture(self):
        # Use the online backup API so readers can continue during the copy.
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder) / "copy.db"
            with (
                closing(sqlite3.connect(self.path)) as src,
                closing(sqlite3.connect(temp)) as dst,
            ):
                if (
                    src.execute("pragma page_count").fetchone()[0]
                    * src.execute("pragma page_size").fetchone()[0]
                    > LIMIT
                ):
                    raise StorageUnavailable(
                        "Database exceeds the small deployment limit."
                    )
                src.backup(dst)
            return temp.read_bytes()

    def save(self):
        with self.lock:
            self.pending = True
            try:
                version = self.generation + 1
                image = self.capture()
                nonce = os.urandom(12)
                payload = version.to_bytes(8, "big") + zlib.compress(image, 1)
                target = self.slots[version % 2]
                target.write_bytes(
                    nonce + self.cipher.encrypt(nonce, payload, self.domain)
                )
                if self.read(target) != (version, image):
                    raise StorageUnavailable("Snapshot read-back failed.")
                self.marker.write_text(str(version))
                if self.marker.read_text() != str(version):
                    raise StorageUnavailable("Could not confirm snapshot generation.")
                self.generation = version
                self.pending = False
                self.failed = False
                self.last_verified = time.time()
            except FAILURES as exc:
                self.failed = True
                logging.getLogger(__name__).error(
                    "Remote recovery save failed (%s). Retrying.", type(exc).__name__
                )
                raise StorageUnavailable(
                    "Recovery storage unavailable. Retry with the same delivery ID."
                ) from None

    def check(self):
        with self.lock:
            try:
                if self.pending or int(self.marker.read_text()) != self.generation:
                    return False
                version, _ = self.read(self.slots[self.generation % 2])
                if version != self.generation:
                    return False
                self.last_verified = time.time()
                return True
            except FAILURES:
                return False
