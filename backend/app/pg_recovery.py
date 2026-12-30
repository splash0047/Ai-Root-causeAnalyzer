"""PostgreSQL custom archives. Never place live database files on object storage."""

from pathlib import Path
import os
import subprocess
import tempfile
from sqlalchemy import create_engine, inspect, select, text, func
from app.recovery import Snapshots, StorageUnavailable


def migrate(source, destination, metadata):
    """Copy a verified legacy snapshot once into an empty cluster, including IDs."""
    legacy = create_engine("sqlite:///" + str(source))
    try:
        with legacy.connect() as src, destination.begin() as dst:
            tables = set(inspect(src).get_table_names())
            if tables != set(metadata.tables):
                raise StorageUnavailable(
                    "Unexpected legacy schema. Refusing partial import."
                )
            metadata.create_all(dst)
            for table in metadata.sorted_tables:
                if set(table.columns.keys()) != {
                    c["name"] for c in inspect(src).get_columns(table.name)
                }:
                    raise StorageUnavailable("Legacy column mismatch.")
                count = 0
                for rows in src.execute(select(table)).mappings().partitions(250):
                    dst.execute(table.insert(), [dict(row) for row in rows])
                    count += len(rows)
                if dst.scalar(select(func.count()).select_from(table)) != count:
                    raise StorageUnavailable("Row count mismatch.")
                if table.autoincrement_column is not None and count:
                    col = table.autoincrement_column
                    dst.execute(
                        text("SELECT setval(pg_get_serial_sequence(:tbl,:col),:last)"),
                        dict(
                            tbl=table.name,
                            col=col.name,
                            last=dst.scalar(select(func.max(col))),
                        ),
                    )
    finally:
        legacy.dispose()


class PostgresSnapshots(Snapshots):
    domain = b"rootcause.postgresql.snapshot.v1"

    def __init__(self, directory, socket, secret):
        super().__init__(directory, Path(socket) / "legacy.db", secret)
        self.env = dict(
            PATH=os.environ["PATH"],
            PGHOST=socket,
            PGUSER="rootcause",
            PGDATABASE="rootcause",
        )
        self.slots = [Path(directory) / f"pg-{i}.rca" for i in range(2)]
        self.marker = Path(directory) / "pg-initialized"

    def capture(self):
        # Parent save() holds its lock here, including during marker validation.
        if self.marker.exists() and int(self.marker.read_text()) != self.generation:
            raise StorageUnavailable("Archive advanced. Restart the stale instance.")
        with tempfile.TemporaryFile() as archive:
            result = subprocess.run(
                ["pg_dump", "-Fc", "-Z0", "--no-owner", "--no-acl"],
                stdout=archive,
                stderr=subprocess.DEVNULL,
                env=self.env,
            )
            if result.returncode or archive.tell() > self.limit:
                raise StorageUnavailable("Postgres backup failed or exceeded capacity.")
            archive.seek(0)
            return archive.read()

    def install(self, image):
        result = subprocess.run(
            [
                "pg_restore",
                "-d",
                "rootcause",
                "--single-transaction",
                "--no-owner",
                "--no-acl",
            ],
            input=image,
            stderr=subprocess.DEVNULL,
            env=self.env,
        )
        if result.returncode:
            raise StorageUnavailable(
                "Postgres recovery failed. Original archives preserved."
            )

    def initialize(self, engine, metadata, key, require_existing):
        if inspect(engine).get_table_names():
            raise StorageUnavailable("Recovery requires a clean cluster.")
        if self.marker.exists() or any(p.exists() for p in self.slots):
            self.restore(require_existing=True)
            if not set(metadata.tables).issubset(inspect(engine).get_table_names()):
                raise StorageUnavailable("Incomplete PostgreSQL archive.")
            return
        if os.getenv("RCA_REQUIRE_PG_ARCHIVE") == "1":
            raise StorageUnavailable(
                "Postgres archive missing. Legacy fallback disabled."
            )
        legacy = Snapshots(self.marker.parent, self.path, key)
        legacy.restore(require_existing=require_existing)
        if legacy.restored:
            try:
                migrate(self.path, engine, metadata)
            finally:
                self.path.unlink(missing_ok=True)
            self.generation = legacy.generation
            self.restored = True
        else:
            metadata.create_all(engine)
        self.save()
