"""Boot a private, disposable PostgreSQL cluster on the existing Space."""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import tempfile

import psycopg2


@contextmanager
def cluster():
    # No TCP listener. Only the container account can traverse this directory.
    with tempfile.TemporaryDirectory(prefix="rcapg-", dir="/tmp") as folder:
        data = str(Path(folder) / "cluster")
        subprocess.run(
            [
                "initdb",
                "-D",
                data,
                "-U",
                "bootstrap",
                "-E",
                "UTF8",
                "--locale=C",
                "--auth-local=trust",
                "--auth-host=reject",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        ctl = ["pg_ctl", "-D", data, "-w"]
        subprocess.run(
            ctl
            + [
                "-l",
                folder + "/server.log",
                "-o",
                f"-k {folder} -c listen_addresses='' -c timezone=UTC -c max_connections=40 -c shared_buffers=64MB",
                "start",
            ],
            check=True,
        )
        try:
            conn = psycopg2.connect(host=folder, user="bootstrap", dbname="postgres")
            try:
                conn.autocommit = True
                with conn.cursor() as cur:
                    cur.execute("CREATE ROLE rootcause LOGIN")
                    cur.execute("CREATE DATABASE rootcause OWNER rootcause")
            finally:
                conn.close()
            yield folder
        finally:
            subprocess.run(ctl + ["-m", "fast", "stop"], check=True)


if __name__ == "__main__":
    import uvicorn

    if os.getenv("RCA_HOSTED_PG") == "1":
        if not os.getenv("RCA_SNAPSHOT_DIR"):
            raise RuntimeError("A private recovery mount is required.")
        with cluster() as folder:
            os.environ.update(
                RCA_PG_SOCKET=folder,
                DATABASE_URL=f"postgresql://rootcause@/rootcause?host={folder}",
            )
            uvicorn.run("app.main:app", host="0.0.0.0", port=7860)
    else:
        uvicorn.run("app.main:app", host="0.0.0.0", port=7860)
