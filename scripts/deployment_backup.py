"""Back up the running local PostgreSQL database without logging credentials."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from scripts.deployment_output import ROOT


def local_database_environment(container: str) -> dict[str, str]:
    command = ["docker", "exec", container, "python", "-c",
               "from app.config import DATABASE_URL; print(DATABASE_URL)"]
    try:
        result = subprocess.run(command, capture_output=True, check=True, text=True, timeout=20)
        url = urlsplit(result.stdout.strip())
        if url.hostname not in {"host.docker.internal", "127.0.0.1", "localhost"}:
            raise ValueError("unsupported database host")
        return {
            **os.environ,
            "PGHOST": "127.0.0.1", "PGPORT": str(url.port or 5432),
            "PGUSER": unquote(url.username or ""), "PGPASSWORD": unquote(url.password or ""),
            "PGDATABASE": unquote(url.path.removeprefix("/")), "PGCONNECT_TIMEOUT": "8",
        }
    except (ValueError, subprocess.SubprocessError, OSError):
        raise SystemExit("Cannot identify the local database safely.") from None


def pg_command(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "PostgreSQL"
        versions = sorted((p for p in root.iterdir() if p.name.isdecimal()),
                          key=lambda path: int(path.name), reverse=True) if root.exists() else []
        for version in versions:
            tool = version / "bin" / f"{name}.exe"
            if tool.is_file():
                return str(tool)
    raise SystemExit(f"PostgreSQL client executable is required: {name}")


def create_verified_backup(env: dict[str, str]) -> Path:
    directory = ROOT / "artifacts" / "database_backups"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = directory / f"draftwork_before_deploy_{stamp}_{uuid4().hex[:8]}.dump"
    temporary = target.with_suffix(".partial")
    try:
        subprocess.run([pg_command("pg_dump"), "-Fc", "-f", str(temporary)],
                       env=env, capture_output=True, timeout=180, check=True)
        archive = subprocess.run([pg_command("pg_restore"), "-l", str(temporary)],
                                 capture_output=True, timeout=30, check=True).stdout
        for table in (b"exams", b"documents", b"document_chunks", b"alembic_version"):
            if b"TABLE DATA public " + table + b" " not in archive:
                raise ValueError("required table missing from backup")
        with temporary.open("rb") as stream:
            sha256 = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha256.update(block)
            digest = sha256.hexdigest()
        temporary.replace(target)
        target.with_suffix(".dump.sha256").write_text(digest + "\n", encoding="ascii")
    except (ValueError, subprocess.SubprocessError, OSError):
        raise SystemExit("PostgreSQL backup or verification failed.") from None
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified PostgreSQL backup: {target.name}")
    return target
