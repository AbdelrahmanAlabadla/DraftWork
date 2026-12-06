"""Shared output handling for deployment commands."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
SENSITIVE = re.compile(r"KEY|TOKEN|PASSWORD|SECRET|CREDENTIAL|URL|DSN", re.I)
URI_AUTH = re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^\s/@]+(?::[^\s/@]*)?@", re.I)


def deployment_secrets() -> set[str]:
    names = [ROOT / ".env", ROOT / ".env.production"]
    if os.environ.get("APP_ENV_FILE"):
        names.append(ROOT / os.environ["APP_ENV_FILE"])
    values = {**os.environ}
    for name in names:
        values.update({f"{name}:{key}": value for key, value in dotenv_values(name).items()
                       if SENSITIVE.search(key) and value})
    secrets = set()
    for key, value in values.items():
        if not SENSITIVE.search(key) or not value:
            continue
        secrets.add(value)
        try:
            password = urlsplit(value).password
        except ValueError:
            password = None
        if password:
            secrets.update((password, unquote(password), quote(unquote(password), safe="")))
    return secrets


def redact(value: str, secrets: set[str]) -> str:
    value = URI_AUTH.sub(r"\1[redacted]@", value)
    for secret in sorted(secrets, key=len, reverse=True):
        if secret:
            value = value.replace(secret, "[redacted]")
    return value


def read_identifier(command: list[str], pattern: str) -> str:
    """Return a validated machine identifier without routing it through logs."""
    try:
        result = subprocess.run(command, cwd=ROOT, encoding="utf-8", capture_output=True,
                                timeout=15, check=True)
        value = result.stdout.removesuffix("\n")
    except (OSError, UnicodeError, subprocess.SubprocessError):
        raise SystemExit("Could not read the release identifier") from None
    if not re.fullmatch(pattern, value):
        raise SystemExit("Invalid release identifier")
    return value


def run(command: list[str], *, timeout: int | None = None,
        show_output: bool = True, env: dict | None = None,
        input_text: str | None = None) -> subprocess.CompletedProcess:
    secrets = deployment_secrets()
    print("$", redact(" ".join(command), secrets), flush=True)
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, encoding="utf-8",
                                errors="replace", capture_output=True, timeout=timeout,
                                input=input_text,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})})
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Deployment command failed: {type(exc).__name__}") from None
    result.stdout = redact(result.stdout or "", secrets)
    result.stderr = redact(result.stderr or "", secrets)
    if show_output:
        for stream in (result.stdout, result.stderr):
            if stream:
                print(stream, end="")
    return result
