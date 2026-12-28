"""Install a project-local ARM Python runtime and frozen dependencies as the deployment administrator."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Final
from urllib.request import urlopen

from deploy.configuration import PROJECT_ROOT

UV_VERSION: Final[str] = "0.14.0"


def pinned_python() -> str:
    version = (PROJECT_ROOT / "app" / ".python-version").read_text(encoding="ascii").strip()
    if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) is None:
        raise ValueError(".python-version must pin an exact Python release")
    return version


def runtime_environment() -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(
        UV_CACHE_DIR=str(PROJECT_ROOT / ".cache" / "uv"),
        UV_PYTHON_INSTALL_DIR=str(PROJECT_ROOT / ".tools" / "python"),
        UV_PYTHON_BIN_DIR=str(PROJECT_ROOT / ".tools" / "bin"),
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(PROJECT_ROOT / "tmp"),
    )
    return environment


def install_uv() -> Path:
    binary_directory = PROJECT_ROOT / ".tools" / "bin"
    uv = binary_directory / "uv"
    if uv.is_file() and os.access(binary_directory / "uvx", os.X_OK):
        # uv's catalogue of downloadable Python builds ships with its executable.
        try:
            version = subprocess.check_output([str(uv), "--version"], text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Replacing the project-local uv after a failed version check ({exc}).", flush=True)
        else:
            if version.split()[:2] == ["uv", UV_VERSION]:
                return uv
    if platform.machine() != "aarch64":
        raise RuntimeError("the Pi bootstrap expects an aarch64 host")
    archive_name = "uv-aarch64-unknown-linux-gnu.tar.gz"
    release = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{archive_name}"
    with urlopen(release + ".sha256", timeout=60) as response:
        expected = response.read().decode("ascii").split()[0]
    with urlopen(release, timeout=60) as response:
        archive_bytes = response.read()
    if hashlib.sha256(archive_bytes).hexdigest() != expected:
        raise RuntimeError("the downloaded uv archive failed its release checksum")
    binary_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=binary_directory) as temporary:
        directory = Path(temporary)
        with tarfile.open(fileobj=BytesIO(archive_bytes), mode="r:gz") as package:
            package.extractall(directory, filter="data")
        # Replace uv last so an interrupted upgrade will be retried on the next run.
        for name in ("uvx", "uv"):
            binary = directory / "uv-aarch64-unknown-linux-gnu" / name
            binary.chmod(0o750)
            _ = binary.replace(binary_directory / name)
    return uv


def main() -> None:
    if os.geteuid() == 0:
        raise PermissionError("install the application runtime as the deployment administrator, not root")
    if not Path("/srv").is_mount():
        raise RuntimeError("the SSD must be mounted at /srv")
    python = pinned_python()
    uv = install_uv()
    environment = runtime_environment()
    for arguments in (
        [str(uv), "python", "install", python, "--no-bin"],
        [str(uv), "sync", "--frozen", "--no-dev", "--python", python],
    ):
        subprocess.run(arguments, cwd=PROJECT_ROOT / "app", env=environment, check=True)
    print(f"Installed Python {python} and the production packages in uv.lock.", flush=True)


if __name__ == "__main__":
    main()
