"""Deploy committed code and optionally synchronise trusted desktop ComfyUI workflows."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Sequence
from pathlib import Path

from deploy.configuration import LOCAL_CONFIGURATION, PROJECT_ROOT, load_deployment_settings

SOURCE_ROOT = Path(__file__).resolve().parents[1]
CODE_PATHS = (
    "jouzetsu",
    "scripts",
    "deploy",
    "tests",
    "examples",
    ".python-version",
    "pyproject.toml",
    "uv.lock",
    "README.md",
)


def committed_revision(source: Path) -> str:
    """Reject staged, unstaged and untracked changes before contacting the host."""

    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none"],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError(
            "Deployment requires a clean Git checkout. Commit or remove local changes and untracked files first."
        )
    return subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def export_committed_source(source: Path, commit: str, destination: Path) -> None:
    """Export immutable committed files without ignored settings or later working-tree edits."""

    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "archive", "--format=tar", commit], cwd=source, stdout=archive, check=True)
        _ = archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:") as package:
            package.extractall(destination, filter="data")


def rsync_arguments(source: Path, destination: str, *, dry_run: bool = False) -> list[str]:
    """Allow only deployable code and protect mutable files even inside the code directory."""

    arguments = [
        "rsync",
        "--archive",
        "--no-owner",
        "--no-group",
        "--delete",
        "--itemize-changes",
        "--chmod=D2750,F640",
        "--exclude=__pycache__/",
        "--exclude=*.py[cod]",
        "--exclude=/.venv/",
        "--exclude=/data/",
        "--exclude=/config.json",
        "--exclude=/.cache/",
        "--exclude=/.tools/",
        "--exclude=/.validation/",
        "--exclude=/deploy/local.toml",
        "--exclude=/deploy/private/",
        "--exclude=/jouzetsu/web/static/icon.svg",
    ]
    if dry_run:
        arguments.append("--dry-run")
    arguments.extend(
        f"--include=/{path}/***" if (source / path).is_dir() else f"--include=/{path}" for path in CODE_PATHS
    )
    arguments.extend(["--exclude=*", str(source) + "/", destination.rstrip("/") + "/"])
    return arguments


def load_sudo_password(source: Path) -> str | None:
    """Read the optional local password without trimming meaningful spaces."""

    path = source / "._kitsune"
    try:
        password = path.read_text(encoding="utf-8").removesuffix("\n")
    except FileNotFoundError:
        return None
    if not password or any(character in password for character in "\r\n\0"):
        raise ValueError("._kitsune must contain exactly one non-empty password line")
    return password


def remote(
    host: str,
    arguments: list[str],
    *,
    administrator: bool = False,
    sudo_password: str | None = None,
) -> None:
    """Run a remote command, supplying an optional sudo password only through stdin."""

    if sudo_password is not None and not administrator:
        raise ValueError("a sudo password requires an administrator command")
    command = ["ssh"]
    if administrator:
        command.append("-t" if sudo_password is None else "-T")
        sudo = ["sudo"] if sudo_password is None else ["sudo", "-S", "-p", ""]
        if sudo_password is not None:
            # Cached sudo credentials can leave the password unread; keep it away from the command.
            arguments = ["/bin/sh", "-c", 'exec "$@" </dev/null', "sh", *arguments]
        arguments = [*sudo, "--", *arguments]
    command.extend([host, shlex.join(arguments)])
    subprocess.run(command, check=True, text=True, input=None if sudo_password is None else f"{sudo_password}\n")


def sync_local_configuration(source: Path, destination: str) -> None:
    """Transfer installation metadata explicitly and retain owner-only access."""

    subprocess.run(
        [
            "rsync",
            "--archive",
            "--no-owner",
            "--no-group",
            "--chmod=F600",
            str(source),
            destination,
        ],
        check=True,
    )


def workflow_transfer(source: Path, staging: Path, destination: str, *, dry_run: bool) -> list[str]:
    """Snapshot top-level workflow files before stopping the service. Never prune remote data."""
    # Ordinary deployments only need the standard library. Workflow validation uses the app.
    try:
        from jouzetsu.backend_protocol import BackendError
        from jouzetsu.comfyui_workflow import Workflow
    except (ImportError, SyntaxError) as exc:
        raise ValueError("Workflow validation requires the app environment. Run uv sync and retry deploy.sh.") from exc

    staging.mkdir()
    files: list[str] = []
    for path in sorted(source.iterdir()):
        if path.suffix != ".json" or path.name.startswith(".") or path.is_symlink() or not path.is_file():
            continue
        target = staging / path.name
        _ = shutil.copyfile(path, target)
        try:
            _ = Workflow.load(target)
        except BackendError as exc:
            raise ValueError(str(exc)) from exc
        files.append(str(target))
    if not files:
        raise ValueError(f"No workflow files found in {source}")
    return [
        "rsync",
        "--checksum",
        "--itemize-changes",
        "--perms",
        "--chmod=F660",
        "--backup",
        "--suffix=.bak",
        "--delay-updates",
        *(["--dry-run"] if dry_run else []),
        "--",
        *files,
        destination.rstrip("/") + "/",
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    _ = parser.add_argument("--sync-only", action="store_true", help="initial transfer before the service exists")
    _ = parser.add_argument(
        "--workflows", action="store_true", help="also copy local data/comfyui/*.json, backing up replaced workflows"
    )
    _ = parser.add_argument(
        "--dry-run", action="store_true", help="preview transfers without stopping or changing anything"
    )
    arguments = parser.parse_args(argv)
    try:
        commit = committed_revision(SOURCE_ROOT)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{exc}\n")
    settings = load_deployment_settings()
    host = settings.ssh_host
    sudo_password = None if arguments.sync_only or arguments.dry_run else load_sudo_password(SOURCE_ROOT)
    with tempfile.TemporaryDirectory(prefix="jouzetsu-deploy-") as temporary:
        source = Path(temporary)
        export_committed_source(SOURCE_ROOT, commit, source)
        workflows = None
        if arguments.workflows:
            try:
                workflows = workflow_transfer(
                    SOURCE_ROOT / "data" / "comfyui",
                    source / ".workflows",
                    f"{host}:{PROJECT_ROOT / 'data' / 'comfyui'}",
                    dry_run=arguments.dry_run,
                )
            except (OSError, ValueError) as exc:
                parser.exit(2, f"{exc}\n")
        print(f"{'Previewing' if arguments.dry_run else 'Deploying'} commit {commit}", flush=True)
        if not arguments.sync_only and not arguments.dry_run:
            remote(host, ["systemctl", "stop", "jouzetsu.service"], administrator=True, sudo_password=sudo_password)
        subprocess.run(
            rsync_arguments(source, f"{host}:{PROJECT_ROOT / 'app'}", dry_run=arguments.dry_run),
            check=True,
        )
        if workflows:
            print("Synchronising local ComfyUI workflows", flush=True)
            subprocess.run(workflows, check=True)
        if arguments.dry_run:
            return
    sync_local_configuration(
        LOCAL_CONFIGURATION, f"{host}:{PROJECT_ROOT / 'app' / 'deploy' / LOCAL_CONFIGURATION.name}"
    )
    if arguments.sync_only:
        return
    remote(
        host,
        [
            "sh",
            "-c",
            f"cd {shlex.quote(str(PROJECT_ROOT / 'app'))} && python3 -m deploy.install_runtime",
        ],
    )
    remote(
        host,
        [
            "sh",
            "-c",
            (
                f"cd {shlex.quote(str(PROJECT_ROOT / 'app'))} && "
                "env PYTHONDONTWRITEBYTECODE=1 python3 -m deploy.setup_pi"
            ),
        ],
        administrator=True,
        sudo_password=sudo_password,
    )
    remote(host, ["systemctl", "is-active", "jouzetsu.service"])
    remote(
        host,
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--max-redirs",
            "2",
            "--max-time",
            "15",
            "--output",
            "/dev/null",
            "--retry",
            "10",
            "--retry-connrefused",
            "--retry-delay",
            "1",
            "http://127.0.0.1:6900/chats",
        ],
    )
    remote(
        host,
        [
            "sh",
            "-c",
            (
                f"cd {shlex.quote(str(PROJECT_ROOT / 'app'))} && "
                f"env JOUZETSU_SHARED_FILES=true .venv/bin/python -m deploy.record_deployment {shlex.quote(commit)}"
            ),
        ],
    )
    print(f"Deployed commit {commit}. The service is active and the chat page loaded.")


if __name__ == "__main__":
    main()
