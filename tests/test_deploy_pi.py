from __future__ import annotations

import shlex
import stat
import subprocess
import sys
import tarfile
from hashlib import sha256
from io import BytesIO
from ipaddress import IPv4Network
from pathlib import Path
from typing import Literal

import pytest

from deploy import install_runtime
from deploy.configuration import DeploymentSettings
from scripts import deploy_pi
from scripts.deploy_pi import (
    committed_revision,
    export_committed_source,
    load_sudo_password,
    rsync_arguments,
    sync_local_configuration,
)


def git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=Deployment Tests",
            "-c",
            "user.email=deploy@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *arguments,
        ],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    (root / "jouzetsu").mkdir(parents=True)
    _ = (root / "jouzetsu" / "app.py").write_text("committed code")
    _ = (root / ".gitignore").write_text("ignored.py\ndeploy/local.toml\ndata/\n._*\n")
    _ = git(root, "init")
    _ = git(root, "add", ".")
    _ = git(root, "commit", "-m", "Initial deployment test")
    return root


def test_clean_checkout_resolves_the_full_commit_and_allows_ignored_files(repository: Path) -> None:
    (repository / "deploy").mkdir()
    _ = (repository / "deploy" / "local.toml").write_text("private settings")
    _ = (repository / "ignored.py").write_text("uncommitted ignored code")
    assert committed_revision(repository) == git(repository, "rev-parse", "HEAD")


@pytest.mark.parametrize("change", ["unstaged", "staged", "untracked", "deleted"])
def test_uncommitted_changes_prevent_deployment(
    repository: Path, change: Literal["unstaged", "staged", "untracked", "deleted"]
) -> None:
    path = repository / "jouzetsu" / "app.py"
    if change == "deleted":
        path.unlink()
    elif change == "untracked":
        _ = (repository / "new.py").write_text("uncommitted code")
    else:
        _ = path.write_text("uncommitted edit")
        if change == "staged":
            _ = git(repository, "add", ".")
    with pytest.raises(RuntimeError, match="clean Git checkout"):
        _ = committed_revision(repository)


def test_export_uses_the_captured_commit_and_excludes_ignored_files(repository: Path, tmp_path: Path) -> None:
    commit = committed_revision(repository)
    _ = (repository / "jouzetsu" / "app.py").write_text("later committed code")
    _ = git(repository, "add", ".")
    _ = git(repository, "commit", "-m", "Later commit")
    _ = (repository / "jouzetsu" / "app.py").write_text("later working-tree edit")
    _ = (repository / "ignored.py").write_text("ignored private code")
    _ = (repository / "._kitsune").write_text("local test password")
    target = tmp_path / "export"
    export_committed_source(repository, commit, target)
    assert (target / "jouzetsu" / "app.py").read_text() == "committed code"
    assert not (target / "ignored.py").exists()
    assert not (target / ".git").exists()
    assert not (target / "._kitsune").exists()


def test_missing_sudo_password_keeps_interactive_authentication(tmp_path: Path) -> None:
    assert load_sudo_password(tmp_path) is None


@pytest.mark.parametrize("ending", ["", "\n", "\r\n"])
def test_sudo_password_preserves_spaces_and_special_characters(tmp_path: Path, ending: str) -> None:
    password = " p@ss ' \" $() ` ☃ "
    _ = (tmp_path / "._kitsune").write_bytes(f"{password}{ending}".encode())
    assert load_sudo_password(tmp_path) == password


@pytest.mark.parametrize("contents", ["", "\n", "one\ntwo", "one\n\n", "one\0two"])
def test_invalid_sudo_password_is_rejected(tmp_path: Path, contents: str) -> None:
    _ = (tmp_path / "._kitsune").write_text(contents)
    with pytest.raises(ValueError, match="exactly one non-empty password line"):
        _ = load_sudo_password(tmp_path)


@pytest.mark.parametrize("password", [None, "test ' $() password"])
def test_administrator_command_supplies_password_only_through_stdin(
    monkeypatch: pytest.MonkeyPatch,
    password: str | None,
) -> None:
    commands: list[list[str]] = []

    def run(
        command: list[str],
        *,
        check: bool,
        text: bool,
        input: str | None,
    ) -> subprocess.CompletedProcess[str]:
        commands.append(list(command))
        assert check and text
        assert input == (None if password is None else f"{password}\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(deploy_pi.subprocess, "run", run)
    deploy_pi.remote(
        "app-host.example",
        ["systemctl", "stop", "jouzetsu.service"],
        administrator=True,
        sudo_password=password,
    )
    assert len(commands) == 1
    assert commands[0][:3] == ["ssh", "-t" if password is None else "-T", "app-host.example"]
    expected = (
        ["sudo", "--"]
        if password is None
        else [
            "sudo",
            "-S",
            "-p",
            "",
            "--",
            "/bin/sh",
            "-c",
            'exec "$@" </dev/null',
            "sh",
        ]
    )
    assert shlex.split(commands[0][3]) == [*expected, "systemctl", "stop", "jouzetsu.service"]


def test_sudo_password_is_rejected_for_unprivileged_commands() -> None:
    with pytest.raises(ValueError, match="requires an administrator command"):
        deploy_pi.remote("app-host.example", ["true"], sudo_password="test password")


@pytest.mark.parametrize("authenticate", [False, True])
def test_privileged_command_cannot_read_the_password(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    authenticate: bool,
) -> None:
    ssh = tmp_path / "ssh"
    _ = ssh.write_text('#!/bin/sh\nexec /bin/sh -c "$3"\n')
    ssh.chmod(0o700)
    sudo = tmp_path / "sudo"
    _ = sudo.write_text(
        "#!/bin/sh\n"
        + (
            'IFS= read -r password || exit 1\n[ "$password" = "local test password" ] || exit 1\n'
            if authenticate
            else ""
        )
        + 'while [ "$1" != "--" ]; do shift; done\nshift\nexec "$@"\n'
    )
    sudo.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    output = tmp_path / "command-input"
    deploy_pi.remote(
        "app-host.example",
        [
            sys.executable,
            "-c",
            "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())",
            str(output),
        ],
        administrator=True,
        sudo_password="local test password",
    )
    assert output.read_text() == ""


@pytest.fixture
def simulated_deployment(repository: Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    settings = DeploymentSettings("app-host.example", "operator", "eth0", IPv4Network("192.0.2.0/24"))
    commands: list[list[str]] = []

    def transfer(source: Path, _destination: str, *, dry_run: bool = False) -> list[str]:
        assert source != repository
        assert (source / "jouzetsu" / "app.py").read_text() == "committed code"
        return ["/usr/bin/true"]

    def remote(
        host: str,
        arguments: list[str],
        *,
        administrator: bool = False,
        sudo_password: str | None = None,
    ) -> None:
        assert host == settings.ssh_host
        assert sudo_password == (load_sudo_password(repository) if administrator else None)
        commands.append(arguments)

    def sync_settings(_source: Path, _destination: str) -> None:
        return None

    monkeypatch.setattr(deploy_pi, "SOURCE_ROOT", repository)
    monkeypatch.setattr(deploy_pi, "load_deployment_settings", lambda: settings)
    monkeypatch.setattr(deploy_pi, "rsync_arguments", transfer)
    monkeypatch.setattr(deploy_pi, "remote", remote)
    monkeypatch.setattr(deploy_pi, "sync_local_configuration", sync_settings)
    return commands


@pytest.mark.parametrize("arguments", [[], ["--dry-run"], ["--sync-only"]])
def test_dirty_checkout_fails_before_contacting_the_host(
    repository: Path,
    simulated_deployment: list[list[str]],
    arguments: list[str],
) -> None:
    _ = (repository / "new.py").write_text("uncommitted code")
    with pytest.raises(SystemExit) as error:
        deploy_pi.main(arguments)
    assert error.value.code == 2
    assert simulated_deployment == []


def test_success_records_the_captured_commit_only_after_readiness(
    repository: Path,
    simulated_deployment: list[list[str]],
) -> None:
    commit = committed_revision(repository)
    deploy_pi.main([])
    readiness = simulated_deployment[-2]
    assert readiness[0] == "curl" and readiness[-1].endswith("/chats")
    assert {"--fail", "--location", "--max-redirs", "--max-time"} <= set(readiness)
    assert "deploy.record_deployment" in simulated_deployment[-1][-1]
    assert simulated_deployment[-1][-1].endswith(commit)


def test_normal_deployment_uses_the_local_sudo_password(
    repository: Path,
    simulated_deployment: list[list[str]],
) -> None:
    _ = (repository / "._kitsune").write_text("local test password\n")
    deploy_pi.main([])
    assert simulated_deployment[0] == ["systemctl", "stop", "jouzetsu.service"]
    assert "deploy.setup_pi" in simulated_deployment[2][-1]


def test_invalid_password_stops_before_contacting_the_host(
    repository: Path,
    simulated_deployment: list[list[str]],
) -> None:
    _ = (repository / "._kitsune").write_text("\n")
    with pytest.raises(ValueError, match="exactly one non-empty password line"):
        deploy_pi.main([])
    assert simulated_deployment == []


@pytest.mark.parametrize("arguments", [["--dry-run"], ["--sync-only"]])
def test_preview_and_initial_transfer_never_restart_or_record(
    repository: Path,
    simulated_deployment: list[list[str]],
    arguments: list[str],
) -> None:
    _ = (repository / "._kitsune").write_text("\n")
    deploy_pi.main(arguments)
    assert simulated_deployment == []


def test_readiness_failure_never_records_a_successful_deployment(
    simulated_deployment: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote = deploy_pi.remote

    def fail_readiness(
        host: str,
        arguments: list[str],
        *,
        administrator: bool = False,
        sudo_password: str | None = None,
    ) -> None:
        if arguments[0] == "curl":
            raise subprocess.CalledProcessError(7, arguments)
        remote(host, arguments, administrator=administrator, sudo_password=sudo_password)

    monkeypatch.setattr(deploy_pi, "remote", fail_readiness)
    with pytest.raises(subprocess.CalledProcessError):
        deploy_pi.main([])
    assert not any("deploy.record_deployment" in command[-1] for command in simulated_deployment)


def test_pi_runtime_requires_an_exact_python_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_runtime, "PROJECT_ROOT", tmp_path)
    pin = tmp_path / "app/.python-version"
    pin.parent.mkdir()
    _ = pin.write_text("3.14\n")
    with pytest.raises(ValueError, match="exact Python release"):
        _ = install_runtime.pinned_python()
    _ = pin.write_text("3.14.11\n")
    assert install_runtime.pinned_python() == "3.14.11"


def test_pi_upgrade_preserves_the_whole_environment_if_a_cache_is_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(install_runtime, "PROJECT_ROOT", tmp_path)
    validation = tmp_path / ".validation"
    validation.mkdir()
    venv = tmp_path / "app/.venv"
    cache = venv / "lib/site-packages/example/__pycache__"
    cache.mkdir(parents=True)
    _ = (venv / "pyvenv.cfg").write_text("previous runtime")
    install_runtime.preserve_blocked_environment(venv)
    assert venv.is_dir() and not list(validation.iterdir())

    def writable(path: str, mode: int) -> bool:
        return Path(path) != cache

    monkeypatch.setattr(install_runtime.os, "access", writable)
    install_runtime.preserve_blocked_environment(venv)
    assert not venv.exists()
    (backup,) = validation.iterdir()
    assert (backup / ".venv" / "pyvenv.cfg").read_text() == "previous runtime"
    assert (backup / ".venv" / cache.relative_to(venv)).is_dir()


@pytest.mark.parametrize("existing", ["stale", "broken", "missing_uvx"])
def test_pi_bootstrap_refreshes_uv_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str) -> None:
    monkeypatch.setattr(install_runtime, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(install_runtime.platform, "machine", lambda: "aarch64")
    uv = tmp_path / ".tools/bin/uv"
    uv.parent.mkdir(parents=True)
    executable = f"#!/bin/sh\necho 'uv {install_runtime.UV_VERSION} (aarch64-unknown-linux-gnu)'\n".encode()
    if existing == "missing_uvx":
        _ = uv.write_bytes(executable)
    else:
        _ = uv.write_text("#!/bin/sh\necho 'uv 0.0.1'\n" if existing == "stale" else "broken")
        uv.with_name("uvx").hardlink_to(uv)
    uv.chmod(0o750)
    archive = BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as package:
        for name in ("uv", "uvx"):
            entry = tarfile.TarInfo(f"uv-aarch64-unknown-linux-gnu/{name}")
            entry.size = len(executable)
            package.addfile(entry, BytesIO(executable))
    data = archive.getvalue()
    responses = iter((sha256(data).hexdigest().encode(), data))

    def download(url: str, *, timeout: int) -> BytesIO:
        assert f"/{install_runtime.UV_VERSION}/" in url
        return BytesIO(next(responses))

    monkeypatch.setattr(install_runtime, "urlopen", download)
    assert install_runtime.install_uv() == uv
    assert uv.read_bytes() == uv.with_name("uvx").read_bytes() == executable
    assert install_runtime.install_uv() == uv


def test_deployment_updates_only_code_and_preserves_runtime_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    for root in (source, target):
        for directory in ("jouzetsu", ".venv", "data", "private", "deploy/private"):
            (root / directory).mkdir(parents=True)
    _ = (source / "jouzetsu" / "app.py").write_text("new code")
    pin = (deploy_pi.SOURCE_ROOT / ".python-version").read_text()
    _ = (source / ".python-version").write_text(pin)
    example = Path("examples/comfyui/Sketch.json")
    (source / example.parent).mkdir(parents=True)
    _ = (source / example).write_text("example")
    _ = (source / "config.json").write_text("desktop settings")
    _ = (source / "data" / "chat.json").write_text("desktop chat")
    _ = (source / "private" / "secret.txt").write_text("desktop secret")
    _ = (source / "deploy" / "local.toml").write_text("local machine settings")
    _ = (source / "deploy" / "private" / "report.txt").write_text("private operational report")
    _ = (source / "deploy" / "public.py").write_text("public deployment code")
    for root in (source, target):
        (root / "jouzetsu" / "web" / "static").mkdir(parents=True)
    _ = (source / "jouzetsu" / "web" / "static" / "icon.svg").write_text("desktop local icon")
    protected = (
        "config.json",
        "data/chat.json",
        ".venv/python",
        "private/keep.txt",
        "deploy/local.toml",
        "deploy/private/keep.txt",
        "jouzetsu/web/static/icon.svg",
    )
    for name in protected:
        _ = (target / name).write_text("production")
    _ = (target / "jouzetsu" / "obsolete.py").write_text("removed code")

    subprocess.run(rsync_arguments(source, str(target)), check=True, capture_output=True)

    assert (target / "jouzetsu" / "app.py").read_text() == "new code"
    assert (target / ".python-version").read_text() == pin
    assert (target / example).read_text() == "example"
    assert not (target / "jouzetsu" / "obsolete.py").exists()
    assert not (target / "private" / "secret.txt").exists()
    assert not (target / "deploy" / "private" / "report.txt").exists()
    assert (target / "deploy" / "public.py").read_text() == "public deployment code"
    for name in protected:
        assert (target / name).read_text() == "production"


def test_deployment_dry_run_preserves_every_file(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    (source / "jouzetsu").mkdir(parents=True)
    (target / "jouzetsu").mkdir(parents=True)
    _ = (source / "jouzetsu" / "new.py").write_text("new code")
    _ = (target / "jouzetsu" / "old.py").write_text("old code")

    subprocess.run(rsync_arguments(source, str(target), dry_run=True), check=True, capture_output=True)

    assert not (target / "jouzetsu" / "new.py").exists()
    assert (target / "jouzetsu" / "old.py").read_text() == "old code"


def test_explicit_local_configuration_transfer_is_owner_only(tmp_path: Path) -> None:
    source = tmp_path / "source.toml"
    target = tmp_path / "target.toml"
    _ = source.write_text("local installation settings")
    source.chmod(0o644)
    sync_local_configuration(source, str(target))
    assert target.read_text() == source.read_text()
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_workflow_transfer_snapshots_only_workflows_and_backs_up_replacements(tmp_path: Path) -> None:
    source, target = tmp_path / "local", tmp_path / "remote"
    (source / "samples").mkdir(parents=True)
    target.mkdir()
    name = "Sketch ink.json"
    _ = (target / name).write_text("old")
    workflow = '{"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}}}'
    _ = (source / name).write_text(workflow)
    _ = (source / "other.json").write_text(workflow)
    _ = (target / "server.json").write_text("server")
    _ = (source / "samples" / name).write_text("sample")
    _ = (source / "notes.txt").write_text("private")
    (source / "link.json").symlink_to(source / "notes.txt")
    preview = deploy_pi.workflow_transfer(source, tmp_path / "preview", str(target), dry_run=True)
    subprocess.run(preview, check=True, capture_output=True)
    assert (target / name).read_text() == "old" and not (target / "other.json").exists()
    transfer = deploy_pi.workflow_transfer(source, tmp_path / "staging", str(target), dry_run=False)
    _ = (source / name).write_text("later edit")
    for _ in range(2):
        subprocess.run(transfer, check=True, capture_output=True)
    assert (target / name).read_text() == workflow
    assert (target / f"{name}.bak").read_text() == "old"
    assert (target / "server.json").read_text() == "server"
    assert (target / "other.json").read_text() == workflow
    assert stat.S_IMODE((target / name).stat().st_mode) == 0o660
    assert {path.name for path in target.iterdir()} == {name, f"{name}.bak", "server.json", "other.json"}


def test_invalid_workflows_fail_before_stopping_the_service(
    repository: Path, simulated_deployment: list[list[str]]
) -> None:
    folder = repository / "data" / "comfyui"
    folder.mkdir(parents=True)
    _ = (folder / "broken.json").write_text("{}")
    with pytest.raises(SystemExit) as error:
        deploy_pi.main(["--workflows"])
    assert error.value.code == 2 and simulated_deployment == []
