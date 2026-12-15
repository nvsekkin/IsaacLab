# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import hashlib
import http.server
import importlib
import logging
import multiprocessing
import os
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests

import isaaclab.utils.assets as assets_utils

pytestmark = pytest.mark.unit


def test_asset_root_environment_override_takes_precedence(monkeypatch):
    """Test the documented Isaac Sim asset-root environment override."""
    monkeypatch.setenv("ISAACSIM_ASSET_ROOT", "/tmp/isaacsim_assets/Assets/Isaac/X.Y/")
    monkeypatch.setenv("ISAACSIM_ASSET_REGION_PROFILE", "china")
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    assert assets_utils._resolve_asset_root() == "/tmp/isaacsim_assets/Assets/Isaac/X.Y"


def test_asset_root_falls_back_to_kit_file(monkeypatch):
    """Test kitless asset-root resolution when the environment override is absent."""
    monkeypatch.delenv("ISAACSIM_ASSET_ROOT", raising=False)
    monkeypatch.delenv("ISAACSIM_ASSET_REGION_PROFILE", raising=False)
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    assert assets_utils._resolve_asset_root() == "https://example.com/kit-assets"


def test_us_asset_root_is_parsed_from_kit_file(monkeypatch):
    """Test the US asset region profile initializes its root from the shipped experience."""
    monkeypatch.delenv("ISAACSIM_ASSET_ROOT", raising=False)
    monkeypatch.setenv("ISAACSIM_ASSET_REGION_PROFILE", "us")

    assert assets_utils._resolve_asset_root() == assets_utils._US_ASSET_ROOT


def test_asset_root_ignores_unknown_storage_profile(monkeypatch, caplog):
    """Test an unknown profile warns and falls back to the experience file."""
    monkeypatch.delenv("ISAACSIM_ASSET_ROOT", raising=False)
    monkeypatch.setenv("ISAACSIM_ASSET_REGION_PROFILE", "unknown")
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    with caplog.at_level(logging.WARNING, logger=assets_utils.logger.name):
        assert assets_utils._resolve_asset_root() == "https://example.com/kit-assets"

    assert "no asset region profile named 'unknown'" in caplog.text


def test_asset_root_environment_override_strips_windows_separator(monkeypatch):
    """Test the documented Windows form of the environment override."""
    monkeypatch.setenv("ISAACSIM_ASSET_ROOT", "C:\\assets\\Assets\\Isaac\\X.Y\\")
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    assert assets_utils._resolve_asset_root() == "C:\\assets\\Assets\\Isaac\\X.Y"


def test_asset_root_ignores_empty_environment_override(monkeypatch):
    """Test an empty override falls back, matching when ``isaacsim.storage.native`` skips it."""
    monkeypatch.setenv("ISAACSIM_ASSET_ROOT", "")
    monkeypatch.delenv("ISAACSIM_ASSET_REGION_PROFILE", raising=False)
    monkeypatch.setattr(assets_utils, "_parse_kit_asset_root", lambda: "https://example.com/kit-assets")

    assert assets_utils._resolve_asset_root() == "https://example.com/kit-assets"


def test_kit_asset_root_prefers_default_setting(tmp_path, monkeypatch):
    """Test the experience-file fallback reads the setting that Isaac Sim resolves."""
    kit_file = tmp_path / "isaaclab.python.kit"
    kit_file.write_text(
        "[settings]\n"
        'persistent.isaac.asset_root.default = "https://example.com/default-assets"\n'
        'persistent.isaac.asset_root.cloud = "https://example.com/cloud-assets"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(assets_utils, "_KIT_EXPERIENCE_PATH", str(kit_file))

    assert assets_utils._parse_kit_asset_root() == "https://example.com/default-assets"


def test_kit_asset_root_falls_back_to_cloud_setting(tmp_path, monkeypatch):
    """Test the experience-file fallback still reads legacy files without a default setting."""
    kit_file = tmp_path / "isaaclab.python.kit"
    kit_file.write_text(
        '[settings]\npersistent.isaac.asset_root.cloud = "https://example.com/cloud-assets"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(assets_utils, "_KIT_EXPERIENCE_PATH", str(kit_file))

    assert assets_utils._parse_kit_asset_root() == "https://example.com/cloud-assets"


def test_exported_asset_root_constants_follow_environment_override(monkeypatch):
    """Test the exported constants, not just the resolver, honor the environment override."""
    try:
        # patch in a nested context so leaving it cannot revert patches owned by other fixtures
        with monkeypatch.context() as patched_env:
            patched_env.setenv("ISAACSIM_ASSET_ROOT", "/tmp/isaacsim_assets/Assets/Isaac/X.Y")
            module = importlib.reload(assets_utils)

            assert module.NUCLEUS_ASSET_ROOT_DIR == "/tmp/isaacsim_assets/Assets/Isaac/X.Y"
            assert module.ISAAC_NUCLEUS_DIR == "/tmp/isaacsim_assets/Assets/Isaac/X.Y/Isaac"
            assert module.ISAACLAB_NUCLEUS_DIR == "/tmp/isaacsim_assets/Assets/Isaac/X.Y/Isaac/IsaacLab"
    finally:
        # the context restored the caller's environment, so a suite run with a real
        # ISAACSIM_ASSET_ROOT keeps resolving to it
        importlib.reload(assets_utils)


def test_exported_asset_root_constants_follow_china_storage_profile(monkeypatch):
    """Test kitless asset constants follow the selected China asset region profile."""
    try:
        with monkeypatch.context() as patched_env:
            patched_env.delenv("ISAACSIM_ASSET_ROOT", raising=False)
            patched_env.setenv("ISAACSIM_ASSET_REGION_PROFILE", "china")
            module = importlib.reload(assets_utils)

            root = "https://simready-cn.s3.oss-cn-shanghai.aliyuncs.com/Assets/Isaac/6.3"
            assert root == module.NUCLEUS_ASSET_ROOT_DIR
            assert f"{root}/Isaac" == module.ISAAC_NUCLEUS_DIR
            assert f"{root}/Isaac/IsaacLab" == module.ISAACLAB_NUCLEUS_DIR
    finally:
        importlib.reload(assets_utils)


class _AssetServer:
    """Serve a directory over local HTTP with ETags, recording the requests it answers."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.requests: list[tuple[str, str]] = []
        self.validators: dict[str, str] = {}
        """Validator mode of a URL path: ``"weak"`` or ``"none"``; others get a strong ETag."""
        self.failing: set[str] = set()
        """URL paths whose downloads fail with a server error."""
        server = self

        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args):
                super().__init__(*args, directory=directory)

            def log_message(self, format: str, *args: object) -> None:
                pass

            def send_head(self):
                self.path = self.path.partition("?")[0]
                server.requests.append((self.command, self.path))
                if self.command == "GET" and self.path in server.failing:
                    self.send_error(500)
                    return None
                return super().send_head()

            def end_headers(self):
                file = Path(self.translate_path(self.path))
                mode = server.validators.get(self.path, "strong")
                if file.is_file() and mode != "none":
                    with file.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    self.send_header("ETag", f'W/"{digest}"' if mode == "weak" else f'"{digest}"')
                super().end_headers()

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._httpd.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def downloads(self, name: str | None = None) -> int:
        """Number of downloads answered, of the file ``name`` or of all files."""
        return sum(method == "GET" and name in (None, path.lstrip("/")) for method, path in self.requests)

    def stop(self) -> None:
        """Become unreachable."""
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    """Isolate the asset cache: an empty cache directory, and no files retrieved by other tests."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assets_utils._files.cache_clear()
    yield assets_utils._files().root
    assets_utils._files().close()
    assets_utils._files.cache_clear()


@pytest.fixture
def asset_server(tmp_path):
    """Serve the files of a directory over local HTTP with strong ETags."""
    served = tmp_path / "served"
    served.mkdir()
    server = _AssetServer(served)
    yield server
    server.stop()


def test_check_file_path_nucleus(isolated_cache):
    """Test checking a file path on the Nucleus server."""
    # robot file path
    usd_path = f"{assets_utils.ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd"
    # check file path
    assert assets_utils.check_file_path(usd_path) == 2


def test_check_file_path_invalid(isolated_cache):
    """Test checking an invalid file path."""
    # robot file path
    usd_path = f"{assets_utils.ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_xyz.usd"
    # check file path
    assert assets_utils.check_file_path(usd_path) == 0


def test_single_file_access_never_walks_usd(isolated_cache, asset_server, tmp_path):
    """Even an explicit download must preserve the bytes and leave dependencies to the USD resolver."""
    source = asset_server.directory / "robot.usda"
    data = b'#usda 1.0\n(subLayers = [@./base.usda@])\ndef Shader "Mat" {\n asset file = @texture.<UDIM>.png@\n}\n'
    source.write_bytes(data)
    with assets_utils.lease_file_path(str(source)) as local:
        assert local == assets_utils.retrieve_file_path(str(source)) == str(source)
    assert not isolated_cache.exists()
    url = f"{asset_server.url}/robot.usda"
    assert Path(assets_utils.retrieve_file_path(url)).read_bytes() == data
    assert Path(assets_utils.retrieve_file_path(url, str(tmp_path / "saved"))).read_bytes() == data
    assert {path for _, path in asset_server.requests} == {"/robot.usda"}


@pytest.mark.skipif(importlib.util.find_spec("ovstorage_usd_resolver") is None, reason="requires the host USD resolver")
def test_remote_reference_composes_with_host_resolver(asset_server, tmp_path):
    """The host routes an authored URI and its relative sublayer through OVStorage."""
    (asset_server.directory / "robot.usda").write_text(
        '#usda 1.0\n(defaultPrim = "Robot"\n subLayers = [@./base.usda@])\ndef Xform "Robot" {}\n'
    )
    (asset_server.directory / "base.usda").write_text('#usda 1.0\nover "Robot" {\n def Xform "Base" {}\n}\n')
    config = tmp_path / "ovstorage.toml"
    config.write_text(
        '[ovstorage]\nroot = "http"\n[ovstorage.layers.http]\n[[ovstorage.connections]]\nbackend_kind = "http"\n'
        f'config = {{ root_url = "{asset_server.url}/", prefix = "http://assets.invalid/" }}\n'
    )
    # Registration must precede the interpreter's first use of Ar.
    script = """
import sys, ovstorage, ovstorage_usd_resolver
with ovstorage_usd_resolver.Runtime(sys.argv[1], plugin_directory=ovstorage.bundled_plugins_dir()) as runtime:
    from isaaclab.sim import utils
    with runtime.bind():
        stage = utils.create_new_stage(set_current=False)
    url = "http://assets.invalid/robot.usda"
    utils.add_usd_reference("/Robot", url, stage=stage)
    assert utils.get_usd_references("/Robot", stage=stage) == [url]
    assert stage.GetPrimAtPath("/Robot/Base").IsValid()
    assert not stage.GetCompositionErrors()
"""
    subprocess.run([sys.executable, "-c", script, str(config)], check=True, timeout=30)
    assert {path for _, path in asset_server.requests} >= {"/robot.usda", "/base.usda"}


@pytest.mark.parametrize("validator", ["strong", "weak", "none"])
def test_retrievals_are_checked_against_the_server(isolated_cache, asset_server, tmp_path, monkeypatch, validator):
    """Checked files are reused while the server holds them; others are downloaded again. No staging file is left."""
    spool = tmp_path / "spool"
    spool.mkdir()
    # OVStorage stages downloads in the system temporary directory
    monkeypatch.setenv("TMPDIR", str(spool))
    asset_server.validators["/robot.urdf"] = validator
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    url = f"{asset_server.url}/robot.urdf"

    first = assets_utils.retrieve_file_path(url)
    assert Path(first).name == "robot.urdf" and Path(first).read_text() == "<robot/>"
    (asset_server.directory / "robot.urdf").write_text('<robot name="changed"/>')
    requests_before = len(asset_server.requests)
    assert assets_utils.retrieve_file_path(url) == first
    assert len(asset_server.requests) == requests_before

    changed = assets_utils.retrieve_file_path(url, force_download=True)
    assert Path(changed).read_text() == '<robot name="changed"/>'
    # a file lent earlier keeps its contents until the process exits
    assert Path(first).read_text() == "<robot/>"
    with assets_utils.lease_file_path(url) as local:
        assert Path(local).read_text() == '<robot name="changed"/>'
    if validator != "strong":
        assert not Path(local).exists()
    assert assets_utils.read_file(url).read() == b'<robot name="changed"/>'
    assert asset_server.downloads("robot.urdf") == (2 if validator == "strong" else 4)
    assets_utils._files().close()
    assert not Path(first).exists() and not Path(changed).exists()
    assert list(spool.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="reads the peak resident set size of a Linux process")
def test_downloads_stream_to_disk(isolated_cache, asset_server):
    """Retrieving an uncached file does not hold it in memory."""
    size = 256 << 20
    (asset_server.directory / "policy.pt").write_bytes(os.urandom(size))
    # VmHWM is the peak of this process's own memory; ru_maxrss would include this test process's peak
    script = (
        "import sys\n"
        "import isaaclab.utils.assets as assets_utils\n"
        "def peak():\n"
        "    return next(int(line.split()[1]) for line in open('/proc/self/status') if line.startswith('VmHWM:'))\n"
        # build the stacks before measuring
        "assets_utils.check_file_path(sys.argv[1])\n"
        "before = peak()\n"
        "assets_utils.retrieve_file_path(sys.argv[1])\n"
        "print(peak() - before)\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script, f"{asset_server.url}/policy.pt"],
        capture_output=True,
        text=True,
        timeout=120,
        env=os.environ,
    )
    peak_growth = int(result.stdout.splitlines()[-1]) * 1024
    assert peak_growth < size / 2, f"peak resident set size grew by {peak_growth >> 20} MiB"


def test_a_file_the_server_deleted_is_not_served(isolated_cache, asset_server):
    """A remote file the reachable server reports missing is missing, though an earlier version is cached."""
    (asset_server.directory / "policy.pt").write_bytes(b"weights")
    url = f"{asset_server.url}/policy.pt"
    assets_utils.read_file(url)
    (asset_server.directory / "policy.pt").unlink()

    assert assets_utils.check_file_path(url) == 0
    for retrieve in (assets_utils.retrieve_file_path, assets_utils.read_file):
        with pytest.raises(FileNotFoundError):
            retrieve(url)


def test_cached_files_stay_available_while_the_server_is_unreachable(isolated_cache, asset_server, tmp_path):
    """Availability checks never download; only cached files from the same host work offline."""
    (asset_server.directory / "warm.pt").write_bytes(b"weights")
    (asset_server.directory / "cold.pt").write_bytes(b"other")
    warm, cold = f"{asset_server.url}/warm.pt", f"{asset_server.url}/cold.pt"
    assets_utils.read_file(warm)
    assert assets_utils.check_file_path(cold) == 2
    assert asset_server.downloads("cold.pt") == 0
    # another server exposing the same path does not share the cached copy
    other = _AssetServer(tmp_path)
    other.stop()

    asset_server.stop()
    assert assets_utils.check_file_path(warm) == 2
    assert Path(assets_utils.retrieve_file_path(warm)).read_bytes() == b"weights"
    assert assets_utils.read_file(warm).read() == b"weights"
    assert assets_utils.check_file_path(cold) == 0
    assert assets_utils.check_file_path(f"{other.url}/warm.pt") == 0
    with pytest.raises(RuntimeError):
        assets_utils.retrieve_file_path(cold)


def test_concurrent_retrievals_download_a_file_once(isolated_cache, asset_server):
    """Concurrent retrievals of an uncached file share one download and one local file."""
    (asset_server.directory / "scene.usd").write_bytes(b"#usda 1.0\n")
    start = threading.Barrier(2)

    def retrieve(_) -> str:
        start.wait()
        return assets_utils.retrieve_file_path(f"{asset_server.url}/scene.usd")

    with ThreadPoolExecutor(max_workers=2) as executor:
        retrieved = list(executor.map(retrieve, range(2)))

    assert retrieved[0] == retrieved[1]
    assert asset_server.downloads("scene.usd") == 1


def test_open_leases_keep_their_files_in_the_cache(isolated_cache, asset_server, monkeypatch):
    """Independent reads still hit the cache under pressure for every revision held by an open lease."""
    monkeypatch.setattr(assets_utils, "_MAX_CACHE_BYTES", 3000)
    policy = asset_server.directory / "policy.pt"
    policy.write_bytes(b"weights")
    url = f"{asset_server.url}/policy.pt"
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    fillers = []

    def read(name: str) -> None:
        assets_utils.read_file(f"{asset_server.url}/{name}")

    def fill_cache() -> None:
        # more distinct 1000-byte files than the cache keeps besides the files of open leases
        for _ in range(4):
            fillers.append(f"filler{len(fillers)}")
            (asset_server.directory / fillers[-1]).write_bytes(bytes([len(fillers)]) * 1000)
            read(fillers[-1])

    assets_utils.retrieve_file_path(url)
    # borrowing the cached copy again releases the duplicate delegate, not the one holding the copy
    assets_utils.retrieve_file_path(url, force_download=True)
    with assets_utils.lease_file_path(f"{asset_server.url}/robot.urdf"):
        fill_cache()
        read("policy.pt")
        read("robot.urdf")
        assert asset_server.downloads("policy.pt") == asset_server.downloads("robot.urdf") == 1

    policy.write_bytes(b"updated")
    assets_utils.retrieve_file_path(url, force_download=True)
    fill_cache()
    read("robot.urdf")
    assert asset_server.downloads("robot.urdf") == 2
    # Switching the server back makes the old revision independently queryable again.
    assert assets_utils.read_file(url).read() == b"updated"
    policy.write_bytes(b"weights")
    assert assets_utils.read_file(url).read() == b"weights"
    assert asset_server.downloads("policy.pt") == 2

    assets_utils._files().close()
    assets_utils._files.cache_clear()
    fill_cache()
    read("policy.pt")
    assert asset_server.downloads("policy.pt") == 3


def test_presenting_a_file_never_writes_over_a_cached_copy(isolated_cache, asset_server):
    """Sources that share a local path, such as URLs differing in their query, are presented side by side."""
    file = asset_server.directory / "robot.urdf"
    file.write_text("<robot/>")
    url = f"{asset_server.url}/robot.urdf"
    cached = assets_utils.retrieve_file_path(url)
    file.write_text('<robot name="other"/>')
    other = assets_utils.retrieve_file_path(f"{url}?revision=2")
    assert other != cached and Path(other).read_text() == '<robot name="other"/>'
    assert Path(cached).read_text() == "<robot/>"


def test_a_file_that_cannot_be_presented_is_released(isolated_cache, asset_server, tmp_path, monkeypatch):
    """A failed presentation releases its delegate immediately, even while the lease stays open."""
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    first = Path(assets_utils.retrieve_file_path(f"{asset_server.url}/robot.urdf"))
    (first.parent / "nested").touch()
    (asset_server.directory / "nested").mkdir()
    (asset_server.directory / "nested/other.urdf").write_text("<robot/>")
    asset_server.validators["/nested/other.urdf"] = "weak"
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setenv("TMPDIR", str(spool))
    with pytest.raises(FileExistsError):
        assets_utils.retrieve_file_path(f"{asset_server.url}/nested/other.urdf")
    assert not list(spool.iterdir())


def test_download_dir_copies_are_independent_and_kept_while_current(isolated_cache, asset_server, tmp_path, caplog):
    """Copies saved in a download directory are the caller's own files, refreshed only when the server's differs."""
    (asset_server.directory / "policy.pt").write_bytes(b"weights v1")
    url = f"{asset_server.url}/policy.pt"
    download_dir = tmp_path / "downloads"

    saved = assets_utils.retrieve_file_path(url, str(download_dir))
    assert Path(saved).is_relative_to(download_dir) and Path(saved).read_bytes() == b"weights v1"
    # an independent file: writing it changes neither the cache nor files lent from it
    assert Path(saved).stat().st_nlink == 1
    assert (
        assets_utils.unmirror_file_path(saved) == url and assets_utils.unmirror_file_path(saved, leased_only=True) == ""
    )
    inode = Path(saved).stat().st_ino
    assert assets_utils.retrieve_file_path(url, str(download_dir)) == saved
    # a saved path passed back stays in its download directory
    assert assets_utils.retrieve_file_path(saved) == saved
    assert Path(saved).stat().st_ino == inode
    assert assets_utils.retrieve_file_path(saved, force_download=True) == saved
    assert Path(saved).read_bytes() == b"weights v1"

    (asset_server.directory / "policy.pt").write_bytes(b"weights v2")
    assert Path(assets_utils.retrieve_file_path(saved)).read_bytes() == b"weights v2"
    assert asset_server.downloads("policy.pt") == 2

    # a download that fails while the server answers is an error, not a reason to keep the saved copy
    (asset_server.directory / "policy.pt").write_bytes(b"weights v3")
    asset_server.failing.add("/policy.pt")
    with pytest.raises(RuntimeError):
        assets_utils.retrieve_file_path(saved)
    asset_server.failing.clear()

    # a saved copy the cache cannot serve is used while the server cannot be reached
    asset_server.validators["/config.yaml"] = "weak"
    (asset_server.directory / "config.yaml").write_text("gains: 1")
    config = assets_utils.retrieve_file_path(f"{asset_server.url}/config.yaml", str(download_dir))
    asset_server.stop()
    assert Path(assets_utils.retrieve_file_path(url, str(download_dir))).read_bytes() == b"weights v2"
    with caplog.at_level(logging.WARNING, logger=assets_utils.logger.name):
        assert assets_utils.retrieve_file_path(config) == config
    assert "may be out of date" in caplog.text


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_process_forked_after_first_use_neither_accesses_nor_releases_assets(isolated_cache, asset_server):
    """A child forked after remote assets were accessed fails instead of hanging, even on a lock another thread held
    during the fork, and leaves the parent's files."""
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    lent = assets_utils.retrieve_file_path(f"{asset_server.url}/robot.urdf")
    parent = assets_utils._files()
    held, release = threading.Event(), threading.Event()

    def hold_the_cache_lock():
        with parent.lock:
            held.set()
            release.wait()

    def child():
        parent.close()
        with pytest.raises(RuntimeError, match="fork"):
            assets_utils.retrieve_file_path(f"{asset_server.url}/robot.urdf")

    threading.Thread(target=hold_the_cache_lock, daemon=True).start()
    worker = multiprocessing.get_context("fork").Process(target=child)
    try:
        assert held.wait(timeout=10)
        worker.start()
    finally:
        release.set()
    worker.join(timeout=30)
    if worker.is_alive():
        worker.kill()
        worker.join()
        pytest.fail("the forked process hung")
    assert worker.exitcode == 0
    assert Path(lent).read_text() == "<robot/>"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_a_process_forked_before_first_use_lends_files_of_its_own(isolated_cache, asset_server):
    """An early worker keeps its files through parent cleanup and releases them at normal worker exit."""
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    script = (
        "import multiprocessing, sys\n"
        "from pathlib import Path\n"
        "import isaaclab.utils.assets as assets_utils\n"
        "owner = assets_utils._files()\n"
        "parent, child = multiprocessing.Pipe()\n"
        "def borrow():\n"
        "    path = assets_utils.retrieve_file_path(sys.argv[1])\n"
        "    child.send(path)\n"
        "    child.recv()\n"
        "    assert Path(path).read_text() == '<robot/>'\n"
        "worker = multiprocessing.get_context('fork').Process(target=borrow)\n"
        "worker.start()\n"
        "child.close()\n"
        "path = parent.recv()\n"
        "owner.close()\n"
        "parent.send(True)\n"
        "worker.join()\n"
        "assert worker.exitcode == 0 and not Path(path).exists()\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script, f"{asset_server.url}/robot.urdf"],
        capture_output=True,
        text=True,
        timeout=60,
        env=os.environ,
    )
    assert result.returncode == 0, result.stderr


def test_only_abandoned_borrows_need_recovery(isolated_cache, asset_server, tmp_path):
    """Normal exit releases borrowed names; a later session reclaims abandoned ones and leaves saves alone."""
    (asset_server.directory / "robot.urdf").write_text("<robot/>")
    url = f"{asset_server.url}/robot.urdf"
    alive = assets_utils.retrieve_file_path(url)
    script = """
import os, sys
from isaaclab.utils.assets import retrieve_file_path
print(retrieve_file_path(sys.argv[1]), flush=True)
if len(sys.argv) == 2:
    os._exit(0)
print(retrieve_file_path(sys.argv[1], sys.argv[2]))
"""
    command = [sys.executable, "-c", script, url]
    killed = Path(subprocess.check_output(command, text=True, timeout=60).splitlines()[-1])
    assert killed.exists()
    output = subprocess.check_output([*command, str(tmp_path / "saved")], text=True, timeout=60)
    normal, saved = output.splitlines()[-2:]
    assert not killed.exists() and not Path(normal).exists()
    assert Path(saved).read_text() == "<robot/>"
    assert Path(alive).read_text() == "<robot/>"


def test_region_profile_reads_through_its_cdn(isolated_cache, asset_server, monkeypatch):
    """Test an asset region profile's object-storage endpoint is read through its CDN, selected or not."""
    (asset_server.directory / "Assets").mkdir()
    (asset_server.directory / "Assets" / "robot.usda").write_text('#usda 1.0\ndef Xform "Robot" {}\n')
    profile = {
        "asset_root": "https://bucket.invalid/Assets",
        "endpoint": "bucket.invalid",
        "cdn_url": f"{asset_server.url}/",
    }
    monkeypatch.setitem(assets_utils._STORAGE_PROFILES, "test", profile)

    assert assets_utils.read_file("https://bucket.invalid/Assets/robot.usda").read().startswith(b"#usda 1.0")


@pytest.mark.parametrize(
    "path",
    [
        "/home/user/assets/example.usd",
        "Materials/dex_cube_mod.png",
        "OmniPBR.mdl",
        "",
        # an ordinary local layout is not read as a cache layout because of a directory name;
        # ``Omniverse`` is where Omniverse puts user projects by default
        "C:/Users/user/Omniverse/MyProject/scene.usd",
        "/data/omniverse/assets/robot.usd",
        "/mnt/nfs/OMNIVERSE/Library/Wood/oak.mdl",
        "/home/user/projects/https/site/logo.png",
    ],
)
def test_unmirror_file_path_leaves_paths_outside_the_cache_unclaimed(isolated_cache, path):
    """Test a locally authored asset path is not mistaken for a cached remote copy."""
    assert assets_utils.unmirror_file_path(path) == ""


def test_unmirror_file_path_recognises_a_copy_reported_with_forward_slashes(isolated_cache, asset_server, tmp_path):
    """Test a copy is recognised when USD reports it with forward slashes, as it does on Windows."""
    (asset_server.directory / "robot.usda").write_text("#usda 1.0\n")
    url = f"{asset_server.url}/robot.usda"
    saved = assets_utils.retrieve_file_path(url, str(tmp_path / "downloads"))
    lent = assets_utils.retrieve_file_path(url)

    for path in (saved, lent):
        assert assets_utils.unmirror_file_path(path.replace(os.sep, "/")) == url


def test_newton_asset_dir_uses_environment_override(tmp_path, monkeypatch):
    """Test that the Newton asset directory is defined from the environment."""
    repo_dir = tmp_path / "newton-assets"
    monkeypatch.setenv("NEWTON_ASSET_DIR", str(repo_dir))

    try:
        module = importlib.reload(assets_utils)
        assert str(repo_dir) == module.NEWTON_ASSET_DIR
    finally:
        monkeypatch.delenv("NEWTON_ASSET_DIR", raising=False)
        importlib.reload(assets_utils)


# -- SimReady USD-Search asset resolution.


def test_simready_search_maps_arguments_and_paths(monkeypatch):
    """Size, mass and features become service fields; hits keep service order under the asset root."""
    requests_sent = []
    hits = [{"source": {"path": f"/Assets/Isaac/6.3/Isaac/SimReady/{name}.usd"}} for name in ("B/b", "A/a")]

    def fake_post(url, json, timeout):
        requests_sent.append((url, json))
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"hits": hits})

    monkeypatch.setattr(requests, "post", fake_post)
    paths = assets_utils.search_simready_usd_paths(
        query="mug", size_range=(0.02, 0.15), mass_range=(0.005, 3.0), features=["F3"], exclude_features=["F4"], limit=2
    )
    assert paths == [f"{assets_utils.ISAAC_NUCLEUS_DIR}/SimReady/{name}.usd" for name in ("B/b", "A/a")]
    url, request = requests_sent[0]
    assert url.endswith("/search_hybrid") and request["limit"] == 2 and request["search_path"] == "/Isaac/SimReady/"
    assert request["hybrid_text_query"] == "mug" and "vector_queries" not in request
    assert [request[f"{bound}_bbox_{axis}"] for axis in "xyz" for bound in ("min", "max")] == [0.02, 0.15] * 3
    assert request["filter_by_properties_numeric"] == "simready_metadata_mass>=0.005,simready_metadata_mass<=3.0"
    assert request["filter_by_properties"] == "*validation__validated_features__*__F3__passed=~True"
    assert request["exclude_filter_by_properties"] == "*validation__validated_features__*__F4__passed=~True"
