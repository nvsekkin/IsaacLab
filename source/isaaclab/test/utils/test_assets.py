# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import functools
import gc
import hashlib
import http.server
import importlib
import logging
import os
import subprocess
import sys
import threading
import tracemalloc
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

            root = "https://simready-cn.s3.oss-cn-shanghai.aliyuncs.com/Assets/Isaac/6.2"
            assert root == module.NUCLEUS_ASSET_ROOT_DIR
            assert f"{root}/Isaac" == module.ISAAC_NUCLEUS_DIR
            assert f"{root}/Isaac/IsaacLab" == module.ISAACLAB_NUCLEUS_DIR
    finally:
        importlib.reload(assets_utils)


def test_check_file_path_nucleus():
    """Test checking a file path on the Nucleus server."""
    # robot file path
    usd_path = f"{assets_utils.ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/Legacy/panda_instanceable.usd"
    # check file path
    assert assets_utils.check_file_path(usd_path) == 2


def test_check_file_path_invalid():
    """Test checking an invalid file path."""
    # robot file path
    usd_path = f"{assets_utils.ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_xyz.usd"
    # check file path
    assert assets_utils.check_file_path(usd_path) == 0


@pytest.mark.parametrize("remote", [False, True], ids=["local", "remote"])
def test_localized_usd_preserves_material_resource_anchors(asset_cache, monkeypatch, remote):
    """MDL modules and sparse UDIM tiles retain their source, not a partial mirror."""
    from pxr import Sdf, Usd, UsdShade

    layer = (
        f'#usda 1.0\n(subLayers = [@{_REMOTE_URL}@])\ndef Shader "Material" {{\n'
        " asset info:mdl:sourceAsset = @./material.mdl@\n asset unresolved = @./missing.mdl@\n"
        " asset inputs:file = @texture.<UDIM>.png@\n}\n"
    )
    module = 'mdl 1.7;\nimport ::anno::*;\nexport material example() [[anno::description("wood.png")]] = material();\n'
    payloads = {"scene.usda": layer, "material.mdl": module, "texture.1002.png": "tile", "texture.1004.png": "tile"}
    for name, data in payloads.items():
        (asset_cache / name).write_text(data)
    assert assets_utils.retrieve_file_path(str(asset_cache / "material.mdl")) == str(asset_cache / "material.mdl")

    payloads = {f"https://example.com/{name}": data for name, data in payloads.items()}
    payloads[_REMOTE_URL] = '#usda 1.0\ndef Xform "Remote" {}\n'
    _serve(monkeypatch, payloads)
    source = "https://example.com/scene.usda" if remote else str(asset_cache / "scene.usda")
    result = assets_utils.retrieve_file_path(source)
    assert result != source
    stage = Usd.Stage.Open(result)
    material = stage.GetPrimAtPath("/Material")
    directory = "https://example.com" if remote else str(asset_cache)
    assert material.GetAttribute("info:mdl:sourceAsset").Get().path == f"{directory}/material.mdl"
    assert material.GetAttribute("unresolved").Get().path == f"{directory}/missing.mdl"
    assert material.GetAttribute("inputs:file").Get().path == f"{directory}/texture.<UDIM>.png"
    if not remote:
        layer = Sdf.Layer.FindOrOpen(str(asset_cache / "scene.usda"))
        tiles = UsdShade.UdimUtils.ResolveUdimTilePaths("texture.<UDIM>.png", layer)
        assert [tile for _, tile in tiles] == ["1002", "1004"]


def test_resolve_reference_url_treats_windows_drive_as_local_path():
    """Resolve a relative dependency beside a local Windows layer instead of constructing a URL."""
    assert assets_utils._resolve_reference_url(r"C:\assets\scene.usda", "robot.usda") == r"C:\assets\robot.usda"


_REMOTE_URL = "https://example.com/Assets/Isaac/Robots/example.usd"


@pytest.fixture
def asset_cache(tmp_path, monkeypatch):
    """Isolate the local asset cache: an empty cache directory and no state from other tests."""
    cache_home = tmp_path / "xdg_cache"
    temp_home = tmp_path / "temp_dir"
    temp_home.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    monkeypatch.setenv("LOCALAPPDATA", str(cache_home))
    monkeypatch.setattr(assets_utils.tempfile, "gettempdir", lambda: str(temp_home))
    monkeypatch.setattr(assets_utils, "_OVSTORAGE_STACKS", {})
    monkeypatch.setattr(assets_utils, "_LEASED_SOURCES", {})
    monkeypatch.setattr(assets_utils, "_SAVED_SOURCES", {})
    return tmp_path


def _serve(monkeypatch, payloads: dict[str, bytes | str | None]) -> None:
    """Fake the asset server: ``payloads`` maps a URL to its bytes/text (``None`` = absent)."""
    monkeypatch.setattr(assets_utils, "_remote_exists", lambda url: payloads.get(url) is not None)

    def fake_read(url, *, force_download: bool = False, lease: bool = False):
        data = payloads.get(url)
        if data is None:
            raise FileNotFoundError(url)
        return data.encode() if isinstance(data, str) else data

    monkeypatch.setattr(assets_utils, "_remote_read", fake_read)


@pytest.mark.parametrize("layout", ["direct", "nested", "remote", "package"])
def test_local_usd_mirrors_remote_sublayer_without_editing_source(asset_cache, monkeypatch, layout):
    """Compose local and remote dependency chains without editing the authored layers."""
    from pxr import Sdf, Usd

    layers = {
        "local.usda": '#usda 1.0\ndef Shader "local" {\n asset info:mdl:sourceAsset = @OmniPBR.mdl@\n}\n',
        "robot.usda": f"#usda 1.0\n(subLayers = [@{_REMOTE_URL}@, @local.usda@])\n",
        "scene.usda": "#usda 1.0\n(subLayers = [@robot.usda@])\n",
    }
    for name, content in layers.items():
        (asset_cache / name).write_text(content, encoding="utf-8")
    root_url = "https://example.com/scene.usda"
    payloads: dict[str, bytes | str | None] = {
        _REMOTE_URL: '#usda 1.0\ndef Xform "cartpole" {}\n',
        root_url: layers["robot.usda"],
        "https://example.com/local.usda": layers["local.usda"],
    }
    source = {"direct": str(asset_cache / "robot.usda"), "nested": str(asset_cache / "scene.usda"), "remote": root_url}
    if layout == "package":
        source[layout] = _REMOTE_URL + "z"
        package_path = asset_cache / "scene.usdz"
        package_root = asset_cache / "package.usda"
        package_root.write_text('#usda 1.0\n(subLayers = [@local.usda@])\ndef Xform "cartpole" {}\n')
        with Sdf.ZipFileWriter.CreateNew(str(package_path)) as package:
            package.AddFile(str(package_root), "package.usda")
            package.AddFile(str(asset_cache / "local.usda"), "local.usda")
        payloads[source[layout]] = package_path.read_bytes()
    _serve(monkeypatch, payloads)
    resolved_path = assets_utils.retrieve_file_path(source[layout])
    stage = Usd.Stage.Open(resolved_path)
    assert stage.GetPrimAtPath("/cartpole").IsValid()
    assert stage.GetPrimAtPath("/local").IsValid()
    assert stage.GetPrimAtPath("/local").GetAttribute("info:mdl:sourceAsset").Get().path == "OmniPBR.mdl"
    assert {name: (asset_cache / name).read_text(encoding="utf-8") for name in layers} == layers
    if layout == "package":
        assert Path(resolved_path).read_bytes() == payloads[source[layout]]
    for path in (resolved_path, source[layout]):
        stage = Usd.Stage.Open(assets_utils.retrieve_file_path(path))
        assert all(stage.GetPrimAtPath("/" + name).IsValid() for name in ("cartpole", "local"))
        assert not stage.GetCompositionErrors()


def test_local_usd_preserves_search_paths_and_relative_sublayers(asset_cache, monkeypatch):
    """Resolve in context without requiring an unavailable, unselected variant."""
    from pxr import Ar, Sdf, Usd

    source_dir = asset_cache / "source"
    search_dir = asset_cache / "search"
    source_dir.mkdir()
    search_dir.mkdir()
    source = source_dir / "scene.usda"
    source.write_text("#usda 1.0\n(subLayers = [@robot.usda@, @./child.usda@])\n", encoding="utf-8")
    (source_dir / "child.usda").write_text('#usda 1.0\ndef Xform "child" {}\n')
    layer = Sdf.Layer.FindOrOpen(str(source))
    prim = Sdf.PrimSpec(layer, "Variants", Sdf.SpecifierDef, "Xform")
    variants = Sdf.VariantSetSpec(prim, "model")
    Sdf.VariantSpec(variants, "available")
    missing = Sdf.VariantSpec(variants, "missing")
    missing.primSpec.referenceList.prependedItems = [Sdf.Reference("missing.usda")]
    prim.variantSetNameList.prependedItems = ["model"]
    prim.variantSelections["model"] = "available"
    layer.Save()
    _serve(monkeypatch, {_REMOTE_URL: '#usda 1.0\ndef Xform "remote" {}\n'})
    for name in ("first", "second"):
        directory = search_dir / name
        directory.mkdir()
        (directory / "robot.usda").write_text(f'#usda 1.0\n(subLayers = [@{_REMOTE_URL}@])\ndef Xform "{name}" {{}}\n')
        context = Ar.ResolverContext(Ar.DefaultResolverContext([str(directory), str(source_dir)]))
        with Ar.ResolverContextBinder(context):
            resolved_path = assets_utils.retrieve_file_path(source.name)
            resolved_stage = Usd.Stage.Open(resolved_path, context)
            assert all(resolved_stage.GetPrimAtPath("/" + prim).IsValid() for prim in (name, "child", "remote"))
            assert not resolved_stage.GetCompositionErrors()

    # Neither the old files nor the resolver context change when nearer files become available.
    (source_dir / "robot.usda").write_text('#usda 1.0\ndef Xform "nearer" {}\n')
    (source_dir / "missing.usda").write_text('#usda 1.0\n(defaultPrim = "Root")\ndef Xform "Root" {\n int found = 1\n}')
    with Ar.ResolverContextBinder(context):
        resolved_stage = Usd.Stage.Open(assets_utils.retrieve_file_path(resolved_path), context)
        assert resolved_stage.GetPrimAtPath("/nearer").IsValid()
        variant = resolved_stage.GetPrimAtPath("/Variants")
        variant.GetVariantSet("model").SetVariantSelection("missing")
        assert variant.GetAttribute("found").Get() == 1
        assert not resolved_stage.GetCompositionErrors()


@pytest.mark.parametrize("failure", ["transfer", "missing"])
@pytest.mark.parametrize("force_download", [False, True])
def test_retrieve_file_path_retries_incomplete_tree(asset_cache, http_assets, monkeypatch, failure, force_download):
    """Retry failed or unavailable dependencies; forced downloads also refresh cached content."""
    from pxr import Usd

    served, root_url = http_assets
    scene_url = f"{root_url}/scene.usda"
    child_path = served / "child.usda"
    (served / "scene.usda").write_text("#usda 1.0\n(subLayers = [@./child.usda@])\n")

    if failure == "transfer":
        child_path.write_text('#usda 1.0\ndef Xform "child" {}\n')
        original_read = assets_utils._remote_read

        def fail_child_once(url, **kwargs):
            if url.endswith("/child.usda"):
                raise RuntimeError("transfer failed")
            return original_read(url, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(assets_utils, "_remote_read", fail_child_once)
            with pytest.raises(RuntimeError):
                assets_utils.retrieve_file_path(scene_url, str(asset_cache / "saved"))
        first = scene_url
    else:
        first = assets_utils.retrieve_file_path(scene_url, str(asset_cache / "saved"))
        child_path.write_text('#usda 1.0\ndef Xform "child" {}\n')

    if force_download:
        (served / "scene.usda").write_text('#usda 1.0\n(subLayers = [@./child.usda@])\ndef Xform "updated" {}\n')
    resolved = assets_utils.retrieve_file_path(first, force_download=force_download)
    stage = Usd.Stage.Open(resolved)
    assert stage.GetPrimAtPath("/child").IsValid()
    if force_download:
        assert stage.GetPrimAtPath("/updated").IsValid()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    requests: list[tuple[str, str]]

    def do_GET(self):
        self.requests.append(("GET", self.path))
        super().do_GET()

    def do_HEAD(self):
        self.requests.append(("HEAD", self.path))
        super().do_HEAD()

    def end_headers(self):
        target = Path(self.translate_path(self.path))
        if target.is_file():
            digest = hashlib.sha256(target.read_bytes()).hexdigest()[:16]
            self.send_header("ETag", f'"{digest}"')
        super().end_headers()

    def log_message(self, format, *args):
        pass


@pytest.fixture
def http_assets(tmp_path):
    """Serve a directory over local HTTP with strong ETags."""
    served = tmp_path / "served"
    served.mkdir()
    requests_log: list[tuple[str, str]] = []
    handler = type("_TrackedHandler", (_QuietHandler,), {"requests": requests_log})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=served))
    server.requests = requests_log  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield served, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_http_assets_are_retrieved(asset_cache, http_assets):
    """Test USD assets are cleaned up at exit while non-USD checkpoints and sibling outputs persist."""
    from pxr import Usd

    served, root = http_assets
    (served / "robot.usda").write_text('#usda 1.0\n(subLayers = [@./base.usda@])\ndef Xform "Robot" {}\n')
    (served / "base.usda").write_text('#usda 1.0\ndef Xform "Base" {}\n')
    (served / "logs" / "exp").mkdir(parents=True)
    (served / "logs" / "exp" / "model.pt").write_bytes(b"network weights")

    assert assets_utils.check_file_path(f"{root}/robot.usda") == 2
    leased = assets_utils.retrieve_file_path(f"{root}/robot.usda")
    stage = Usd.Stage.Open(leased)
    assert stage.GetPrimAtPath("/Robot").IsValid()
    assert stage.GetPrimAtPath("/Base").IsValid()
    assert assets_utils.read_file(f"{root}/logs/exp/model.pt").read() == b"network weights"
    # a missing asset is reported as absent rather than as a download failure
    assert assets_utils.check_file_path(f"{root}/missing.usda") == 0
    with pytest.raises(FileNotFoundError):
        assets_utils.retrieve_file_path(f"{root}/missing.usda")

    # Verify in a subprocess that USD views clean up at exit while non-USD checkpoint outputs survive.
    env = {
        **os.environ,
        "XDG_CACHE_HOME": str(asset_cache / "sub_xdg"),
        "TMPDIR": str(asset_cache / "sub_tmp"),
    }
    (asset_cache / "sub_tmp").mkdir()
    code = (
        "import os; from pathlib import Path; from isaaclab.utils.assets import retrieve_file_path; "
        f"usd = Path(retrieve_file_path({f'{root}/robot.usda'!r})); "
        f"ckpt = Path(retrieve_file_path({f'{root}/logs/exp/model.pt'!r})); "
        "artifact = ckpt.parent / 'exported' / 'policy.onnx'; artifact.parent.mkdir(); artifact.write_bytes(b'onnx'); "
        "print(usd); print(ckpt); print(artifact)"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env)
    usd_out, ckpt_out, artifact_out = [Path(line) for line in out.stdout.strip().splitlines()]
    assert not usd_out.exists()
    assert ckpt_out.read_bytes() == b"network weights"
    assert artifact_out.read_bytes() == b"onnx"


def test_saved_usd_revisions_and_forced_refresh_preserve_isolation_and_release_buffers(asset_cache, tmp_path):
    """Saved USD trees keep unloaded payloads isolated across revisions; forced refresh bypasses stale ETags."""
    from pxr import Usd

    served = tmp_path / "served_rev"
    served.mkdir()
    fixed_etag: list[str | None] = ['"constant-etag"']

    class _ConstantEtagHandler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            if fixed_etag[0] is not None:
                self.send_header("ETag", fixed_etag[0])
            super().end_headers()

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(_ConstantEtagHandler, directory=served)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        (served / "scene.usda").write_text('#usda 1.0\ndef Xform "Root" (prepend payload = @./payload.usda@) {}\n')
        (served / "payload.usda").write_text(
            '#usda 1.0\n(defaultPrim = "Root")\ndef Xform "Root" {\n def Cube "Geom" {}\n}\n'
        )

        save_dir = str(asset_cache / "saved_revs")
        first = assets_utils.retrieve_file_path(f"{root}/scene.usda", save_dir)
        leaf_first = assets_utils.retrieve_file_path(f"{root}/payload.usda", save_dir)
        stage1 = Usd.Stage.Open(first, Usd.Stage.LoadNone)
        leaf_stage1 = Usd.Stage.CreateInMemory(Usd.Stage.LoadNone)
        leaf_stage1.DefinePrim("/Leaf").GetPayloads().AddPayload(leaf_first)

        # Mutate payload in place while keeping the HTTP ETag unchanged; force_download must fetch Sphere
        # into distinct revision directories without clobbering unloaded Cube payloads.
        (served / "payload.usda").write_text(
            '#usda 1.0\n(defaultPrim = "Root")\ndef Xform "Root" {\n def Sphere "Geom" {}\n}\n'
        )
        second = assets_utils.retrieve_file_path(f"{root}/scene.usda", save_dir, force_download=True)
        leaf_second = assets_utils.retrieve_file_path(f"{root}/payload.usda", save_dir, force_download=True)
        assert second != first and leaf_second != leaf_first

        stage1.Load()
        leaf_stage1.Load()
        stage2 = Usd.Stage.Open(second)
        assert stage1.GetPrimAtPath("/Root/Geom").GetTypeName() == "Cube"
        assert leaf_stage1.GetPrimAtPath("/Leaf/Geom").GetTypeName() == "Cube"
        assert stage2.GetPrimAtPath("/Root/Geom").GetTypeName() == "Sphere"

        # Uncacheable multi-MiB download must not stay retained in Python heap memory for the process lease lifetime.
        fixed_etag[0] = None
        blob = b"z" * (4 * 1024 * 1024)
        (served / "uncached.usda").write_bytes(b"#usda 1.0\n# " + blob + b'\ndef Xform "Big" {}\n')
        del blob
        gc.collect()
        tracemalloc.start()
        try:
            before, _ = tracemalloc.get_traced_memory()
            assets_utils.retrieve_file_path(f"{root}/uncached.usda")
            gc.collect()
            after, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert after - before < 512 * 1024
    finally:
        server.shutdown()
        server.server_close()


def test_region_profile_reads_through_its_cdn(asset_cache, http_assets, monkeypatch):
    """Test an asset region profile's object-storage endpoint is read through its CDN, selected or not."""
    served, root = http_assets
    (served / "Assets").mkdir()
    (served / "Assets" / "robot.usda").write_text('#usda 1.0\ndef Xform "Robot" {}\n')
    profile = {"asset_root": "https://bucket.invalid/Assets", "endpoint": "bucket.invalid", "cdn_url": f"{root}/"}
    monkeypatch.setitem(assets_utils._STORAGE_PROFILES, "test", profile)

    assert assets_utils.read_file("https://bucket.invalid/Assets/robot.usda").read().startswith(b"#usda 1.0")


def test_read_file_revalidates_and_serves_offline_from_byte_cache(asset_cache, tmp_path):
    """Test ByteCache serves unchanged assets without GET, refetches on ETag change, and works offline."""
    served = tmp_path / "served_cache"
    served.mkdir()
    payload_file = served / "weights.bin"
    payload_file.write_bytes(b"cached bytes")
    requests_log: list[tuple[str, str]] = []
    handler = type("_TrackedHandler", (_QuietHandler,), {"requests": requests_log})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=served))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/weights.bin"
    try:
        assert assets_utils.read_file(url).read() == b"cached bytes"
        requests_log.clear()

        # Unchanged server content: revalidated via HEAD without re-downloading payload via GET.
        assert assets_utils.read_file(url).read() == b"cached bytes"
        assert [method for method, _ in requests_log] == ["HEAD"]

        # Changed server content (new ETag): refetched automatically.
        payload_file.write_bytes(b"fresh bytes")
        assert assets_utils.read_file(url).read() == b"fresh bytes"
    finally:
        server.shutdown()
        server.server_close()

    # Unreachable server: falls back to the cached copy.
    assert assets_utils.check_file_path(url) == 2
    assert assets_utils.read_file(url).read() == b"fresh bytes"


def test_retrieve_file_path_serializes_cold_cache_population(asset_cache, http_assets):
    """Test concurrent downloads into the same explicit directory safely produce identical copies."""
    served, root = http_assets
    (served / "robot.usda").write_bytes(b"#usda 1.0\n")
    url = f"{root}/robot.usda"
    start = threading.Barrier(2)

    def retrieve() -> str:
        start.wait()
        return assets_utils.retrieve_file_path(url, str(asset_cache / "downloads"))

    with ThreadPoolExecutor(max_workers=2) as executor:
        retrieved = list(executor.map(lambda _: retrieve(), range(2)))

    assert retrieved[0] == retrieved[1]
    assert Path(retrieved[0]).read_bytes() == b"#usda 1.0\n"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/Assets/Isaac/6.0/Isaac/Props/Blocks/DexCube/Materials/dex_cube_mod.png",
        "http://example.com/Assets/example.usd",
        "omniverse://nucleus.example-lab.com:3009/Assets/example.usd",
    ],
)
def test_unmirror_file_path_recovers_the_url_a_copy_was_cached_from(asset_cache, monkeypatch, url):
    """Test leased and saved copies both map back to the remote asset URL they came from."""
    _serve(monkeypatch, {url: b"#usda 1.0\n"})
    leased = assets_utils.retrieve_file_path(url)
    saved = assets_utils.retrieve_file_path(url, str(asset_cache / "saved"))

    assert assets_utils.unmirror_file_path(leased) == url
    assert assets_utils.unmirror_file_path(saved) == url
    assert assets_utils.unmirror_file_path(saved.replace(os.sep, "/")) == url


@pytest.mark.parametrize(
    "path",
    [
        "/home/user/assets/example.usd",
        "Materials/dex_cube_mod.png",
        "OmniPBR.mdl",
        "",
        "https://example.com/Assets/example.usd",
        "C:/Users/user/Omniverse/MyProject/scene.usd",
        "/data/omniverse/assets/robot.usd",
        "/mnt/nfs/OMNIVERSE/Library/Wood/oak.mdl",
        "/home/user/projects/https/site/logo.png",
    ],
)
def test_unmirror_file_path_leaves_paths_outside_the_cache_unclaimed(asset_cache, path):
    """Test a locally authored asset path or raw URL is not mistaken for a cached remote copy."""
    assert assets_utils.unmirror_file_path(path) == ""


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
    hits = [{"source": {"path": f"/Assets/Isaac/6.2/Isaac/SimReady/{name}.usd"}} for name in ("B/b", "A/a")]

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
