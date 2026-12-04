# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module that defines the host-server where assets and resources are stored.

By default, we use the Isaac Sim Nucleus Server for hosting assets and resources. This makes
distribution of the assets easier and makes the repository smaller in size code-wise.

For more information, please check information on `Omniverse Nucleus`_.

.. _Omniverse Nucleus: https://docs.omniverse.nvidia.com/nucleus/latest/overview/overview.html
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import errno
import functools
import hashlib
import io
import json
import logging
import ntpath
import os
import posixpath
import re
import shutil
import tempfile
import threading
import uuid
import warnings
from collections.abc import Coroutine, Sequence
from pathlib import Path
from typing import Any, BinaryIO, Literal, NotRequired, TypedDict
from urllib.parse import urlparse

import ovstorage
from filelock import FileLock
from ovstorage.byte_cache import ByteCache
from ovstorage.plugin import PluginBackend
from ovstorage.redirect_follower import RedirectFollower

from ..paths import ISAACLAB_ROOT

logger = logging.getLogger(__name__)

# USDZ packages own their internal dependency layout and must not be rewritten.
_USD_EXTENSIONS = {".usd", ".usda", ".usdc"}
_OVSTORAGE_SCHEMES = {"http", "https", "omniverse"}


_KIT_EXPERIENCE_PATH = str(ISAACLAB_ROOT / "apps" / "isaaclab.python.kit")

# Isaac Sim resolves ``persistent.isaac.asset_root.default``, so it is read first. The
# legacy ``cloud`` setting is only consulted for experience files that predate it.
_KIT_ASSET_ROOT_SETTINGS = ("default", "cloud")


def _parse_kit_asset_root() -> str:
    """Parse the configured Isaac asset root.

    Returns:
        Value of ``persistent.isaac.asset_root.default``, or of the legacy
        ``persistent.isaac.asset_root.cloud``, from ``isaaclab.python.kit``.
    """
    with open(_KIT_EXPERIENCE_PATH) as f:
        lines = f.readlines()
    for setting in _KIT_ASSET_ROOT_SETTINGS:
        pattern = re.compile(rf'\s*persistent\.isaac\.asset_root\.{setting}\s*=\s*"([^"]*)"')
        for line in reversed(lines):  # read from the last line since it's the last setting defined
            m = pattern.match(line)
            if m:
                return m.group(1)
    return ""


_ASSET_REGION_PROFILE_ENV_VAR = "ISAACSIM_ASSET_REGION_PROFILE"
# Update this value when the China mirror moves to a new Isaac Sim asset release.
_ISAAC_SIM_ASSET_RELEASE = "6.2"
_CHINA_ASSET_ENDPOINT = "simready-cn.s3.oss-cn-shanghai.aliyuncs.com"
_US_ASSET_ENDPOINT = "omniverse-content-production.s3-us-west-2.amazonaws.com"
_US_ASSET_ROOT = _parse_kit_asset_root()


class _StorageProfile(TypedDict):
    """Asset root of a named asset region profile, and the CDN serving its object-storage endpoint."""

    asset_root: str
    endpoint: NotRequired[str]
    cdn_url: NotRequired[str]


_STORAGE_PROFILES: dict[str, _StorageProfile] = {
    "us": {
        "endpoint": _US_ASSET_ENDPOINT,
        "cdn_url": "https://dcb18d6mfegct.cloudfront.net/",
        "asset_root": _US_ASSET_ROOT,
    },
    "china": {
        "endpoint": _CHINA_ASSET_ENDPOINT,
        "cdn_url": "https://assets.simready.cn/",
        "asset_root": f"https://{_CHINA_ASSET_ENDPOINT}/Assets/Isaac/{_ISAAC_SIM_ASSET_RELEASE}",
    },
}


def _selected_storage_profile() -> tuple[str, _StorageProfile] | None:
    """Return the asset region profile selected by the environment, if it is known."""
    profile_name = os.getenv(_ASSET_REGION_PROFILE_ENV_VAR)
    if not profile_name:
        return None

    profile = _STORAGE_PROFILES.get(profile_name)
    if profile is None:
        logger.warning("Ignoring %s: no asset region profile named '%s'", _ASSET_REGION_PROFILE_ENV_VAR, profile_name)
        return None
    return profile_name, profile


def configure_asset_region_profile() -> None:
    """Deprecated: Isaac Lab's asset helpers apply the selected asset region profile themselves."""
    warnings.warn(
        "configure_asset_region_profile() is deprecated and has no effect: Isaac Lab's asset helpers apply the"
        " selected asset region profile themselves.",
        DeprecationWarning,
        stacklevel=2,
    )


def configure_storage_profile() -> None:
    """Deprecated: Isaac Lab's asset helpers apply the selected asset region profile themselves."""
    warnings.warn(
        "configure_storage_profile() is deprecated and has no effect: Isaac Lab's asset helpers apply the"
        " selected asset region profile themselves.",
        DeprecationWarning,
        stacklevel=2,
    )


_OVSTORAGE_CACHE_MAX_BYTES = 10 * 1024 * 1024 * 1024
"""Maximum size in bytes of the local OVStorage byte cache."""

_OVSTORAGE_LOCK = threading.Lock()
"""Guards the lazily built OVStorage stacks."""

_OVSTORAGE_STACKS: dict[tuple[str, str | None], ovstorage.LayerBase] = {}
"""Built OVStorage stack per ``(origin, cache_dir)``."""

_LEASE_SOURCES_LOCK = threading.Lock()
"""Guards source lookup tables for leased and saved asset copies."""

_LEASED_SOURCES: dict[str, str] = {}
"""Original source URI or local path of each active leased asset copy."""

_SAVED_SOURCES: dict[str, tuple[str, str]] = {}
"""Original source and ``download_dir`` of each caller-saved asset copy."""

_PROCESS_LEASES_LOCK = threading.Lock()
"""Guards process-scoped asset view leases."""

_PROCESS_LEASES: dict[tuple[int, Path], _AssetLease] = {}
"""Active shared asset view lease per ``(pid, views_dir)``."""


@functools.cache
def _ovstorage_loop() -> ovstorage.OwnedLoop:
    """Event loop thread driving every OVStorage stack, started on first use."""
    return ovstorage.OwnedLoop()


def _ovstorage_run(coroutine: Coroutine[Any, Any, Any]) -> Any:
    """Run an OVStorage coroutine on its event loop thread and return the result."""
    return asyncio.run_coroutine_threadsafe(coroutine, _ovstorage_loop().loop).result()


def _cache_directory() -> Path:
    """Shared cache root for OVStorage blobs, state, and leased filesystem views."""
    env_var = "LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME"
    base = Path(os.environ.get(env_var) or Path.home() / ".cache")
    return base / "isaaclab" / "ovstorage"


def _ovstorage_stack(url: str) -> ovstorage.LayerBase:
    """Return the OVStorage stack serving ``url``'s origin, building it on first use."""
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    cache_dir = None
    try:
        root = _cache_directory()
        (root / "blobs").mkdir(parents=True, exist_ok=True)
        (root / "state").mkdir(parents=True, exist_ok=True)
        cache_dir = str(root)
    except OSError as exc:
        logger.debug("Unable to create the OVStorage cache directory: %s", exc)
    key = (origin, cache_dir)
    with _OVSTORAGE_LOCK:
        if key not in _OVSTORAGE_STACKS:
            if parsed.scheme == "omniverse":
                kind, config = "nucleus", {"server": parsed.netloc}
            else:
                # asset region profiles' object-storage endpoints are fetched through their CDNs: they are faster,
                # and the China endpoint refuses anonymous reads; addresses keep naming the endpoint
                cdn_url = next(
                    (p["cdn_url"] for p in _STORAGE_PROFILES.values() if p.get("endpoint") == parsed.netloc),
                    f"{origin}/",
                )
                kind, config = "http", {"prefix": f"{origin}/", "root_url": cdn_url}
            request = ovstorage.ConnectionRequest(kind)
            for name, value in config.items():
                request.add_config(name, ovstorage.ConfigValue.string(value))
            stack = ovstorage.Stack(root="cache" if cache_dir else "redirects").with_registry(
                ovstorage.PluginRegistry([str(ovstorage.bundled_plugins_dir())])
            )
            if cache_dir:
                root = Path(cache_dir)
                stack = stack.wrapper(_CacheInvalidator(name="guard", layer_type="wrapper", inner="redirects")).wrapper(
                    ByteCache(
                        "cache",
                        "guard",
                        {
                            "cache_root": ovstorage.ConfigValue.string(str(root / "blobs")),
                            "state_root": ovstorage.ConfigValue.string(str(root / "state")),
                            "max_bytes": ovstorage.ConfigValue.int_(_OVSTORAGE_CACHE_MAX_BYTES),
                        },
                    )
                )
            stack = (
                stack.wrapper(RedirectFollower("redirects", "origin"))
                .backend(PluginBackend(kind, "origin"))
                .connection("origin", request)
            )
            _OVSTORAGE_STACKS[key] = _ovstorage_run(stack.build())
        return _OVSTORAGE_STACKS[key]


def _info_revision(info: ovstorage.Info) -> dict[str, Any]:
    """Extract comparable revision metadata from ``info``."""
    return {
        "etag": info.etag or "",
        "version": info.version or "",
        "size": info.size or 0,
        "modified_time": str(info.mtime_unix_nanos or ""),
    }


def _fallback_paths(url: str) -> tuple[Path, Path, Path]:
    """Return ``(blob, metadata, lock)`` paths for non-strong-ETag caching of ``url``."""
    digest = hashlib.sha256(url.encode()).hexdigest()
    directory = _cache_directory() / "fallback" / digest[:2]
    return directory / digest, directory / f"{digest}.json", directory / f"{digest}.lock"


def _fallback_matches(meta: Path, info: ovstorage.Info) -> bool:
    """Return whether recorded fallback metadata at ``meta`` matches ``info``."""
    remote = _info_revision(info)
    if not any(remote.values()):
        return True
    try:
        return json.loads(meta.read_text(encoding="utf-8")) == remote
    except (OSError, ValueError):
        return False


def _store_fallback(source: Path, info: ovstorage.Info, url: str) -> Path | None:
    """Store a streamed download without a strong ETag in the bounded fallback cache."""
    blob, meta, lock = _fallback_paths(url)
    try:
        blob.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(lock)):
            temp_blob = blob.with_name(f"{blob.name}.{uuid.uuid4().hex}.partial")
            temp_meta = meta.with_name(f"{meta.name}.{uuid.uuid4().hex}.partial")
            try:
                shutil.copyfile(source, temp_blob)
                temp_meta.write_text(json.dumps(_info_revision(info)), encoding="utf-8")
                os.replace(temp_blob, blob)
                os.replace(temp_meta, meta)
            finally:
                temp_blob.unlink(missing_ok=True)
                temp_meta.unlink(missing_ok=True)
        _evict_fallback_cache(keep=blob)
        return blob
    except OSError as exc:
        logger.debug("Unable to store fallback cache entry for '%s': %s", url, exc)
        return None


def _evict_fallback_cache(keep: Path) -> None:
    """Evict least-recently-used fallback blobs when total size exceeds ``_OVSTORAGE_CACHE_MAX_BYTES``."""
    root = _cache_directory() / "fallback"
    try:
        entries = []
        total = 0
        for candidate in root.rglob("*"):
            if candidate.suffix or not re.fullmatch(r"[0-9a-f]{64}", candidate.name) or not candidate.is_file():
                continue
            stat = candidate.stat()
            total += stat.st_size
            entries.append((stat.st_mtime_ns, stat.st_size, candidate))
    except OSError:
        return
    if total <= _OVSTORAGE_CACHE_MAX_BYTES:
        return
    for _, size, candidate in sorted(entries, key=lambda item: item[0]):
        if total <= _OVSTORAGE_CACHE_MAX_BYTES:
            break
        if candidate == keep:
            continue
        with contextlib.suppress(OSError, TimeoutError), FileLock(f"{candidate}.lock", timeout=0):
            candidate.unlink(missing_ok=True)
            candidate.with_suffix(".json").unlink(missing_ok=True)
            total -= size


def _saved_offline_copy(url: str) -> Path | None:
    """Return a cached fallback blob or verbatim saved non-USD copy for ``url`` when offline."""
    blob, _, _ = _fallback_paths(url)
    if blob.is_file():
        return blob
    default_mirror = _mirror_target(url, Path(tempfile.gettempdir()))
    if default_mirror.is_file():
        return default_mirror
    with _LEASE_SOURCES_LOCK:
        saved_items = list(_SAVED_SOURCES.items())
    for local_path, (source, _) in saved_items:
        if source == url and Path(local_path).suffix.lower() not in _USD_EXTENSIONS and os.path.isfile(local_path):
            return Path(local_path)
    return None


def _remote_exists(url: str) -> bool:
    """Return whether ``url`` exists on the remote server or in a local asset cache."""
    if not _is_ovstorage_url(url):
        return False
    url = url.replace(os.sep, "/")
    try:
        _ovstorage_run(_ovstorage_stack(url).stat(url))
        return True
    except ovstorage.NotFoundError:
        return False
    except ovstorage.Error:
        if _saved_offline_copy(url) is not None:
            return True
        with contextlib.suppress(ovstorage.Error):
            delegate = _ovstorage_run(_ovstorage_stack(url).materialize(url))
            _close_delegate(delegate)
            return True
        return False


def _close_delegate(delegate: ovstorage.LocalDelegate) -> None:
    """Release an ``ovstorage.LocalDelegate`` lease on the OVStorage event loop."""
    _ovstorage_run(delegate.__aexit__(None, None, None))


def _remote_read(
    url: str, *, force_download: bool = False, lease: bool = False
) -> bytes | Path | ovstorage.LocalDelegate:
    """Fetch ``url`` via OVStorage, returning a disk-backed handle when ``lease`` is true."""
    if not _is_ovstorage_url(url):
        raise FileNotFoundError(f"Unable to find the file: {url}")
    url = url.replace(os.sep, "/")
    blob, meta, lock = _fallback_paths(url)
    try:
        stack = _ovstorage_stack(url)
        if force_download:
            with _PROCESS_LEASES_LOCK:
                active_leases = list(_PROCESS_LEASES.values())
            for active_lease in active_leases:
                active_lease.invalidate_source(url)
            with contextlib.suppress(ovstorage.Error):
                _ovstorage_run(stack.delete(url))
        elif blob.is_file():
            try:
                info = _ovstorage_run(stack.stat(url))
            except ovstorage.NotFoundError as exc:
                raise FileNotFoundError(f"Unable to find the file: {url}") from exc
            except ovstorage.Error:
                with contextlib.suppress(OSError):
                    os.utime(blob, None)
                return blob if lease else blob.read_bytes()
            if getattr(info, "etag_strength", None) == "strong":
                with contextlib.suppress(OSError), FileLock(str(lock)):
                    blob.unlink(missing_ok=True)
                    meta.unlink(missing_ok=True)
            elif _fallback_matches(meta, info):
                with contextlib.suppress(OSError):
                    os.utime(blob, None)
                return blob if lease else blob.read_bytes()

        delegate = _ovstorage_run(stack.materialize(url))
    except FileNotFoundError:
        raise
    except ovstorage.NotFoundError as exc:
        if force_download:
            with contextlib.suppress(OSError), FileLock(str(lock)):
                blob.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
        raise FileNotFoundError(f"Unable to find the file: {url}") from exc
    except ovstorage.Error as exc:
        if not force_download:
            offline = _saved_offline_copy(url)
            if offline is not None:
                return offline if lease else offline.read_bytes()
        raise RuntimeError(f"Unable to copy file: '{url}' ({exc})") from exc

    if getattr(delegate.info, "etag_strength", None) == "strong":
        if lease:
            return delegate
        try:
            return Path(delegate.path).read_bytes()
        finally:
            _close_delegate(delegate)

    try:
        stored = _store_fallback(Path(delegate.path), delegate.info, url)
        if stored is not None:
            return stored if lease else stored.read_bytes()
        if not lease:
            return Path(delegate.path).read_bytes()
    except BaseException:
        _close_delegate(delegate)
        raise
    else:
        if not lease or stored is not None:
            _close_delegate(delegate)
    return delegate


def _resolve_asset_root() -> str:
    """Resolve the configured Isaac asset root.

    The ``ISAACSIM_ASSET_ROOT`` environment variable follows the public Isaac Sim
    asset-root precedence. When it is unset, the asset root from the asset region profile
    named by ``ISAACSIM_ASSET_REGION_PROFILE`` is used. The kit file remains the fallback
    for kitless use.

    Returns:
        Value of ``ISAACSIM_ASSET_ROOT`` without its trailing separator, or the value
        selected by ``ISAACSIM_ASSET_REGION_PROFILE``, or the value configured in
        ``isaaclab.python.kit``.
    """
    # the value is used exactly as ``isaacsim.storage.native`` uses it, so both sides resolve
    # the same root; only the trailing separator is dropped, for ``/`` and for the documented
    # Windows ``\``
    asset_root = os.getenv("ISAACSIM_ASSET_ROOT")
    if asset_root:
        return asset_root.rstrip("/\\")

    selected_profile = _selected_storage_profile()
    if selected_profile is not None:
        return selected_profile[1]["asset_root"]

    return _parse_kit_asset_root()


NUCLEUS_ASSET_ROOT_DIR: str = _resolve_asset_root()
"""Path to the root directory on the Nucleus Server."""

NVIDIA_NUCLEUS_DIR: str = f"{NUCLEUS_ASSET_ROOT_DIR}/NVIDIA"
"""Path to the root directory on the NVIDIA Nucleus Server."""

ISAAC_NUCLEUS_DIR: str = f"{NUCLEUS_ASSET_ROOT_DIR}/Isaac"
"""Path to the ``Isaac`` directory on the NVIDIA Nucleus Server."""

ISAACLAB_NUCLEUS_DIR: str = f"{ISAAC_NUCLEUS_DIR}/IsaacLab"
"""Path to the ``Isaac/IsaacLab`` directory on the NVIDIA Nucleus Server."""

NEWTON_ASSET_DIR: str = os.environ.get(
    "NEWTON_ASSET_DIR", "https://raw.githubusercontent.com/newton-physics/newton-assets/main"
)
"""URL or local checkout directory of the Newton asset repository; resolve files with :func:`retrieve_file_path`."""

SIMREADY_SEARCH_SERVICE_ENDPOINT: str = "https://search.simready.omniverse.nvidia.com/"
"""Default SimReady USD-Search service endpoint."""


def _get_asset_source(path: str) -> str:
    """Return the source URI or local file path of a leased or saved asset copy, or ``""``."""
    abs_path = os.path.abspath(path)
    with _LEASE_SOURCES_LOCK:
        if abs_path in _LEASED_SOURCES:
            return _LEASED_SOURCES[abs_path]
        return _SAVED_SOURCES.get(abs_path, ("", ""))[0]


def unmirror_file_path(path: str) -> str:
    """Maps a locally cached asset copy back to the URL it was downloaded from.

    :func:`retrieve_file_path` hands callers a local copy of a remote asset, so a stage built
    from one records a path that only resolves on the machine holding the cache. An export of
    that stage can use this to name the source asset instead.

    Only copies this process located are known, so a locally authored path is never mistaken
    for a cached copy.

    Args:
        path: Local filesystem path, typically an asset path read from a USD layer.

    Returns:
        The URL the copy was cached from, or ``""`` when this process did not cache it.
    """
    source = _get_asset_source(path)
    return source if _is_remote_path(source) else ""


def check_file_path(path: str) -> Literal[0, 1, 2]:
    """Checks if a file exists on the Nucleus Server or locally.

    Args:
        path: The path to the file.

    Returns:
        The status of the file. Possible values are listed below.

        * :obj:`0` if the file does not exist
        * :obj:`1` if the file exists locally
        * :obj:`2` if the file exists on the Nucleus Server
    """
    if os.path.isfile(path):
        return 1

    return 2 if _is_ovstorage_url(path) and _remote_exists(path) else 0


def retrieve_file_path(path: str, download_dir: str | None = None, force_download: bool = False) -> str:
    """Retrieves the path to a file on the Nucleus Server or locally.

    USD layers are localized in the bound resolver context without modifying authored files or
    cached blobs. Unresolved references retain their anchors; MDL modules, UDIM textures, and
    USDZ archives keep their native loader's dependency handling.

    Args:
        path: The path to the file.
        download_dir: Directory for a caller-owned copy. Defaults to None, which keeps localized
            USD views until process exit, stores non-USD downloads under the system temporary
            directory, or reuses the saved directory when refreshing a saved copy.
        force_download: Whether to force download the file from the Nucleus Server. Defaults to False.

    Returns:
        The path to the file on the local machine.

    Raises:
        FileNotFoundError: When the requested file cannot be resolved or found.
        RuntimeError: When a download fails or a resolved USD copy cannot be saved.
    """
    with _AssetLease() as stage_lease:
        return _localize(path, stage_lease, download_dir, force_download)


def _resolve_localization_target(path: str, download_dir: str | None) -> tuple[str, str | None, str]:
    """Unwrap leased or saved asset paths to their canonical source and destination directory."""
    abs_path = os.path.abspath(path)
    with _LEASE_SOURCES_LOCK:
        if abs_path in _LEASED_SOURCES:
            root = _LEASED_SOURCES[abs_path]
        elif abs_path in _SAVED_SOURCES:
            root, saved_dir = _SAVED_SOURCES[abs_path]
            download_dir = download_dir or saved_dir
        else:
            root = path
    root_name = urlparse(root).path if _is_remote_path(root) else root
    root_suffix = os.path.splitext(root_name)[1].lower()
    if root_suffix not in _USD_EXTENSIONS and root_suffix != ".usdz" and _is_remote_path(root) and download_dir is None:
        download_dir = tempfile.gettempdir()
    return root, download_dir, root_suffix


def _recover_saved_offline(abs_path: str, root: str, root_suffix: str, download_dir: str | None) -> str | None:
    """Return an intact caller-saved copy when an unforced refresh fails while offline."""
    if abs_path in _SAVED_SOURCES and os.path.isfile(abs_path):
        return abs_path
    if download_dir is not None and root_suffix not in _USD_EXTENSIONS and root_suffix != ".usdz":
        resolved_dir = Path(download_dir).resolve()
        existing = _mirror_target(root, resolved_dir)
        if existing.is_file():
            with _LEASE_SOURCES_LOCK:
                _SAVED_SOURCES[os.path.abspath(existing)] = (root, str(resolved_dir))
            return str(existing)
    return None


def _fetch_local_source(source: str, index: int, lease: _AssetLease, *, force_download: bool) -> tuple[str, bool]:
    """Return ``(local_path, is_remote)`` for ``source``, staging remote assets into ``lease``."""
    remote = _is_remote_path(source)
    if remote:
        if not _is_ovstorage_url(source):
            raise FileNotFoundError(f"Unable to find the file: {source}")
        name = posixpath.basename(urlparse(source).path) or "asset"
        local_path = str(lease.directory / "raw" / str(index) / name)
        lease.publish_remote(_remote_read(source, force_download=force_download, lease=True), Path(local_path), source)
        return local_path, True
    if not os.path.isfile(source):
        raise FileNotFoundError(f"Unable to find the file: {source}")
    return source, False


def _localize(path: str, lease: _AssetLease, download_dir: str | None, force_download: bool) -> str:
    """Localize ``path`` via ``lease`` into either ``download_dir`` or the process view lease."""
    abs_path = os.path.abspath(path)
    root, download_dir, root_suffix = _resolve_localization_target(path, download_dir)
    resolver_context = None
    if root_suffix in _USD_EXTENSIONS:
        from pxr import Ar, Sdf, UsdShade, UsdUtils  # noqa: PLC0415

        resolver = Ar.GetResolver()
        resolver_context = resolver.GetCurrentContext()
        if not _is_remote_path(root):
            resolved = resolver.Resolve(root)
            if not resolved:
                raise FileNotFoundError(f"Unable to resolve the file: {root}")
            root = str(resolved)
    root = root.replace(os.sep, "/") if _is_remote_path(root) else os.path.abspath(root)
    if force_download and _is_ovstorage_url(root):
        _process_lease().invalidate_source(root)
    elif download_dir is None and not force_download and _is_ovstorage_url(root) and root_suffix in _USD_EXTENSIONS:
        cached = _process_lease().lookup_bundle(root, resolver_context)
        if cached is not None:
            return cached
    localized: dict[str, str] = {}
    incomplete_remote = False
    view_dir = str(lease.directory)

    def localize(source: str) -> str:
        if source in localized:
            return localized[source]
        local_path, remote = _fetch_local_source(source, len(localized), lease, force_download=force_download)

        suffix = os.path.splitext(local_path)[1].lower()
        localized[source] = local_path
        if suffix not in _USD_EXTENSIONS:
            return local_path

        layer = Sdf.Layer.OpenAsAnonymous(local_path)
        if layer is None:
            raise RuntimeError(f"Unable to open USD layer: {source}")

        # Reserve before descending so shared children and cycles have one destination.
        output = os.path.join(view_dir, str(len(localized)), os.path.basename(local_path))
        localized[source] = output
        anchor = Ar.ResolvedPath(local_path)
        changed = False

        def rewrite(ref: str) -> str:
            nonlocal changed, incomplete_remote
            if not ref:
                return ref
            dependency = _resolve_reference_url(source, ref)
            identifier = ref if _is_remote_path(ref) else resolver.CreateIdentifier(ref, anchor)
            if UsdShade.UdimUtils.IsUdimIdentifier(ref):
                # Keep the pattern on its source, not on a partially populated mirror.
                resolved = dependency
                if not _is_remote_path(dependency):
                    resolved = UsdShade.UdimUtils.ResolveUdimPath(ref, Sdf.Layer.FindOrOpen(local_path)) or dependency
            else:
                if not _is_remote_path(dependency):
                    dependency = str(resolver.Resolve(identifier)) or identifier
                if ref.endswith(".mdl"):
                    # Keep native module names; anchor explicit paths to the source, not the download mirror.
                    exists = check_file_path(dependency)
                    if not exists and _is_ovstorage_url(dependency):
                        incomplete_remote = True
                    resolved = dependency if exists or identifier != ref else identifier
                else:
                    try:
                        resolved = localize(dependency)
                    except FileNotFoundError:
                        if _is_ovstorage_url(dependency):
                            incomplete_remote = True
                        resolved = dependency
            changed |= resolved != (_resolve_reference_url(local_path, ref) if remote else dependency)
            if resolved.startswith(view_dir + os.sep):
                return os.path.relpath(resolved, os.path.dirname(output)).replace(os.sep, "/")
            return resolved

        UsdUtils.ModifyAssetPaths(layer, rewrite)
        if changed:
            lease.prepare(Path(output))
            if not layer.Export(output):
                raise RuntimeError(f"Unable to save resolved USD layer: {output}")
            lease.record(Path(output), source)
        else:
            localized[source] = local_path
        return localized[source]

    from ..app.loading_screen import report_activity  # noqa: PLC0415

    report_activity("Loading assets")
    try:
        try:
            result = localize(root)
        except RuntimeError:
            if not force_download:
                recovered = _recover_saved_offline(abs_path, root, root_suffix, download_dir)
                if recovered is not None:
                    return recovered
            raise
        if not Path(result).is_relative_to(lease.directory):
            return result
        files = [Path(p) for p in localized.values() if Path(p).is_relative_to(lease.directory)]
        if download_dir is not None:
            return _save_download(Path(result), lease.directory, Path(download_dir).resolve(), files)
        cache_key = (root, resolver_context) if _is_ovstorage_url(root) and not incomplete_remote else None
        remote_urls = frozenset(source for source in localized if _is_ovstorage_url(source))
        return _process_lease().publish_bundle(Path(result), lease, files, cache_key=cache_key, remote_urls=remote_urls)
    finally:
        report_activity(None)


def read_file(path: str) -> io.BytesIO:
    """Reads a file from the Nucleus Server or locally.

    Args:
        path: The path to the file.

    Raises:
        FileNotFoundError: When the file not found locally or on Nucleus Server.

    Returns:
        The content of the file.
    """
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return io.BytesIO(f.read())
    if not _is_ovstorage_url(path):
        raise FileNotFoundError(f"Unable to find the file: {path}")
    data = _remote_read(path)
    return io.BytesIO(bytes(data))


def search_simready_usd_paths(
    query: str | None = None,
    size_range: tuple[float, float] | None = None,
    mass_range: tuple[float, float] | None = None,
    features: Sequence[str] = (),
    exclude_features: Sequence[str] = (),
    limit: int = 100,
    service_endpoint: str = SIMREADY_SEARCH_SERVICE_ENDPOINT,
    **params: Any,
) -> list[str]:
    """Search the SimReady USD-Search service and return the matching USD asset paths in service order.

    The arguments are mapped onto the service's ``/search_hybrid`` request; any other request field of the
    service can be passed through :paramref:`params`. SimReady feature tags certify PhysX readiness only;
    validate assets under other physics backends before training on them.

    Args:
        query: Short description of the assets, matched on their names, paths, properties and generated
            descriptions. Defaults to None.
        size_range: Minimum and maximum extent [m] of the asset's bounding box along every axis.
        mass_range: Minimum and maximum mass [kg] authored in the asset's SimReady metadata.
        features: SimReady feature names that every match must have passed (e.g. ``FET003_BASE_PHYSX``).
        exclude_features: SimReady feature names that no match may have passed.
        limit: Maximum number of paths to return. Defaults to 100.
        service_endpoint: Base URL of the service.
        params: Further ``/search_hybrid`` request fields, sent as given.

    Returns:
        Asset paths under :data:`ISAAC_NUCLEUS_DIR`, at most :paramref:`limit` entries.

    Raises:
        requests.HTTPError: If the service rejects the request.
    """
    import requests  # noqa: PLC0415

    feature = "*validation__validated_features__*__{}__passed=~True"
    # the service indexes the whole Isaac asset bucket: search its SimReady folder, so limit counts SimReady assets
    request = {"file_extension_include": "usd*", "search_path": "/Isaac/SimReady/", "limit": limit, **params}
    if query:
        # text search only: in the SimReady folder the image-embedding search ranks unrelated assets first
        request["hybrid_text_query"] = query
    if size_range:
        for axis in "xyz":
            request[f"min_bbox_{axis}"], request[f"max_bbox_{axis}"] = size_range
    if mass_range:
        request["filter_by_properties_numeric"] = "simready_metadata_mass>={},simready_metadata_mass<={}".format(
            *mass_range
        )
    if features:
        request["filter_by_properties"] = ",".join(feature.format(name) for name in features)
    if exclude_features:
        request["exclude_filter_by_properties"] = ",".join(feature.format(name) for name in exclude_features)
    response = requests.post(f"{service_endpoint.rstrip('/')}/search_hybrid", json=request, timeout=60)
    response.raise_for_status()
    # keep the part under SimReady/ and use the configured root
    relative = [hit["source"]["path"].partition("/Isaac/SimReady/")[2] for hit in response.json()["hits"]]
    return [f"{ISAAC_NUCLEUS_DIR}/SimReady/{path}" for path in relative if path]


def _resolve_reference_url(base_url: str, ref: str) -> str:
    """Anchor a reference to its original URL or filesystem layer."""
    ref = ref.strip()
    if not ref:
        return ref

    parsed_ref = urlparse(ref)
    if parsed_ref.scheme:
        return ref

    base = urlparse(base_url)
    if not _is_remote_path(base_url):
        path_module = ntpath if ntpath.splitdrive(base_url)[0] else os.path
        base_dir = path_module.dirname(base_url)
        return path_module.normpath(path_module.join(base_dir, ref))

    base_dir = posixpath.dirname(base.path)
    if ref.startswith("/"):
        new_path = posixpath.normpath(ref)
    else:
        new_path = posixpath.normpath(posixpath.join(base_dir, ref))
    return f"{base.scheme}://{base.netloc}{new_path}"


def _is_remote_path(path: str) -> bool:
    """Return whether a path has a URL scheme rather than a Windows drive letter."""
    return len(urlparse(path).scheme) > 1 and not os.path.isabs(path)


def _is_ovstorage_url(path: str) -> bool:
    """Return whether ``path`` addresses a remote URL scheme and authority served by OVStorage."""
    if os.path.isabs(path):
        return False
    parsed = urlparse(path.replace(os.sep, "/"))
    return parsed.scheme.lower() in _OVSTORAGE_SCHEMES and bool(parsed.netloc)


def _mirror_target(source: str, directory: Path) -> Path:
    """Return the caller-owned mirror file path for a non-USD remote ``source`` under ``directory``."""
    url = urlparse(source.replace(os.sep, "/"))
    name = posixpath.basename(url.path) or "asset"
    parts = [url.scheme, url.netloc.replace(":", "_"), *url.path.strip("/").split("/")]
    if any(part in {"", ".", ".."} or ntpath.basename(part) != part for part in parts):
        parts = [hashlib.sha256(source.encode()).hexdigest()[:16], name]
    return directory.joinpath(*parts)


def _publish_bundle(
    root: Path, view: Path, directory: Path, files: Sequence[Path], *, copy_files: bool
) -> tuple[Path, dict[Path, str], bool]:
    """Publish or repair a content-addressed USD bundle under ``directory``."""
    ordered = sorted(set(files))
    sources = {path: _get_asset_source(str(path)) for path in ordered}
    file_hashes: dict[Path, bytes] = {}
    digest = hashlib.sha256()
    for path in ordered:
        digest.update(os.fsencode(path.relative_to(view).as_posix()) + b"\0")
        digest.update(os.fsencode(sources[path]) + b"\0")
        with path.open("rb") as stream:
            file_hash = hashlib.file_digest(stream, "sha256").digest()
        file_hashes[path] = file_hash
        digest.update(file_hash)

    directory.mkdir(parents=True, exist_ok=True)
    bundle = directory / f"isaaclab_usd_{digest.hexdigest()}"
    wrote_files = False
    if bundle.exists() and not bundle.is_dir():
        bundle.unlink(missing_ok=True)
    if not bundle.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temp_dir:
            staged = Path(temp_dir) / "layers"
            for path in ordered:
                target = staged / path.relative_to(view)
                target.parent.mkdir(parents=True, exist_ok=True)
                if copy_files:
                    shutil.copyfile(path, target)
                else:
                    _link_or_copy(path, target)
            try:
                staged.rename(bundle)
                wrote_files = True
            except OSError:
                if not bundle.is_dir():
                    raise
    if not wrote_files:
        for path in ordered:
            target = bundle / path.relative_to(view)
            valid = False
            if target.is_file():
                try:
                    with target.open("rb") as stream:
                        valid = hashlib.file_digest(stream, "sha256").digest() == file_hashes[path]
                except OSError:
                    valid = False
            if not valid:
                _atomic_materialize(path, target, copy_file=copy_files)
                wrote_files = True
    return bundle, sources, wrote_files


def _save_download(root: Path, view: Path, directory: Path, files: Sequence[Path]) -> str:
    """Copy a localized asset or rewritten USD tree from ``view`` into caller-owned ``directory``."""
    source = _get_asset_source(str(root))
    if root.suffix.lower() not in _USD_EXTENSIONS and root.suffix.lower() != ".usdz":
        target = _mirror_target(source, directory)
        _atomic_materialize(root, target, copy_file=True)
        with _LEASE_SOURCES_LOCK:
            _SAVED_SOURCES[os.path.abspath(target)] = (source, str(directory))
        return str(target)

    bundle, sources, _ = _publish_bundle(root, view, directory, files, copy_files=True)
    with _LEASE_SOURCES_LOCK:
        for path, item_source in sources.items():
            if item_source:
                _SAVED_SOURCES[os.path.abspath(bundle / path.relative_to(view))] = (item_source, str(directory))
    return str(bundle / root.relative_to(view))


def _atomic_materialize(source: Path, target: Path, *, copy_file: bool) -> None:
    """Expose ``source`` at ``target`` via a sibling temporary file and atomic rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{target}.lock"):
        temp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.partial")
        try:
            if copy_file:
                shutil.copyfile(source, temp)
            else:
                _link_or_copy(source, temp)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def _link_or_copy(source: Path, target: Path) -> None:
    """Expose ``source`` at ``target`` via hard link, falling back to a file copy across filesystems."""
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.ENOTSUP} and getattr(exc, "winerror", None) != 1:
            raise
        shutil.copyfile(source, target)


def _try_lock_owner(handle: BinaryIO) -> bool:
    """Try to acquire an exclusive non-blocking process lock on ``handle``."""
    if os.name == "nt":
        import msvcrt  # noqa: PLC0415

        handle.seek(0)
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    import fcntl  # noqa: PLC0415

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _unlock_owner(handle: BinaryIO) -> None:
    """Release an owner lock acquired by :func:`_try_lock_owner`."""
    if os.name == "nt":
        import msvcrt  # noqa: PLC0415

        handle.seek(0)
        with contextlib.suppress(OSError):
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl  # noqa: PLC0415

    with contextlib.suppress(OSError):
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _views_directory() -> Path:
    """Return the writable parent directory for process-locked asset views."""
    views = _cache_directory() / "views"
    try:
        views.mkdir(mode=0o700, parents=True, exist_ok=True)
        return views
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "isaaclab_ovstorage_views"
        fallback.mkdir(mode=0o700, parents=True, exist_ok=True)
        return fallback


def _recover_views(views: Path) -> None:
    """Remove view directories left behind by terminated processes."""
    for old in views.iterdir():
        if not re.fullmatch(r"[0-9a-f]{32}", old.name) or old.is_symlink() or not old.is_dir():
            continue
        try:
            owner = (old / "owner").open("a+b")
        except OSError:
            continue
        try:
            locked = _try_lock_owner(owner)
        finally:
            if "locked" in locals() and locked:
                _unlock_owner(owner)
            owner.close()
        if locked:
            shutil.rmtree(old, ignore_errors=True)


def _process_lease() -> _AssetLease:
    """Return the active process's shared asset view lease for the current cache root."""
    views = _views_directory().resolve()
    key = (os.getpid(), views)
    with _PROCESS_LEASES_LOCK:
        lease = _PROCESS_LEASES.get(key)
        if lease is None:
            lease = _AssetLease(views)
            _PROCESS_LEASES[key] = lease
            atexit.register(lease.close)
        return lease


class _CacheInvalidator(ovstorage.LayerBase):
    """Absorb local cache-invalidation deletes so origin servers are never mutated."""

    async def delete(self, address: str, **kwargs: Any) -> None:
        return None


class _AssetLease(contextlib.ExitStack):
    """Process-locked filesystem view holding localized assets and ``ByteCache`` leases."""

    def __init__(self, views: Path | None = None) -> None:
        super().__init__()
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self.active = False
        self._sources: list[str] = []
        self._delegates: list[ovstorage.LocalDelegate] = []
        self._resolved_roots: dict[tuple[str, Any], tuple[str, tuple[Path, ...], frozenset[str]]] = {}
        self.directory = (views if views is not None else _views_directory()) / uuid.uuid4().hex
        self.callback(self._close_delegates)

    def ensure_active(self) -> None:
        """Lazily create and lock this view directory on first materialization."""
        with self._lock:
            if not self.active:
                views = self.directory.parent
                with FileLock(str(views / "sessions.lock")):
                    _recover_views(views)
                    self.directory.mkdir(mode=0o700)
                    owner = (self.directory / "owner").open("a+b")
                    if not _try_lock_owner(owner):
                        owner.close()
                        shutil.rmtree(self.directory, ignore_errors=True)
                        raise OSError(f"Unable to lock asset view '{self.directory}'")
                self.callback(self._remove_view, owner)
                self.callback(self._forget_sources)
                self.active = True

    def prepare(self, path: Path) -> None:
        """Ensure the view directory is active and create ``path``'s parent directory."""
        self.ensure_active()
        path.parent.mkdir(parents=True, exist_ok=True)

    def publish_remote(self, payload: bytes | Path | ovstorage.LocalDelegate, path: Path, source: str) -> None:
        """Expose a cached remote asset or raw payload at ``path`` for the lease lifetime."""
        with self._lock:
            if isinstance(payload, ovstorage.LocalDelegate):
                self._delegates.append(payload)
                self.prepare(path)
                _link_or_copy(Path(payload.path), path)
            elif isinstance(payload, Path):
                self.prepare(path)
                _link_or_copy(payload, path)
            else:
                self.prepare(path)
                path.write_bytes(payload)
            self.record(path, source)

    def lookup_bundle(self, root: str, context: Any) -> str | None:
        """Return an already-localized USD root path when all bundle files remain intact."""
        with self._lock:
            entry = self._resolved_roots.get((root, context))
            if entry is None:
                return None
            published, bundle_files, _ = entry
            if all(path.is_file() for path in bundle_files):
                return published
            self._resolved_roots.pop((root, context), None)
            return None

    def invalidate_source(self, url: str) -> None:
        """Drop cached USD root lookups whose dependency closure includes ``url``."""
        with self._lock:
            stale = [
                key for key, (_, _, remote_urls) in self._resolved_roots.items() if key[0] == url or url in remote_urls
            ]
            for key in stale:
                self._resolved_roots.pop(key, None)

    def publish_bundle(
        self,
        root: Path,
        stage_lease: _AssetLease,
        files: Sequence[Path],
        *,
        cache_key: tuple[str, Any] | None = None,
        remote_urls: frozenset[str] = frozenset(),
    ) -> str:
        """Publish a staged USD bundle into this view and adopt its active ``ByteCache`` leases."""
        with self._lock:
            self.ensure_active()
            bundle, sources, wrote_files = _publish_bundle(
                root, stage_lease.directory, self.directory, files, copy_files=False
            )
            if wrote_files:
                self._delegates.extend(stage_lease.take_delegates())
            bundle_files = tuple(bundle / path.relative_to(stage_lease.directory) for path in files)
            for path, item_source in sources.items():
                if item_source:
                    self.record(bundle / path.relative_to(stage_lease.directory), item_source)
            published = str(bundle / root.relative_to(stage_lease.directory))
            if cache_key is not None:
                self._resolved_roots[cache_key] = (published, bundle_files, remote_urls)
            return published

    def take_delegates(self) -> list[ovstorage.LocalDelegate]:
        """Transfer ownership of held ``LocalDelegate`` leases out of this staging view."""
        with self._lock:
            delegates = self._delegates
            self._delegates = []
            return delegates

    def record(self, path: Path, source: str) -> None:
        """Associate ``path`` in this view with its original ``source``."""
        key = os.path.abspath(path)
        with _LEASE_SOURCES_LOCK:
            _LEASED_SOURCES[key] = source
        with self._lock:
            self._sources.append(key)

    def __exit__(self, *exc_details: Any) -> bool:
        """Release leases and remove this view only from the process that created it."""
        if os.getpid() != self._pid:
            return False
        with _PROCESS_LEASES_LOCK:
            key = (self._pid, self.directory.parent.resolve())
            if _PROCESS_LEASES.get(key) is self:
                _PROCESS_LEASES.pop(key, None)
        with self._lock:
            return super().__exit__(*exc_details)

    def _close_delegates(self) -> None:
        while self._delegates:
            _close_delegate(self._delegates.pop())

    def _remove_view(self, owner: BinaryIO) -> None:
        with FileLock(str(self.directory.parent / "sessions.lock")):
            _unlock_owner(owner)
            owner.close()
            shutil.rmtree(self.directory, ignore_errors=True)

    def _forget_sources(self) -> None:
        with _LEASE_SOURCES_LOCK:
            for key in self._sources:
                _LEASED_SOURCES.pop(key, None)
