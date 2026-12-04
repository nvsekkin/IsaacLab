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
"""Built OVStorage stack per ``(origin, cache_dir)``, since each OVStorage connection serves one origin."""

_LEASE_SOURCES_LOCK = threading.Lock()
"""Guards source lookup tables for leased and saved asset copies."""

_LEASED_SOURCES: dict[str, str] = {}
"""Original source URI or local path of each currently leased asset copy."""

_SAVED_SOURCES: dict[str, tuple[str, str]] = {}
"""Original source and ``download_dir`` of each persistent caller-saved copy."""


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


def _ovstorage_stack(url: str, *, cache_bytes: bool = False) -> ovstorage.LayerBase:
    """Return the OVStorage stack serving ``url``'s origin, building it on first use."""
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    cache_dir = None
    if cache_bytes:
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
                stack = stack.wrapper(_CacheReads(name="reads", layer_type="wrapper", inner="redirects")).wrapper(
                    ByteCache(
                        "cache",
                        "reads",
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


def _remote_exists(url: str) -> bool:
    """Return whether ``url`` exists on the remote server or in the local byte cache."""
    url = url.replace(os.sep, "/")
    try:
        _ovstorage_run(_ovstorage_stack(url, cache_bytes=True).stat(url))
        return True
    except ovstorage.NotFoundError:
        return False
    except ovstorage.Error:
        with contextlib.suppress(FileNotFoundError, RuntimeError):
            delegate = _open_cached_delegate(url)
            if delegate is not None:
                _close_delegate(delegate)
                return True
        return False


def _open_cached_delegate(url: str) -> ovstorage.LocalDelegate | None:
    """Pin and return a ``ByteCache`` local delegate for ``url``, or ``None`` on cache miss."""
    stack = _ovstorage_stack(url, cache_bytes=True)
    try:
        return _ovstorage_run(stack.materialize(url))
    except ovstorage.NotFoundError as exc:
        raise FileNotFoundError(f"Unable to find the file: {url}") from exc
    except ovstorage.UnsupportedError:
        return None
    except ovstorage.Error as exc:
        raise RuntimeError(f"Unable to copy file: '{url}' ({exc})") from exc


def _close_delegate(delegate: ovstorage.LocalDelegate) -> None:
    """Release an ``ovstorage.LocalDelegate`` lease on the OVStorage event loop."""
    _ovstorage_run(delegate.__aexit__(None, None, None))


def _remote_read(url: str, *, force_download: bool = False, lease: bool = False) -> bytes | ovstorage.LocalDelegate:
    """Read ``url``, returning a pinned ``LocalDelegate`` when ``lease`` is true and cacheable."""
    url = url.replace(os.sep, "/")
    if not force_download:
        delegate = _open_cached_delegate(url)
        if delegate is not None:
            if lease:
                return delegate
            try:
                return Path(delegate.path).read_bytes()
            finally:
                _close_delegate(delegate)
    stack = _ovstorage_stack(url, cache_bytes=not force_download)
    try:
        data, info = _ovstorage_run(stack.read_bytes(url))
    except ovstorage.NotFoundError as exc:
        raise FileNotFoundError(f"Unable to find the file: {url}") from exc
    except ovstorage.Error as exc:
        raise RuntimeError(f"Unable to copy file: '{url}' ({exc})") from exc
    if lease and not force_download and getattr(info, "etag_strength", None) == "strong":
        delegate = _open_cached_delegate(url)
        if delegate is not None:
            return delegate
    return data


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

    return 2 if _remote_exists(path) else 0


def retrieve_file_path(path: str, download_dir: str | None = None, force_download: bool = False) -> str:
    """Retrieves the path to a file on the Nucleus Server or locally.

    USD layers are localized in the bound resolver context without modifying authored files or
    cached blobs. With an explicit ``download_dir``, the caller owns a persistent saved copy;
    otherwise localized USD assets remain available until process exit and non-USD downloads
    persist under the system temporary directory.
    Unresolved references retain their anchors; USD decides which the selected composition requires.
    MDL modules, UDIM textures, and USDZ contents keep their native loader's dependency handling.
    Localization does not validate composition or rendering readiness.

    Args:
        path: The path to the file.
        download_dir: Optional directory for a persistent caller-owned copy. Defaults to None,
            which keeps localized USD assets in the shared cache until process exit, saves non-USD
            downloads under the system temporary directory, or reuses the saved directory when
            refreshing a previously saved copy.
        force_download: Whether to force download the file from the Nucleus Server. Defaults to False.

    Returns:
        The path to the file on the local machine.

    Raises:
        FileNotFoundError: When the requested file cannot be resolved or found.
        RuntimeError: When a download fails or a resolved USD copy cannot be saved.
    """
    with contextlib.ExitStack() as lifetime:
        lease = lifetime.enter_context(_AssetLease())
        result, effective_dir = _localize(path, lease, download_dir, force_download)
        if lease.active and effective_dir is None:
            atexit.register(lifetime.pop_all().close)
        return result


def _localize(path: str, lease: _AssetLease, download_dir: str | None, force_download: bool) -> tuple[str, str | None]:
    """Localize ``path`` into ``lease`` and optionally save a caller-owned copy to ``download_dir``."""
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
    if root_suffix in _USD_EXTENSIONS:
        from pxr import Ar, Sdf, UsdShade, UsdUtils  # noqa: PLC0415

        resolver = Ar.GetResolver()
        if not _is_remote_path(root):
            resolved = resolver.Resolve(root)
            if not resolved:
                raise FileNotFoundError(f"Unable to resolve the file: {root}")
            root = str(resolved)
    root = root.replace(os.sep, "/") if _is_remote_path(root) else os.path.abspath(root)
    localized: dict[str, str] = {}
    view_dir = str(lease.directory)

    def localize(source: str) -> str:
        if source in localized:
            return localized[source]
        remote = _is_remote_path(source)
        if remote:
            name = posixpath.basename(urlparse(source).path) or "asset"
            local_path = str(lease.directory / "raw" / str(len(localized)) / name)
            lease.publish_remote(
                _remote_read(source, force_download=force_download, lease=True), Path(local_path), source
            )
        else:
            if not os.path.isfile(source):
                raise FileNotFoundError(f"Unable to find the file: {source}")
            local_path = source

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
            nonlocal changed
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
                exists = check_file_path(dependency)
                if ref.endswith(".mdl"):
                    # Keep native module names; anchor explicit paths to the source, not the download mirror.
                    resolved = dependency if exists or identifier != ref else identifier
                elif exists:
                    resolved = localize(dependency)
                else:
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
        result = localize(root)
        if download_dir is not None and Path(result).is_relative_to(lease.directory):
            result = _save_download(
                Path(result),
                lease.directory,
                Path(download_dir).resolve(),
                [Path(p) for p in localized.values() if Path(p).is_relative_to(lease.directory)],
            )
        return result, download_dir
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
    if not _is_remote_path(path):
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


def _save_download(root: Path, view: Path, directory: Path, files: Sequence[Path]) -> str:
    """Copy a localized asset or rewritten USD tree from ``view`` into caller-owned ``directory``."""
    source = _get_asset_source(str(root))
    if root.suffix.lower() not in _USD_EXTENSIONS and root.suffix.lower() != ".usdz":
        url = urlparse(source.replace(os.sep, "/"))
        parts = [url.scheme, url.netloc.replace(":", "_"), *url.path.strip("/").split("/")]
        if any(part in {"", ".", ".."} or ntpath.basename(part) != part for part in parts):
            parts = [hashlib.sha256(source.encode()).hexdigest()[:16], root.name]
        target = directory.joinpath(*parts)
        _atomic_copy(root, target)
        with _LEASE_SOURCES_LOCK:
            _SAVED_SOURCES[os.path.abspath(target)] = (source, str(directory))
        return str(target)

    ordered = sorted(set(files))
    sources = {path: _get_asset_source(str(path)) for path in ordered}
    digest = hashlib.sha256()
    for path in ordered:
        digest.update(os.fsencode(path.relative_to(view).as_posix()) + b"\0")
        digest.update(os.fsencode(sources[path]) + b"\0")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    directory.mkdir(parents=True, exist_ok=True)
    bundle = directory / f"isaaclab_usd_{digest.hexdigest()}"
    if not bundle.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temp_dir:
            staged = Path(temp_dir) / "layers"
            for path in ordered:
                copy = staged / path.relative_to(view)
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, copy)
            try:
                staged.rename(bundle)
            except OSError:
                if not bundle.is_dir():
                    raise
    with _LEASE_SOURCES_LOCK:
        for path, item_source in sources.items():
            if item_source:
                _SAVED_SOURCES[os.path.abspath(bundle / path.relative_to(view))] = (item_source, str(directory))
    return str(bundle / root.relative_to(view))


def _atomic_copy(source: Path, target: Path) -> None:
    """Copy ``source`` to ``target`` via a sibling temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{target}.lock"):
        temp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.partial")
        try:
            shutil.copyfile(source, temp)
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


class _CacheReads(ovstorage.LayerBase):
    """Force ``ByteCache.materialize`` to fail on cache misses without spooling temporary files."""

    async def materialize(self, address: str, **kwargs: Any) -> ovstorage.LocalDelegate:
        raise ovstorage.UnsupportedError("cache miss")


class _AssetLease(contextlib.ExitStack):
    """Process-locked filesystem view holding localized assets and ``ByteCache`` leases."""

    def __init__(self) -> None:
        super().__init__()
        self._pid = os.getpid()
        self.active = False
        self._sources: list[str] = []
        self.directory = _views_directory() / uuid.uuid4().hex

    def prepare(self, path: Path) -> None:
        """Lazily create and lock this view directory when a localized file is materialized."""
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
        path.parent.mkdir(parents=True, exist_ok=True)

    def publish_remote(self, payload: bytes | ovstorage.LocalDelegate, path: Path, source: str) -> None:
        """Expose a cached remote asset or raw payload at ``path`` for the lease lifetime."""
        if isinstance(payload, ovstorage.LocalDelegate):
            self.callback(_close_delegate, payload)
            self.prepare(path)
            _link_or_copy(Path(payload.path), path)
        else:
            self.prepare(path)
            path.write_bytes(payload)
        self.record(path, source)

    def record(self, path: Path, source: str) -> None:
        """Associate ``path`` in this view with its original ``source``."""
        key = os.path.abspath(path)
        with _LEASE_SOURCES_LOCK:
            _LEASED_SOURCES[key] = source
        self._sources.append(key)

    def __exit__(self, *exc_details: Any) -> bool:
        """Release leases and remove this view only from the process that created it."""
        if os.getpid() != self._pid:
            return False
        return super().__exit__(*exc_details)

    def _remove_view(self, owner: BinaryIO) -> None:
        with FileLock(str(self.directory.parent / "sessions.lock")):
            _unlock_owner(owner)
            owner.close()
            shutil.rmtree(self.directory, ignore_errors=True)

    def _forget_sources(self) -> None:
        with _LEASE_SOURCES_LOCK:
            for key in self._sources:
                _LEASED_SOURCES.pop(key, None)
