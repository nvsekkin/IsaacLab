# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Asset locations and single-file access for readers that require bytes or a filesystem path.

Pass original identifiers to OpenUSD for composition. The host's OVStorage resolver
provides remote layers, including references, payloads and packages.
"""

import asyncio
import contextlib
import filecmp
import functools
import hashlib
import io
import logging
import os
import posixpath
import re
import shutil
import tempfile
import threading
import uuid
import warnings
from collections.abc import Coroutine, Iterator, Sequence
from multiprocessing.util import Finalize
from pathlib import Path
from typing import Any, BinaryIO, Literal, NotRequired, TypedDict, TypeVar
from urllib.parse import urlparse

import ovstorage
from filelock import FileLock
from ovstorage.byte_cache import ByteCache
from ovstorage.plugin import PluginBackend
from ovstorage.redirect_follower import RedirectFollower

from ..paths import ISAACLAB_ROOT

logger = logging.getLogger(__name__)

_MAX_CACHE_BYTES = 10 * 1024**3
_T = TypeVar("_T")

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
_ISAAC_SIM_ASSET_RELEASE = "6.3"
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


class _FileSession:
    """Keep native delegates alive for readers that only accept a filename."""

    def __init__(self) -> None:
        parent = os.getenv("XDG_CACHE_HOME") or os.getenv("LOCALAPPDATA") or Path.home() / ".cache"
        self.root = Path(parent).absolute() / "isaaclab" / "ovstorage"
        self.sources: dict[str, tuple[str, str | None]] = {}
        self.borrowed: dict[str, tuple[str, str]] = {}
        self.lock = threading.RLock()
        self._stacks: dict[tuple, ovstorage.LayerBase] = {}
        self._loop: ovstorage.OwnedLoop | None = None
        self._directory: Path | None = None
        self._resources = contextlib.ExitStack()
        # Bind cleanup to this session, including normal multiprocessing worker exit.
        self.close = Finalize(None, self._resources.close, exitpriority=0)

    def run(self, operation: Coroutine[Any, Any, _T]) -> _T:
        with self.lock:
            if self._loop is None:
                self._loop = self._resources.enter_context(ovstorage.OwnedLoop())
                self._resources.callback(self._stacks.clear)
            loop = self._loop.loop
        return asyncio.run_coroutine_threadsafe(operation, loop).result()

    def stack(self, url: str, *, fill: bool = False) -> ovstorage.LayerBase:
        """Only the redirect follower can materialize a miss. The bare remote provider can still stat."""
        kind, config = _connection(url)
        key = (kind, tuple(config.items()), fill)
        with self.lock:
            if key not in self._stacks:
                request = ovstorage.ConnectionRequest(kind)
                for name, value in config.items():
                    request.add_config(name, ovstorage.ConfigValue.string(value))
                cache = {
                    "cache_root": ovstorage.ConfigValue.string(str(self.root / "blobs")),
                    "state_root": ovstorage.ConfigValue.string(str(self.root / "state")),
                    "max_bytes": ovstorage.ConfigValue.int_(_MAX_CACHE_BYTES),
                }
                stack = ovstorage.Stack(root="cache").with_registry(
                    ovstorage.PluginRegistry([ovstorage.bundled_plugins_dir()])
                )
                stack.wrapper(ByteCache("cache", "redirects" if fill else "origin", cache))
                if fill:
                    stack.wrapper(RedirectFollower("redirects", "origin"))
                stack.backend(PluginBackend(kind, "origin")).connection("origin", request)
                self._stacks[key] = self.run(stack.build())
            return self._stacks[key]

    def materialize(self, url: str) -> ovstorage.LocalDelegate:
        """Borrow one file from OVStorage, sharing cold downloads across workers."""
        try:
            lookup = self.stack(url)
            try:
                return self.run(lookup.materialize(url))
            except ovstorage.UnsupportedError:
                stripe = hashlib.sha256(ovstorage.address.parse(url).encode()).hexdigest()[:2]
                with FileLock(self.root / f"fill-{stripe}.lock"):
                    return self.run(self.stack(url, fill=True).materialize(url))
        except ovstorage.NotFoundError as exc:
            raise FileNotFoundError(url) from exc
        except ovstorage.Error as exc:
            raise RuntimeError(f"Unable to retrieve '{url}' ({exc})") from exc

    def borrow(self, url: str, refresh: bool) -> str:
        """Preserve the filename for format-sensitive readers such as ONNX and NumPy."""
        with self.lock:
            if not refresh and url in self.borrowed:
                return self.borrowed[url][0]
        with contextlib.ExitStack() as pending:
            delegate = pending.enter_context(self.materialize(url))
            with self.lock:
                previous = self.borrowed.get(url)
                if previous and previous[1] == delegate.path:
                    return previous[0]
                if self._directory is None:
                    self._directory = _new_view(self.root / "views", self._resources)
                relative = _mirror_path(url)
                target = self._directory / relative
                if previous or os.path.lexists(target):
                    target = self._directory / uuid.uuid4().hex / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(delegate, target)
                except OSError:
                    shutil.copyfile(delegate, target)
                self._resources.enter_context(pending.pop_all())
                self.sources[str(target)] = (url, None)
                self.borrowed[url] = (str(target), delegate.path)
                return str(target)


@functools.cache
def _files() -> _FileSession:
    return _FileSession()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_files.cache_clear)


def unmirror_file_path(path: str, *, leased_only: bool = False) -> str:
    """Return a retrieved file's URL, or ``""`` if unknown. Set ``leased_only`` to exclude persistent copies."""
    source, saved_dir = _files().sources.get(os.path.abspath(path), ("", None))
    return "" if leased_only and saved_dir is not None else source


def check_file_path(path: str) -> Literal[0, 1, 2]:
    """Check availability without downloading the file.

    A missing remote file stays missing even if an earlier borrow is still open. During an outage, the cache
    can serve the last validated revision.

    Args:
        path: Local path or remote URL.

    Returns:
        ``0`` if unavailable, ``1`` for a local file, or ``2`` for a remote asset.
    """
    if os.path.isfile(path):
        return 1
    if not _is_remote_path(path):
        return 0
    url = path.replace(os.sep, "/")
    files = _files()
    try:
        files.run(files.stack(url).stat(url))
    except ovstorage.NotFoundError:
        return 0
    except ovstorage.Error:
        try:
            files.run(files.stack(url).materialize(url)).close()
        except ovstorage.Error:
            return 0
    return 2


@contextlib.contextmanager
def lease_file_path(path: str) -> Iterator[str]:
    """Borrow a read-only file for the duration of the context. The native path may have no extension."""
    if os.path.isfile(path):
        yield os.path.abspath(path)
    elif _is_remote_path(path):
        with _files().materialize(path.replace(os.sep, "/")) as delegate:
            yield delegate.path
    else:
        raise FileNotFoundError(path)


def retrieve_file_path(path: str, download_dir: str | None = None, force_download: bool = False) -> str:
    """Return a named local file for a filesystem reader.

    Pass the original identifier to OpenUSD for composition. This function retrieves one file, not its dependencies.

    Args:
        path: Local path, remote URL, or a path returned by an earlier retrieval.
        download_dir: Save an independent copy here. Otherwise reuse a prior save or borrow until process exit.
        force_download: Revalidate a borrowed file or overwrite a saved copy. Earlier borrows stay valid.

    Returns:
        The local path. Do not modify borrowed files.

    Raises:
        FileNotFoundError: When the requested file is missing.
        RuntimeError: When the download fails.
    """
    files = _files()
    source, saved_dir = files.sources.get(os.path.abspath(path), (path, None))
    if not _is_remote_path(source):
        if not os.path.isfile(source):
            raise FileNotFoundError(source)
        return os.path.abspath(source)
    url = source.replace(os.sep, "/")
    download_dir = os.path.abspath(download_dir) if download_dir else saved_dir
    if download_dir is not None:
        return _save(url, download_dir, force_download)
    return files.borrow(url, force_download)


def read_file(path: str) -> io.BytesIO:
    """Read a local or remote file into memory, releasing the delegate after the read.

    Args:
        path: The path to the file.

    Raises:
        FileNotFoundError: When the file does not exist.
        RuntimeError: When the remote file cannot be downloaded.

    Returns:
        The content of the file.
    """
    with lease_file_path(path) as local, open(local, "rb") as f:
        return io.BytesIO(f.read())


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


def _is_remote_path(path: str) -> bool:
    """Return whether a path has a URL scheme rather than a Windows drive letter."""
    return len(urlparse(path).scheme) > 1 and not os.path.isabs(path)


def _connection(url: str) -> tuple[str, dict[str, str]]:
    """OVStorage backend kind and connection configuration of the server holding ``url``."""
    parsed = urlparse(url)
    if parsed.scheme == "omniverse":
        return "nucleus", {"server": parsed.netloc}
    origin = f"{parsed.scheme}://{parsed.netloc}"
    # asset region profiles' object-storage endpoints are fetched through their CDNs: they are faster,
    # and the China endpoint refuses anonymous reads; addresses keep naming the endpoint
    cdn_url = next(
        (profile["cdn_url"] for profile in _STORAGE_PROFILES.values() if profile.get("endpoint") == parsed.netloc),
        f"{origin}/",
    )
    return "http", {"prefix": f"{origin}/", "root_url": cdn_url}


def _mirror_path(url: str) -> str:
    """Path of a local copy of ``url`` relative to the directory holding it, laid out like the server.

    The scheme and host are part of the layout so that two servers exposing the same path (for instance a cloud and
    an on-prem Nucleus) do not share a copy.
    """
    parsed = urlparse(url)
    # ':' (port separator) is not a valid path character on Windows
    netloc = parsed.netloc.replace(":", "_")
    return os.path.join(parsed.scheme, netloc, *posixpath.normpath("/" + parsed.path).lstrip("/").split("/"))


def _new_view(root: Path, resources: contextlib.ExitStack) -> Path:
    """Reclaim abandoned filename aliases without touching OVStorage's files."""
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".lock"):
        for view in root.glob("lease-*"):
            try:
                _lock_view(view).close()
            except OSError:
                continue
            shutil.rmtree(view, ignore_errors=True)
        directory = Path(tempfile.mkdtemp(prefix="lease-", dir=root))
        resources.callback(shutil.rmtree, directory, ignore_errors=True)
        resources.enter_context(_lock_view(directory))
        return directory


def _lock_view(directory: Path) -> BinaryIO:
    """The descriptor owns the lock; closing an inherited descriptor must not unlock the parent's view."""
    stream = open(directory / ".active", "a+b")  # noqa: SIM115
    try:
        if os.name == "nt":
            import msvcrt  # noqa: PLC0415

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def _save(url: str, download_dir: str, force_download: bool) -> str:
    """Serialize refreshes of a caller-owned copy, falling back to it only during an outage."""
    target = os.path.join(download_dir, _mirror_path(url))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    files = _files()
    with FileLock(f"{target}.lock"):
        try:
            delegate = files.materialize(url)
        except RuntimeError:
            # a saved copy stands in for the server only while the server cannot be reached
            if not os.path.isfile(target) or not _server_unreachable(url):
                raise
            logger.warning(
                "Asset server did not respond for '%s'. Using the saved copy at '%s', which may be out of date.",
                url,
                target,
            )
        else:
            with delegate:
                if (
                    force_download
                    or not os.path.isfile(target)
                    or not filecmp.cmp(target, delegate.path, shallow=False)
                ):
                    _copy_atomically(delegate.path, target)
    files.sources[os.path.abspath(target)] = (url, download_dir)
    return target


def _server_unreachable(url: str) -> bool:
    """Whether the server holding ``url`` cannot be reached at the moment."""
    try:
        files = _files()
        files.run(files.stack(url).stat(url))
    except ovstorage.TransientBucketError:
        return True
    except ovstorage.Error:
        return False
    return False


def _copy_atomically(source: str, target: str) -> None:
    """Replace ``target`` with an independent copy of ``source``, so readers never see a partial file."""
    temporary_path = f"{target}.{uuid.uuid4().hex}.partial"
    try:
        shutil.copyfile(source, temporary_path)
        os.replace(temporary_path, target)
    finally:
        with contextlib.suppress(OSError):
            os.remove(temporary_path)
