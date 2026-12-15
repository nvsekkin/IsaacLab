# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Named views of assets materialized by OVStorage.

OVStorage owns each materialized file, whether it is cached or temporary. An :class:`AssetLease` holds the
delegates for a file and its dependencies and gives them the filenames and relative layout their readers expect.
Use ``spawn``, a clean ``forkserver``, or start workers before the first remote access.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import os
import shutil
import tempfile
import threading
import uuid
from collections.abc import Coroutine, Iterator, Mapping
from multiprocessing.util import Finalize
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

import ovstorage
from filelock import FileLock
from ovstorage.byte_cache import ByteCache
from ovstorage.plugin import PluginBackend
from ovstorage.redirect_follower import RedirectFollower

_MAX_CACHE_BYTES = 10 * 1024**3
"""Eviction target in bytes. OVStorage keeps borrowed files pinned regardless of the target."""

_Connection = tuple[str, Mapping[str, str]]
_T = TypeVar("_T")


def cache_directory() -> Path:
    """Return the local OVStorage cache directory.

    The SQLite index requires local storage. Set ``XDG_CACHE_HOME`` when the home directory is on a network drive.
    """
    parent = os.getenv("XDG_CACHE_HOME") or os.getenv("LOCALAPPDATA") or Path.home() / ".cache"
    return Path(parent).absolute() / "isaaclab" / "ovstorage"


class _Session:
    """Share connections and a default borrow across threads, never across a fork."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.sources: dict[str, tuple[str, str | None]] = {}
        self._stacks: dict[tuple, ovstorage.LayerBase] = {}
        self._loop: ovstorage.OwnedLoop | None = None
        self._lease: AssetLease | None = None
        # Release connections after the leases, including in multiprocessing workers.
        Finalize(None, self.close, exitpriority=0)

    @property
    def lease(self) -> AssetLease:
        """Default borrow for callers that receive a path rather than an explicit lease."""
        with self.lock:
            if self._lease is None or self._lease.closed:
                self._lease = AssetLease()
            return self._lease

    def close(self) -> None:
        """End the default borrow and stop the loop after releasing the stacks."""
        if self._lease is not None:
            self._lease.close()
            self._lease = None
        self._stacks.clear()
        if self._loop is not None:
            self._loop.close()
            self._loop = None

    def _run(self, operation: Coroutine[Any, Any, _T]) -> _T:
        with self.lock:
            if self._loop is None:
                self._loop = ovstorage.OwnedLoop()
            loop = self._loop.loop
        return asyncio.run_coroutine_threadsafe(operation, loop).result()

    def _stack(self, connection: _Connection, *, fill: bool = False) -> ovstorage.LayerBase:
        """Only the fill stack can stage bytes. HTTP and Nucleus leaves can stat but cannot materialize a miss."""
        kind, config = connection
        directory = cache_directory()
        key = (directory, kind, tuple(sorted(config.items())), fill)
        with self.lock:
            if key in self._stacks:
                return self._stacks[key]
            request = ovstorage.ConnectionRequest(kind)
            for name, value in config.items():
                request.add_config(name, ovstorage.ConfigValue.string(value))
            cache = {
                "cache_root": ovstorage.ConfigValue.string(str(directory / "blobs")),
                "state_root": ovstorage.ConfigValue.string(str(directory / "state")),
                "max_bytes": ovstorage.ConfigValue.int_(_MAX_CACHE_BYTES),
                "lost_backing_fallback": ovstorage.ConfigValue.bool_(False),
            }
            registry = ovstorage.PluginRegistry([ovstorage.bundled_plugins_dir()])
            stack = ovstorage.Stack(root="cache").with_registry(registry)
            stack.wrapper(ByteCache("cache", "redirects" if fill else "origin", cache))
            if fill:
                stack.wrapper(RedirectFollower("redirects", "origin"))
            stack.backend(PluginBackend(kind, "origin")).connection("origin", request)
            self._stacks[key] = self._run(stack.build())
            return self._stacks[key]

    def stat(self, url: str, connection: _Connection) -> ovstorage.Info:
        """Ask the origin for the current revision without downloading it."""
        return self._run(self._stack(connection).stat(url))

    def is_cached(self, url: str, connection: _Connection) -> bool:
        """Check offline availability without filling the cache."""
        try:
            self._run(self._stack(connection).materialize(url)).close()
        except ovstorage.Error:
            return False
        return True

    def fetch(self, url: str, connection: _Connection) -> ovstorage.LocalDelegate:
        """Materialize one asset. The caller closes the returned delegate."""
        try:
            lookup = self._stack(connection)
            try:
                return self._run(lookup.materialize(url))
            except ovstorage.UnsupportedError:
                # The fill stack checks again under the lock so concurrent misses share one download.
                stripe = hashlib.sha256(ovstorage.address.parse(url).encode()).hexdigest()[:2]
                with FileLock(cache_directory() / f"fill-{stripe}.lock"):
                    return self._run(self._stack(connection, fill=True).materialize(url))
        except ovstorage.NotFoundError as exc:
            raise FileNotFoundError(f"Unable to find the file: {url}") from exc
        except ovstorage.Error as exc:
            raise RuntimeError(f"Unable to retrieve '{url}' ({exc})") from exc


@functools.cache
def session() -> _Session:
    """Look up the current process's session. Its finalizers own cleanup independently of this lookup."""
    return _Session()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=session.cache_clear)


class AssetLease(contextlib.AbstractContextManager):
    """Hold OVStorage delegates and their named views until the last reader is done.

    A view can share its inode with the cache. Do not modify it. Use a download directory for independent copies.

    .. code-block:: python

        from isaaclab.utils.assets import lease_file_path

        with lease_file_path(url) as lease:
            data = parse(lease.path)
    """

    def __init__(self) -> None:
        self.path = ""
        """Local path of the asset returned by :func:`~isaaclab.utils.assets.lease_file_path`."""
        self._session = session()
        self._directory: Path | None = None
        self._presented: dict[str, tuple[str, str]] = {}
        self._lock = threading.RLock()
        self._resources = contextlib.ExitStack()
        # Capture only the resources: a bound method of this lease would keep it alive.
        self._release = Finalize(self, _release, (self._lock, self._resources), exitpriority=1)

    @property
    def closed(self) -> bool:
        """Whether this lease has released its files."""
        return not self._release.still_active()

    def close(self) -> None:
        """Release the delegates and views once, in the process that borrowed them."""
        self._release()

    def __exit__(self, *exc_details: Any) -> None:
        self.close()

    @contextlib.contextmanager
    def _access(self) -> Iterator[None]:
        # Check before acquiring a lock that may have been held by another thread at fork.
        if self._session is not session():
            raise RuntimeError("An asset lease cannot be used in a forked child.")
        with self._lock:
            if self.closed:
                raise ValueError("The asset lease is closed.")
            yield

    @property
    def directory(self) -> Path:
        """Directory for named views and rewritten layers, created only when needed."""
        with self._access():
            if self._directory is None:
                self._directory = _new_view(self._resources)
            return self._directory

    def presented(self, source: str) -> str:
        """Return the latest borrowed revision of this source, or an empty string."""
        with self._access():
            return self._presented.get(source, ("", ""))[0]

    def present(self, delegate: ovstorage.LocalDelegate, relative_path: str, source: str) -> str:
        """Take ownership of a delegate and present it under the name its readers expect."""
        with contextlib.ExitStack() as pending:
            pending.enter_context(delegate)
            with self._access():
                previous = self._presented.get(source)
                if previous and previous[1] == delegate.path:
                    return previous[0]
                path = self.directory / relative_path
                # Never overwrite a borrowed revision: it may be a hard link to the cache.
                if previous or os.path.lexists(path):
                    path = self.directory / uuid.uuid4().hex / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(delegate, path)
                except OSError:
                    shutil.copyfile(delegate, path)
                self.register(str(path), source)
                self._presented[source] = (str(path), delegate.path)
                self._resources.enter_context(pending.pop_all())
                return str(path)

    def register(self, path: str, source: str) -> None:
        """Remember the source of a view or rewritten layer for portable exports."""
        with self._access():
            key = os.path.abspath(path)
            self._session.sources[key] = (source, None)
            self._resources.callback(self._session.sources.pop, key, None)


def _release(lock: threading.RLock, resources: contextlib.ExitStack) -> None:
    with lock:
        resources.close()


def _new_view(resources: contextlib.ExitStack) -> Path:
    """Reclaim abandoned views by lock ownership, independent of process identifiers."""
    root = cache_directory() / "views"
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
    """Keep the view locked until the stream closes, including on abrupt process exit."""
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
