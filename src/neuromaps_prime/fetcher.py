"""Helpers for grabbing from remote repositories."""

import hashlib
import json
import logging
import random
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlparse, urlsplit, urlunsplit

import requests
from filelock import FileLock

from neuromaps_prime import remote

_STORAGES = {
    "osf": remote.OSFStorage(),
    "github": remote.GitHubStorage(),
    "gin": remote.GINStorage(),
}
_HOST_MAP = {
    "osf.io": _STORAGES["osf"],
    "raw.githubusercontent.com": _STORAGES["github"],
    "gin.g-node.org": _STORAGES["gin"],
}

# Transient HTTP statuses worth retrying
_RETRYABLE_STATUS = {403, 429, 500, 502, 503, 504}
# Connection-level failures worth retrying (drops, timeouts, interrupted streams).
_RETRYABLE_EXC = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)
_MAX_ATTEMPTS = 10
_MAX_DELAY_S = 90

# Download index stored inside the cache dir (normalized URI -> filename).
_MANIFEST_NAME = ".neuromaps_manifest.json"
# Lock serializing the manifest's read-modify-write (downloads use per-URI locks).
_MANIFEST_LOCK_NAME = ".neuromaps_manifest.lock"
# ``*.part`` temp files from killed downloads are swept once untouched this long
# (a live download keeps rewriting its file). Each cache dir is swept once per
# process.
_STALE_PART_S = 24 * 3600
_SWEPT_DIRS: set[Path] = set()

T = TypeVar("T")

_logger = logging.getLogger(__name__)


def _backoff(response: requests.Response | None, attempt: int) -> float:
    """Seconds to wait before the next attempt.

    Honors a sane ``Retry-After`` header when present, falling back to capped
    exponential backoff with jitter otherwise. Jitter spreads each wait over
    the upper half of the backoff window so parallel jobs do not retry in
    lockstep.
    """
    if response is not None:
        raw = response.headers.get("Retry-After")
        if raw is not None:
            try:
                return min(max(float(raw), 0.0), _MAX_DELAY_S)
            except ValueError:
                pass  # non-numeric (e.g. an HTTP-date); use backoff instead
    delay = min(2.0 * 2**attempt, _MAX_DELAY_S)
    return random.uniform(delay / 2, delay)  # noqa: S311


def _is_retryable(exc: BaseException) -> bool:
    """Return whether ``exc`` is a transient failure worth retrying.

    Args:
        exc: Exception raised by a download attempt.

    Returns:
        True if the failure is transient, False otherwise.
    """
    if isinstance(exc, requests.HTTPError):
        return (
            exc.response is not None and exc.response.status_code in _RETRYABLE_STATUS
        )
    return isinstance(exc, _RETRYABLE_EXC)


def _with_retries(fn: Callable[[], T]) -> T:  # noqa: UP047
    """Call ``fn``, retrying transient network errors with backoff.

    A transient error is an HTTP status in ``_RETRYABLE_STATUS`` (rate
    limiting, brief server errors) or a connection-level failure (a dropped
    connection, a timeout, an interrupted stream). A non-retryable error
    propagates immediately.

    Args:
        fn: Zero-argument callable performing the (possibly network-bound) work.

    Returns:
        The value ``fn`` returns on the first attempt that is not retried.

    Raises:
        requests.RequestException: if the final attempt fails with a transient
            error, or any attempt fails with a non-retryable one.
    """
    for attempt in range(_MAX_ATTEMPTS):
        response = None
        try:
            return fn()
        except Exception as exc:
            if not _is_retryable(exc) or attempt == _MAX_ATTEMPTS - 1:
                raise
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                response = exc.response
                reason = f"HTTP {exc.response.status_code}"
            else:
                reason = type(exc).__name__
        delay = _backoff(response, attempt)
        _logger.warning(
            "%s; retrying in %.1fs (attempt %d/%d)",
            reason,
            delay,
            attempt + 1,
            _MAX_ATTEMPTS,
        )
        time.sleep(delay)
    raise RuntimeError("_with_retries exhausted its attempts without a result")


def id_storage(uri: str) -> str | None:
    """Identify the storage type.

    Args:
        uri: Remote URI to fetch data from

    Returns:
        String indicating type of storage (one of 'osf', 'github', 'gin')
    """
    host = urlparse(uri).hostname
    if host is None:
        return None
    host = host.lower()
    for k, v in _HOST_MAP.items():
        if host == k or host.endswith(k):
            return next(name for name, s in _STORAGES.items() if s is v)
    return None


def _normalize_uri(uri: str) -> str:
    """Return the manifest key for ``uri``.

    The query string and fragment are dropped so a rotating ``?token=``
    never changes the key.

    Args:
        uri: Remote URI to normalize.

    Returns:
        The normalized URI.
    """
    parts = urlsplit(uri)
    return urlunsplit(parts._replace(query="", fragment=""))


def _uri_lock(dest_dir: Path, uri: str) -> FileLock:
    """Return the (unacquired) lock for downloads of ``uri`` into ``dest_dir``.

    One lock per URI lets downloads of different files run in parallel.

    Args:
        dest_dir: Cache directory holding the lock file.
        uri: Remote URI being fetched.

    Returns:
        A ``FileLock`` unique to the normalized ``uri``.
    """
    digest = hashlib.sha256(_normalize_uri(uri).encode()).hexdigest()[:16]
    return FileLock(dest_dir / f".neuromaps.{digest}.lock")


@contextmanager
def _best_effort_lock(lock: FileLock) -> Iterator[None]:
    """Hold ``lock`` if it can be acquired; otherwise proceed without it.

    The lock file cannot be created in a read-only or missing cache dir, and
    ``flock`` may be unsupported (some network filesystems). Such a cache can
    still serve existing files, so an ``OSError`` while acquiring is logged and
    ignored. Errors raised by the body are never suppressed.

    Args:
        lock: The lock to acquire.

    Yields:
        None, once the lock is held or has been skipped.
    """
    held = True
    try:
        lock.acquire()
    except OSError as exc:
        _logger.debug("Proceeding without lock %s: %s.", lock.lock_file, exc)
        held = False
    try:
        yield
    finally:
        if held:
            lock.release()


def _sweep_orphaned_parts(dest_dir: Path) -> None:
    """Delete stale ``*.part`` temp files left in ``dest_dir`` by killed downloads.

    Runs at most once per directory per process. Only files untouched for
    ``_STALE_PART_S`` seconds are removed, so live downloads are safe. Includes
    the fixed-name ``.part`` files of older releases. Best-effort: errors are
    ignored, and a file that vanishes mid-sweep (renamed into place by another
    process) is skipped.

    Args:
        dest_dir: Cache directory to clean.
    """
    if dest_dir in _SWEPT_DIRS:
        return
    _SWEPT_DIRS.add(dest_dir)
    cutoff = time.time() - _STALE_PART_S
    try:
        parts = list(dest_dir.glob("*.part"))
    except OSError as exc:
        _logger.debug("Could not sweep stale files in %s: %s.", dest_dir, exc)
        return
    for path in parts:
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        except OSError as exc:
            _logger.debug("Could not remove stale %s: %s.", path, exc)


def _read_manifest(dest_dir: Path) -> dict[str, str]:
    """Read the download manifest from ``dest_dir``.

    A missing, corrupt, or malformed manifest is treated as empty.

    Args:
        dest_dir: Directory holding the download manifest.

    Returns:
        Mapping of normalized URI to stored filename.
    """
    path = dest_dir / _MANIFEST_NAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _logger.debug("Ignoring unreadable manifest at %s: %s.", path, exc)
        return {}
    if not isinstance(raw, dict):
        _logger.debug("Ignoring malformed manifest at %s.", path)
        return {}
    return {
        key: value
        for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _record_download(dest_dir: Path, uri: str, filename: str) -> None:
    """Record that ``uri`` was downloaded to ``dest_dir / filename``.

    Best-effort: write failures are logged, never raised. The manifest is
    written to a sibling ``.part`` file and moved into place atomically.

    Args:
        dest_dir: Directory the file was downloaded into.
        uri: Remote URI that was fetched.
        filename: Storage-side name of the downloaded file.
    """
    try:
        # Per-URI locks do not cover the shared manifest, so guard its
        # read-modify-write to avoid losing concurrent updates.
        with FileLock(dest_dir / _MANIFEST_LOCK_NAME):
            entries = _read_manifest(dest_dir)
            entries[_normalize_uri(uri)] = filename
            path = dest_dir / _MANIFEST_NAME
            tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
            try:
                tmp.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    except Exception as exc:  # best-effort: never fail a good download
        _logger.warning("Could not update download manifest: %s", exc)


def _cache_file(dest_dir: Path, name: str) -> Path | None:
    """Return ``dest_dir / name`` if it is a regular file directly in ``dest_dir``.

    Rejects names that escape the directory (``../x``, absolute paths), since
    manifest entries come from a file that may be shared or corrupt.

    Args:
        dest_dir: Cache directory.
        name: File name to look up.

    Returns:
        The file path, or None if it is missing or outside ``dest_dir``.
    """
    candidate = dest_dir / name
    if candidate.parent != dest_dir or not candidate.is_file():
        return None
    return candidate


def _cached_copy(dest_dir: Path, uri: str) -> Path | None:
    """Return a previously downloaded copy of ``uri`` in ``dest_dir``, if any.

    The manifest is consulted first; on a miss the URI's final path segment is
    used. Only a regular file directly inside ``dest_dir`` is returned.

    Args:
        dest_dir: Directory the file would be downloaded into.
        uri: Remote URI whose fetch failed.

    Returns:
        Path to the cached file, or None if no usable copy is present.
    """
    name = _read_manifest(dest_dir).get(_normalize_uri(uri))
    name = name or urlsplit(uri).path.rsplit("/", 1)[-1]
    return _cache_file(dest_dir, name) if name else None


def _fetch(uri: str, dest: Path, name: str) -> Path:
    """Download ``uri`` into ``dest``, record it, and return its path.

    Transient failures are retried; if retries are exhausted and a cached copy
    exists, it is returned with a warning instead of raising.

    Args:
        uri: Remote URI to fetch.
        dest: Directory to download into.
        name: Storage backend name (a key of ``_STORAGES``), used in logs.

    Returns:
        Path to the downloaded (or cached) file.

    Raises:
        Exception: Non-retryable errors, or a transient one with no cached copy.
    """
    storage = _STORAGES[name]
    try:
        path = _with_retries(lambda: storage.download(uri, dest))  # type: ignore[attr-defined]
    except Exception as exc:
        if not _is_retryable(exc):
            raise
        cached = _cached_copy(dest, uri)
        if cached is None:
            raise
        _logger.warning(
            "Remote fetch of %s resource failed (%s); serving cached copy"
            " at %s; it may be stale.",
            name,
            type(exc).__name__,
            cached,
        )
        return cached
    _record_download(dest, uri, path.name)
    return path


def download_and_validate(uri: str, dest_dir: str | Path) -> Path:
    """Download and validate the file.

    The file is stored in ``dest_dir`` under its storage-side name. Transient
    network failures are retried with backoff; if retries are exhausted and a
    cached copy exists in ``dest_dir``, it is returned with a warning.
    Non-retryable failures raise.

    Safe to call from several processes sharing one ``dest_dir``. Calls for
    the same URI are serialized by a file lock: a call waits (no timeout) for
    another process's download of that URI, then reuses its result. Different
    URIs download in parallel. If the lock cannot be taken (e.g. a read-only
    ``dest_dir``), the call proceeds without it.

    Besides the data, ``dest_dir`` holds ``.neuromaps_manifest.json`` (download
    index), ``.neuromaps*.lock`` (lock files, safe to delete when idle) and
    ``*.part`` (in-progress temp files; stale ones are swept after 24 hours).

    Args:
        uri: Remote URI to fetch data from
        dest_dir: Directory to download the file into

    Returns:
        Path to the downloaded (or cached) file.

    Raises:
        ValueError: if storage cannot be identified from provided URI
        requests.RequestException: if the download keeps failing with a
            transient error and no cached copy is available
    """
    name = id_storage(uri)
    if name is None:
        clean_uri = str(urlparse(uri)._replace(query=""))
        raise ValueError(f"Could not identify storage from uri: {clean_uri}")
    dest = Path(dest_dir)
    key = _normalize_uri(uri)
    prior = _read_manifest(dest).get(key)
    # Blocks while another process downloads this URI; the OS releases the lock
    # if that process dies.
    with _best_effort_lock(_uri_lock(dest, uri)):
        _sweep_orphaned_parts(dest)
        # Another process fetched this URI while we waited: reuse its result.
        current = _read_manifest(dest).get(key)
        if current and current != prior and (reused := _cache_file(dest, current)):
            return reused
        return _fetch(uri, dest, name)
