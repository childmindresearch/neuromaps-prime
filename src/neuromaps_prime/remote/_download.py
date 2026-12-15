"""Download helper shared by the remote storage backends."""

import uuid
from collections.abc import Callable
from pathlib import Path

import requests

# Request timeout (seconds) for every remote call.
TIMEOUT_S = 90


def download_to_file(
    url: str,
    target: Path,
    *,
    chunk_size: int,
    headers: dict[str, str] | None = None,
    verify: Callable[[Path], None] | None = None,
) -> None:
    """Stream ``url`` to ``target`` without ever exposing a partial file.

    The body is written to a uniquely named ``.part`` sibling, checked with
    ``verify``, and moved onto ``target`` with :meth:`Path.replace`. The unique
    name keeps concurrent writers of the same target apart. On any failure the
    ``.part`` file is removed and the exception propagates.

    Args:
        url: URL to fetch.
        target: Final path of the downloaded file.
        chunk_size: Bytes read from the response per iteration.
        headers: Optional request headers.
        verify: Called with the ``.part`` path once fully written; raise to
            reject the download.
    """
    part = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    r = requests.get(url, stream=True, headers=headers, timeout=TIMEOUT_S)
    try:
        r.raise_for_status()
        with part.open("wb") as f:
            for chunk in r.iter_content(chunk_size):
                f.write(chunk)
        if verify is not None:
            verify(part)
        part.replace(target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    finally:
        r.close()
