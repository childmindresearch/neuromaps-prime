"""Model associated with fetching from OSF storages."""

import hashlib
import logging
from abc import ABC
from pathlib import Path

import requests
from pydantic import BaseModel

from ._download import TIMEOUT_S, download_to_file

_logger = logging.getLogger(__name__)


class OSFHashes(BaseModel):
    """Model for OSF hashes."""

    md5: str
    sha256: str | None = None


class OSFFileExtra(BaseModel):
    """Model for alternative storage of OSF hashes."""

    hashes: OSFHashes


class OSFFileMeta(BaseModel):
    """Model for file metadata."""

    name: str
    size: int
    extra: OSFFileExtra


class OSFStorage(BaseModel, ABC):
    """Model for OSF storage.

    Note: This currently only works for storages that are publicly accessible.
    """

    chunk_size: int = 8192

    def get_meta(self, url: str) -> OSFFileMeta:
        """Get metadata from remote OSF file."""
        r = requests.get(url, params={"meta": ""}, timeout=TIMEOUT_S)
        r.raise_for_status()
        return OSFFileMeta(**r.json()["data"]["attributes"])

    def download(self, url: str, dest_dir: Path) -> Path:
        """Download the file into ``dest_dir`` and return its local path.

        The file is stored under its storage-side name. An existing file is
        reused only if it verifies against the storage MD5; otherwise a
        warning is logged and the file is overwritten.
        """
        meta = self.get_meta(url)
        target = dest_dir / meta.name
        if target.exists():
            if self._verify(target, meta):
                return target
            _logger.warning("%s already exists and is being overwritten.", target)
        download_to_file(
            url,
            target,
            chunk_size=self.chunk_size,
            verify=lambda part: self._check(part, meta),
        )
        return target

    @staticmethod
    def _md5(path: Path) -> str:
        """Return the hex MD5 of the file at ``path``."""
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False))
        return digest.hexdigest()

    @classmethod
    def _check(cls, path: Path, meta: OSFFileMeta) -> None:
        """Raise ``ValueError`` if ``path`` does not match the storage MD5."""
        if (actual := cls._md5(path)) != meta.extra.hashes.md5:
            raise ValueError(f"Checksum mismatch: {actual} != {meta.extra.hashes.md5}")

    @classmethod
    def _verify(cls, path: Path, meta: OSFFileMeta) -> bool:
        """Check that ``path`` matches the storage-side size and MD5."""
        return (
            path.stat().st_size == meta.size and cls._md5(path) == meta.extra.hashes.md5
        )
