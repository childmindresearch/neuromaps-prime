"""Model for fetching from GitHub repos (tag/branch/commit)."""

import hashlib
import logging
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlunsplit

import requests
from pydantic import BaseModel, SecretStr

from ._download import TIMEOUT_S, download_to_file

_logger = logging.getLogger(__name__)


class GitHubFileMeta(BaseModel):
    """File metadata from GitHub contents API."""

    name: str
    size: int
    sha: str
    download_url: str


_RAW_RE = re.compile(
    r"raw\.githubusercontent\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/"
    r"(?:refs/(?:tags|heads)/)?(?P<ref>[^/]+)/(?P<path>.+)"
)


class GitHubStorage(BaseModel):
    """Fetch file from a GitHub repo.

    Handles both blob and raw urls. Private repos are supported via a
    ``?token=`` query parameter; the token is only ever sent as a Bearer
    header, never in a request URL.
    """

    chunk_size: int = 8192

    @staticmethod
    def _parse(url: str) -> tuple[str, str, str, str]:
        parts = urlsplit(url)
        stripped = urlunsplit(parts._replace(query=""))
        m = _RAW_RE.search(stripped)
        if not m:
            raise ValueError(f"Unrecognized / unsupported GitHub URL: {stripped}")
        return m["owner"], m["repo"], m["ref"], m["path"]

    @staticmethod
    def _extract_token(url: str) -> SecretStr | None:
        """Return the ``?token=`` value (private repo auth), if present."""
        value = parse_qs(urlsplit(url).query).get("token", [None])[0]
        return SecretStr(value) if value is not None else None

    @staticmethod
    def _auth_header(token: SecretStr | None) -> dict[str, str] | None:
        """Bearer ``Authorization`` header for ``token``, or ``None``."""
        if token is None:
            return None
        return {"Authorization": f"Bearer {token.get_secret_value()}"}

    def get_meta(self, url: str) -> GitHubFileMeta:
        """Get metadata from remote GitHub file (given blob URL)."""
        owner, repo, ref, path = self._parse(url)
        token = self._extract_token(url)
        api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
        r = requests.get(
            api_url,
            params={"ref": ref},
            headers=self._auth_header(token),
            timeout=TIMEOUT_S,
        )
        r.raise_for_status()
        return GitHubFileMeta(**r.json())

    def download(self, url: str, dest_dir: Path) -> Path:
        """Download the file into ``dest_dir`` and return its local path.

        The file is stored under its storage-side name. An existing file is
        reused only if it verifies against the blob SHA; otherwise a warning
        is logged and the file is overwritten.
        """
        meta = self.get_meta(url)
        token = self._extract_token(url)
        target = dest_dir / meta.name
        if target.exists():
            if self._verify(target, meta):
                return target
            _logger.warning("%s already exists and is being overwritten.", target)
        download_to_file(
            meta.download_url,
            target,
            chunk_size=self.chunk_size,
            headers=self._auth_header(token),
            verify=lambda part: self._check(part, meta),
        )
        return target

    @staticmethod
    def _blob_sha(path: Path) -> str:
        """Return the git blob SHA-1 of the file at ``path``."""
        digest = hashlib.sha1(
            f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False
        )
        with path.open("rb") as f:
            hashlib.file_digest(f, lambda: digest)
        return digest.hexdigest()

    @classmethod
    def _check(cls, path: Path, meta: GitHubFileMeta) -> None:
        """Raise ``ValueError`` if ``path`` does not match the blob SHA."""
        if (actual := cls._blob_sha(path)) != meta.sha:
            raise ValueError(f"Checksum mismatch: {actual} != {meta.sha}")

    @classmethod
    def _verify(cls, path: Path, meta: GitHubFileMeta) -> bool:
        """Check that ``path`` matches the storage-side size and blob SHA."""
        return path.stat().st_size == meta.size and cls._blob_sha(path) == meta.sha
