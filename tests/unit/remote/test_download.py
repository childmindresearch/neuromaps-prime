"""Tests for the shared streaming download helper."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
import requests

from neuromaps_prime.remote._download import download_to_file

if TYPE_CHECKING:
    from pathlib import Path

_URL = "https://example.org/file.bin"


def _response(chunks: list[bytes]) -> MagicMock:
    """Return a mock streaming response yielding ``chunks``."""
    resp = MagicMock()
    resp.iter_content.return_value = chunks
    return resp


class TestDownloadToFile:
    """Test suite for ``download_to_file``."""

    def test_writes_target_and_closes_response(self, tmp_path: Path) -> None:
        """Test chunks are written to the target and the response is closed."""
        target = tmp_path / "file.bin"
        resp = _response([b"ab", b"cd"])
        with patch("requests.get", return_value=resp):
            download_to_file(_URL, target, chunk_size=2)
        assert target.read_bytes() == b"abcd"
        resp.iter_content.assert_called_once_with(2)
        resp.close.assert_called_once()
        assert list(tmp_path.glob("*.part")) == []

    def test_passes_headers(self, tmp_path: Path) -> None:
        """Test request headers are forwarded."""
        with patch("requests.get", return_value=_response([b"x"])) as mock_get:
            download_to_file(
                _URL, tmp_path / "f", chunk_size=1, headers={"Authorization": "t"}
            )
        assert mock_get.call_args.kwargs["headers"] == {"Authorization": "t"}

    def test_verify_sees_part_file_before_replace(self, tmp_path: Path) -> None:
        """Test verify runs on the complete ``.part`` file, not the target."""
        target = tmp_path / "file.bin"
        seen: list[tuple[str, bytes, bool]] = []

        def verify(part: Path) -> None:
            seen.append((part.suffix, part.read_bytes(), target.exists()))

        with patch("requests.get", return_value=_response([b"data"])):
            download_to_file(_URL, target, chunk_size=4, verify=verify)
        assert seen == [(".part", b"data", False)]

    def test_verify_failure_leaves_nothing(self, tmp_path: Path) -> None:
        """Test a rejected download leaves neither target nor temp file."""
        target = tmp_path / "file.bin"

        def verify(_part: Path) -> None:
            raise ValueError("bad")

        resp = _response([b"data"])
        with (
            patch("requests.get", return_value=resp),
            pytest.raises(ValueError, match="bad"),
        ):
            download_to_file(_URL, target, chunk_size=4, verify=verify)
        assert list(tmp_path.iterdir()) == []
        resp.close.assert_called_once()

    def test_http_error_propagates_and_closes(self, tmp_path: Path) -> None:
        """Test an HTTP error status propagates and the response is closed."""
        resp = _response([])
        resp.raise_for_status.side_effect = requests.HTTPError("503")
        with (
            patch("requests.get", return_value=resp),
            pytest.raises(requests.HTTPError),
        ):
            download_to_file(_URL, tmp_path / "f", chunk_size=1)
        assert list(tmp_path.iterdir()) == []
        resp.close.assert_called_once()
