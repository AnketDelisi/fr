"""Resilient HTTP client with retry/backoff, encoding detection, and atomic disk caching."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "ADFR-France-Electoral-Model/0.2 "
        "(https://github.com/example/adfr; research electoral forecasting)"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}


def create_session(retries: int = 3, backoff_factor: float = 0.6) -> requests.Session:
    """Create a requests Session configured with retry and exponential backoff."""
    session = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        status=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(DEFAULT_HEADERS)
    return session


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def decode_bytes(raw: bytes, preferred: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")) -> str:
    """Decode bytes using French-friendly encodings with graceful fallback."""
    for enc in preferred:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def fetch_bytes(
    url: str,
    cache_path: Path | None = None,
    timeout: int = 30,
    force_refresh: bool = False,
    session: requests.Session | None = None,
) -> bytes:
    """Fetch raw bytes from URL with optional atomic disk cache."""
    if cache_path is not None and cache_path.exists() and not force_refresh:
        logger.debug("Using cached file %s for %s", cache_path, url)
        return cache_path.read_bytes()

    own_session = session is None
    sess = session or create_session()
    try:
        resp = sess.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.content
    finally:
        if own_session:
            sess.close()

    if cache_path is not None:
        _atomic_write_bytes(cache_path, data)
    return data


def fetch_text(
    url: str,
    cache_path: Path | None = None,
    timeout: int = 30,
    force_refresh: bool = False,
    session: requests.Session | None = None,
) -> str:
    """Fetch and decode text from URL with optional atomic disk cache."""
    raw = fetch_bytes(
        url,
        cache_path=cache_path,
        timeout=timeout,
        force_refresh=force_refresh,
        session=session,
    )
    return decode_bytes(raw)


def fetch_json(
    url: str,
    cache_path: Path | None = None,
    timeout: int = 30,
    force_refresh: bool = False,
    session: requests.Session | None = None,
) -> Any:
    """Fetch and parse JSON from URL with optional atomic disk cache."""
    text = fetch_text(
        url,
        cache_path=cache_path,
        timeout=timeout,
        force_refresh=force_refresh,
        session=session,
    )
    return json.loads(text)
