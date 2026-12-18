"""HTTP to the norm server, with retries that are safe because every event carries its step."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from vijil_dome.frv.errors import ApiError, ServerUnavailable, SessionEnded

logger = logging.getLogger(__name__)
_RETRY_STATUS = {502, 503, 504}


class Transport:
    def __init__(self, base_url: str, api_key: str | None, *, timeout: float, retries: int, backoff: float,
                 client: httpx.Client | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = client or httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)
        self._retries, self._backoff = retries, backoff

    def close(self) -> None:
        self._http.close()

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send; retry the same body on a transport error or 502/503/504. Raises ApiError or ServerUnavailable."""
        last: str = ""
        for attempt in range(self._retries + 1):
            if attempt:
                time.sleep(self._backoff * 2 ** (attempt - 1))
            try:
                resp = self._http.request(method, path, json=body)
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
                logger.warning("dome server %s %s failed (attempt %d): %s", method, path, attempt + 1, last)
                continue
            if resp.status_code in _RETRY_STATUS and attempt < self._retries:
                last = f"HTTP {resp.status_code}"
                continue
            return self._decode_after(resp, attempt)
        raise ServerUnavailable(f"{method} {path}: {last}")

    @staticmethod
    def _decode_after(resp: httpx.Response, attempt: int) -> dict[str, Any]:
        try:
            return Transport._decode(resp)
        except ApiError as exc:
            exc.after_retry = attempt > 0
            raise

    @staticmethod
    def _decode(resp: httpx.Response) -> dict[str, Any]:
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.status_code < 300:
            return data if isinstance(data, dict) else {}
        err = data.get("error") if isinstance(data, dict) else None
        err = err if isinstance(err, dict) else {}
        code, msg = err.get("code", "http_error"), err.get("message", resp.text[:200])
        cls = SessionEnded if code == "session_ended" else ApiError
        if resp.status_code in (502, 503, 504):
            raise ServerUnavailable(f"HTTP {resp.status_code} {code}: {msg}")
        raise cls(resp.status_code, code, msg, err)


class AsyncTransport:
    """:class:`Transport` for ``httpx.AsyncClient``: same retries, same errors."""

    def __init__(self, base_url: str, api_key: str | None, *, timeout: float, retries: int, backoff: float,
                 client: httpx.AsyncClient | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = client or httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)
        self._retries, self._backoff = retries, backoff

    async def aclose(self) -> None:
        await self._http.aclose()

    async def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        last = ""
        for attempt in range(self._retries + 1):
            if attempt:
                await asyncio.sleep(self._backoff * 2 ** (attempt - 1))
            try:
                resp = await self._http.request(method, path, json=body)
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
                logger.warning("dome server %s %s failed (attempt %d): %s", method, path, attempt + 1, last)
                continue
            if resp.status_code in _RETRY_STATUS and attempt < self._retries:
                last = f"HTTP {resp.status_code}"
                continue
            return Transport._decode_after(resp, attempt)
        raise ServerUnavailable(f"{method} {path}: {last}")
