"""Thin HTTP client for the FRAUDWATCH API (all dashboard actions go through the API)."""
from __future__ import annotations

import requests

from src.config import API_KEY, API_URL

TIMEOUT = 30


class ApiError(RuntimeError):
    pass


def _headers():
    return {"X-API-Key": API_KEY} if API_KEY else {}


def _call(method: str, path: str, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", headers=_headers(), timeout=kw.pop("timeout", TIMEOUT), **kw)
    except requests.RequestException as exc:
        raise ApiError(f"API not reachable at {API_URL} ({type(exc).__name__}). Start it with: python run.py api") from exc
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = r.text[:200]
        raise ApiError(f"{r.status_code}: {detail}")
    return r.json()


def get(path, **params):
    return _call("GET", path, params={k: v for k, v in params.items() if v is not None})


def post(path, body=None, **params):
    return _call("POST", path, json=body, params=params or None)


def patch(path, body):
    return _call("PATCH", path, json=body)


def health() -> dict | None:
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json()
    except Exception:
        return None
