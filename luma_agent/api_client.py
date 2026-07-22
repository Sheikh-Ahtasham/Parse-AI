"""HTTP client for the Luma Bistro reservation API.

Three things live here that the agent layer must never re-implement:

1. **Retry policy.** Only transport errors and 502/503/504 are retried, at most
   `api.max_retries` times, honouring the server's ``retry_after_ms`` hint. A
   4xx is a semantic answer, not a fault, so it is surfaced immediately.
2. **Idempotency.** ``POST /reservations`` requires an ``Idempotency-Key``. We
   derive it deterministically from the booking payload, so a retry, a
   duplicated tool call, or a reconnected session all collapse onto one write.
3. **Phone canonicalisation.** The upstream API strips a phone down to digits
   and ``+`` without adding a country code, so ``310-555-0199`` and
   ``+13105550199`` are stored as different keys and never match on search. We
   canonicalise to E.164 on write and probe both forms on read.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from .config import api as api_config

logger = logging.getLogger("luma.api")

RETRYABLE_STATUS = {502, 503, 504}
Method = Literal["GET", "POST", "PATCH"]


@dataclass
class APICallRecord:
    """One upstream request, kept for the latency table in the evaluation."""

    method: str
    path: str
    status: int | None
    latency_ms: float
    attempts: int
    error_code: str | None = None


@dataclass
class APIError(Exception):
    """A structured failure the agent layer can turn into speech."""

    status: int | None
    code: str
    message: str
    payload: dict[str, Any] = field(default_factory=dict)
    retryable: bool = False

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


def canonical_phone(raw: str) -> str:
    """Normalise a phone number for storage and idempotency keys.

    Bare ten-digit numbers are assumed NANP and get +1, matching the seeded
    data. A number in local format — a leading zero, as most of the world dials
    domestically — is kept exactly as given: fabricating "+0..." produced a
    read-back the first real test caller immediately objected to, and we cannot
    know the country code they didn't say.
    """
    digits = re.sub(r"\D", "", raw or "")
    if not digits:
        return ""
    if raw.strip().startswith("+"):
        return "+" + digits
    if len(digits) == 10 and not digits.startswith("0"):
        return "+1" + digits
    if len(digits) == 11 and digits.startswith("1"):
        return "+" + digits
    return digits


def spoken_phone(canonical: str) -> str:
    """Digits spaced for TTS, dropping any prefix the caller never said."""
    digits = re.sub(r"\D", "", canonical or "")
    if canonical.startswith("+1") and len(digits) == 11:
        digits = digits[1:]
    return " ".join(digits)


def phone_variants(raw: str) -> list[str]:
    """Every stored spelling a legacy record might use for this number."""
    e164 = canonical_phone(raw)
    digits = re.sub(r"\D", "", raw or "")
    seen, out = set(), []
    for candidate in (e164, digits, digits[-10:] if len(digits) > 10 else ""):
        if candidate and candidate not in seen:
            seen.add(candidate)
            out.append(candidate)
    return out


def booking_idempotency_key(
    *, name: str, phone: str, date: str, time_: str, party_size: int
) -> str:
    """Stable key for one logical booking.

    Deliberately derived from the booking's identity rather than a random UUID:
    the same caller asking for the same table twice is the same write, however
    many times the model decides to call the tool.
    """
    material = "|".join(
        [name.strip().lower(), canonical_phone(phone), date, time_, str(party_size)]
    )
    return "luma-" + hashlib.sha256(material.encode()).hexdigest()[:32]


class LumaReservationClient:
    def __init__(self, base_url: str | None = None) -> None:
        self._base_url = (base_url or api_config.base_url).rstrip("/")
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=api_config.timeout_s)
        self.calls: list[APICallRecord] = []

    async def aclose(self) -> None:
        await self._client.aclose()

    # ------------------------------------------------------------------ core

    async def _request(
        self,
        method: Method,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_retry: bool = True,
    ) -> dict[str, Any]:
        attempts = 0
        max_attempts = 1 + (api_config.max_retries if allow_retry else 0)
        started = time.perf_counter()
        last_error: APIError | None = None

        while attempts < max_attempts:
            attempts += 1
            try:
                response = await self._client.request(
                    method, path, params=params, json=json, headers=headers
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = APIError(
                    status=None,
                    code="UPSTREAM_UNREACHABLE",
                    message=f"Could not reach the reservation system ({type(exc).__name__}).",
                    retryable=True,
                )
                if attempts < max_attempts:
                    await asyncio.sleep(api_config.default_backoff_ms / 1000)
                    continue
                break

            if response.status_code < 400:
                elapsed = (time.perf_counter() - started) * 1000
                self.calls.append(
                    APICallRecord(method, path, response.status_code, elapsed, attempts)
                )
                logger.info(
                    "%-5s %-28s %s  %6.0fms%s",
                    method,
                    path,
                    response.status_code,
                    elapsed,
                    f"  (attempt {attempts})" if attempts > 1 else "",
                )
                return response.json() if response.content else {}

            detail = _extract_detail(response)
            error = APIError(
                status=response.status_code,
                code=detail.get("code", f"HTTP_{response.status_code}"),
                message=detail.get("message", response.reason_phrase or "Request failed"),
                payload=detail,
                retryable=response.status_code in RETRYABLE_STATUS,
            )

            # A 4xx is the server answering, not failing. Never retry it.
            if not error.retryable or attempts >= max_attempts:
                last_error = error
                break

            last_error = error
            backoff_ms = detail.get("retry_after_ms") or api_config.default_backoff_ms
            logger.warning(
                "%-5s %-28s %s  %s -- retrying once in %dms",
                method, path, error.status, error.code, backoff_ms,
            )
            await asyncio.sleep(backoff_ms / 1000)

        elapsed = (time.perf_counter() - started) * 1000
        assert last_error is not None
        self.calls.append(
            APICallRecord(method, path, last_error.status, elapsed, attempts, last_error.code)
        )
        # A 4xx is the server answering the question, not an outage. Probing for
        # a bookable date deliberately collects INVALID_SLOT, so logging those at
        # error level would bury the failures that actually matter.
        upstream_fault = last_error.status is None or last_error.status >= 500
        level = logging.ERROR if upstream_fault else logging.INFO
        logger.log(
            level,
            "%-5s %-28s %s  %-22s %6.0fms%s",
            method,
            path,
            last_error.status or "---",
            last_error.code,
            elapsed,
            f"  (attempts {attempts})" if attempts > 1 else "",
        )
        raise last_error

    # ------------------------------------------------------------- endpoints

    async def health(self) -> dict[str, Any]:
        return await self._request("GET", "/health")

    async def restaurant(self) -> dict[str, Any]:
        return await self._request("GET", "/restaurant")

    async def availability(self, date: str, time_: str, party_size: int) -> dict[str, Any]:
        return await self._request(
            "GET",
            "/availability",
            params={"date": date, "time": time_, "party_size": party_size},
        )

    async def create_reservation(
        self,
        *,
        name: str,
        phone: str,
        date: str,
        time_: str,
        party_size: int,
        notes: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        key = idempotency_key or booking_idempotency_key(
            name=name, phone=phone, date=date, time_=time_, party_size=party_size
        )
        return await self._request(
            "POST",
            "/reservations",
            json={
                "name": name,
                "phone": canonical_phone(phone),
                "date": date,
                "time": time_,
                "party_size": party_size,
                "notes": notes,
            },
            headers={"Idempotency-Key": key},
            # Safe to retry precisely because the key makes the write idempotent.
            allow_retry=True,
        )

    async def search(
        self, *, phone: str | None = None, confirmation_code: str | None = None
    ) -> list[dict[str, Any]]:
        """Find reservations, probing every stored spelling of the phone number."""
        if confirmation_code:
            result = await self._request(
                "GET", "/reservations/search", params={"confirmation_code": confirmation_code}
            )
            if result.get("results"):
                return result["results"]

        if phone:
            for variant in phone_variants(phone):
                result = await self._request(
                    "GET", "/reservations/search", params={"phone": variant}
                )
                if result.get("results"):
                    return result["results"]
        return []

    async def update_reservation(
        self,
        reservation_id: str,
        *,
        date: str | None = None,
        time_: str | None = None,
        party_size: int | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        body = {
            k: v
            for k, v in {
                "date": date,
                "time": time_,
                "party_size": party_size,
                "notes": notes,
            }.items()
            if v is not None
        }
        return await self._request("PATCH", f"/reservations/{reservation_id}", json=body)

    async def cancel_reservation(self, reservation_id: str) -> dict[str, Any]:
        return await self._request("POST", f"/reservations/{reservation_id}/cancel")

    async def handoff(
        self, *, reason: str, conversation_summary: str, customer_phone: str | None = None
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/handoff",
            json={
                "reason": reason,
                "conversation_summary": conversation_summary,
                "customer_phone": canonical_phone(customer_phone) if customer_phone else None,
            },
        )

    async def reset(self) -> dict[str, Any]:
        return await self._request("POST", "/admin/reset")

    # ------------------------------------------------------------- reporting

    def latency_summary(self) -> dict[str, float]:
        samples = sorted(call.latency_ms for call in self.calls)
        if not samples:
            return {}
        return {
            "count": len(samples),
            "p50_ms": round(_percentile(samples, 50), 1),
            "p95_ms": round(_percentile(samples, 95), 1),
            "max_ms": round(samples[-1], 1),
        }


def _extract_detail(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {"message": response.text[:200]}
    detail = body.get("detail", body) if isinstance(body, dict) else body
    if isinstance(detail, str):
        return {"message": detail}
    if isinstance(detail, list):  # pydantic 422 validation errors
        fields = ", ".join(
            str(item.get("loc", ["?"])[-1]) for item in detail if isinstance(item, dict)
        )
        return {"code": "VALIDATION_ERROR", "message": f"Invalid value for: {fields}"}
    return detail if isinstance(detail, dict) else {"message": str(detail)}


def _percentile(sorted_samples: list[float], pct: float) -> float:
    if not sorted_samples:
        return 0.0
    index = min(len(sorted_samples) - 1, round((pct / 100) * (len(sorted_samples) - 1)))
    return sorted_samples[index]
