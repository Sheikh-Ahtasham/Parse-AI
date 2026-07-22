"""Per-call booking state and the confirmation gate around every write.

The model handles conversation; this module handles the rules that must not
break. Writes are split into a stage half and a commit half. Staging validates
the request, checks availability, and hands back a token plus the sentence to
read aloud. Only that token can be committed, so "confirm before you write" is
something the code enforces rather than something the prompt asks for.

The token is bound to a fingerprint of the details. Change the party size after
staging and the old token stops matching, which forces a fresh read-back. That
is what makes a mid-confirmation correction safe.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from .api_client import booking_idempotency_key, canonical_phone, spoken_phone
from .config import RESTAURANT_TZ

ActionKind = Literal["booking", "modification", "cancellation"]


@dataclass
class StagedAction:
    token: str
    kind: ActionKind
    payload: dict[str, Any]
    readback: str
    fingerprint: str
    staged_at: datetime
    # How many caller turns had happened when this was staged. A commit is only
    # honest once that number has gone up: the caller must have said something
    # after hearing the read-back for the "yes" to exist at all.
    user_turns_at_stage: int = 0


@dataclass
class BookingSession:
    """What the agent has learned and done during one call."""

    session_id: str
    max_party_size: int = 8
    caller_name: str | None = None
    caller_phone: str | None = None

    verified_slots: set[tuple[str, str, int]] = field(default_factory=set)
    known_reservations: dict[str, dict[str, Any]] = field(default_factory=dict)

    staged: StagedAction | None = None
    committed: dict[str, dict[str, Any]] = field(default_factory=dict)
    committed_keys: dict[str, dict[str, Any]] = field(default_factory=dict)

    handoff: dict[str, Any] | None = None
    ending: bool = False
    user_turns: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def stage(self, kind: ActionKind, payload: dict[str, Any], readback: str) -> StagedAction:
        action = StagedAction(
            token=f"cnf_{secrets.token_hex(4)}",
            kind=kind,
            payload=payload,
            readback=readback,
            fingerprint=_fingerprint(kind, payload),
            staged_at=datetime.now(tz=RESTAURANT_TZ),
            user_turns_at_stage=self.user_turns,
        )
        self.staged = action
        return action

    def take_staged(self, token: str, kind: ActionKind) -> StagedAction:
        if self.staged is None:
            raise ConfirmationError(
                "Nothing is waiting for confirmation. Stage the action, read the details "
                "back, and confirm only once the caller agrees."
            )
        if self.staged.token != token:
            raise ConfirmationError(
                "That token is stale, so the details changed after it was issued. Stage "
                "again with the corrected details and read them back before confirming."
            )
        if self.staged.kind != kind:
            raise ConfirmationError(f"That token confirms a {self.staged.kind}, not a {kind}.")
        return self.staged

    def caller_spoke_since(self, action: StagedAction) -> bool:
        return self.user_turns > action.user_turns_at_stage

    def already_committed(self, token: str) -> dict[str, Any] | None:
        return self.committed.get(token)

    def committed_for_key(self, idempotency_key: str) -> dict[str, Any] | None:
        return self.committed_keys.get(idempotency_key)

    def record_commit(
        self, token: str, result: dict[str, Any], idempotency_key: str | None = None
    ) -> None:
        self.committed[token] = result
        if idempotency_key:
            self.committed_keys[idempotency_key] = result
        if result.get("confirmation_code"):
            self.known_reservations[result["confirmation_code"].upper()] = result
        self.staged = None

    def booking_key(self, payload: dict[str, Any]) -> str:
        return booking_idempotency_key(
            name=payload["name"],
            phone=payload["phone"],
            date=payload["date"],
            time_=payload["time"],
            party_size=payload["party_size"],
        )

    def remember_reservations(self, results: list[dict[str, Any]]) -> None:
        for r in results:
            code = (r.get("confirmation_code") or "").upper()
            if code:
                self.known_reservations[code] = r

    def lookup(self, confirmation_code: str) -> dict[str, Any] | None:
        return self.known_reservations.get((confirmation_code or "").upper())

    def active_reservations(self) -> list[dict[str, Any]]:
        return [r for r in self.known_reservations.values() if r.get("status") != "cancelled"]

    def current_reservation(self) -> dict[str, Any] | None:
        """The booking this call is obviously about, when there is only one.

        Anything created or looked up during the call is already held. Asking
        the caller to repeat a code the agent just read out to them is the most
        irritating thing a phone agent can do.
        """
        active = self.active_reservations()
        return active[0] if len(active) == 1 else None

    def log_tool_call(self, name: str, args: dict[str, Any], outcome: str) -> None:
        self.tool_calls.append({"tool": name, "args": args, "outcome": outcome})


class ConfirmationError(Exception):
    pass


def _fingerprint(kind: str, payload: dict[str, Any]) -> str:
    material = kind + "|" + "|".join(f"{k}={payload[k]}" for k in sorted(payload))
    return hashlib.sha256(material.encode()).hexdigest()[:16]


@dataclass
class ValidationIssue(Exception):
    code: str
    message: str

    def __str__(self) -> str:
        return self.message


def validate_party_size(party_size: int, maximum: int) -> None:
    if party_size < 1:
        raise ValidationIssue("INVALID_PARTY_SIZE", "A reservation needs at least one guest.")
    if party_size > maximum:
        raise ValidationIssue(
            "PARTY_TOO_LARGE",
            f"Parties over {maximum} are arranged by the events team, so this one needs a "
            "colleague. Use transfer_to_human.",
        )


def validate_phone(raw: str) -> str:
    canonical = canonical_phone(raw)
    digits = sum(c.isdigit() for c in canonical)
    if digits < 10:
        raise ValidationIssue(
            "INVALID_PHONE",
            "That number is incomplete. Ask the caller to repeat it digit by digit, and "
            'accept "double" and "triple" forms.',
        )
    return canonical


def validate_name(raw: str) -> str:
    name = (raw or "").strip()
    if len(name) < 2:
        raise ValidationIssue("INVALID_NAME", "Ask who the reservation is under.")
    return name


def spoken_date(value: str) -> str:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return value
    return parsed.strftime("%A, %B %d").replace(" 0", " ")


def spoken_time(value: str) -> str:
    try:
        parsed = datetime.strptime(value, "%H:%M")
    except ValueError:
        return value
    hour = parsed.hour % 12 or 12
    suffix = "AM" if parsed.hour < 12 else "PM"
    minute = f":{parsed.minute:02d}" if parsed.minute else ""
    return f"{hour}{minute} {suffix}"


def spoken_summary(payload: dict[str, Any]) -> str:
    guests = "one guest" if payload["party_size"] == 1 else f"{payload['party_size']} guests"
    line = (
        f"{payload['name']}, {guests}, on {spoken_date(payload['date'])} at "
        f"{spoken_time(payload['time'])}, phone {spoken_phone(payload['phone'])}"
    )
    if payload.get("notes"):
        line += f", noted: {payload['notes']}"
    return line
