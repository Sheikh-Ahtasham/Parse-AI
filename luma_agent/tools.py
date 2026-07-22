"""The agent's function tools.

Reads answer questions, writes go through stage-then-commit. Every tool returns
a short line written to be spoken, so the model is not translating JSON into
speech in the middle of a turn.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from time import perf_counter
from typing import Any

from livekit.agents import RunContext, function_tool, get_job_context

from .api_client import APIError, LumaReservationClient
from .booking import (
    BookingSession,
    ConfirmationError,
    ValidationIssue,
    spoken_date,
    spoken_summary,
    spoken_time,
    validate_name,
    validate_party_size,
    validate_phone,
)
from .calendar import DateResolver, RestaurantRules
from .config import service_time_grid
from .observability import CallRecorder
from .prompts import FAREWELL

logger = logging.getLogger("luma.tools")

UPSTREAM_DOWN = (
    "The reservation system is still not responding after a retry. Tell the caller you "
    "cannot reach it right now and hand off with transfer_to_human. Do not guess."
)


NOT_YET_CONFIRMED = (
    "Not committed: the caller has not spoken since you staged this, so they cannot have "
    "agreed yet. Say the read-back, end your turn, and commit after they answer."
)


def build_tools(
    client: LumaReservationClient,
    state: BookingSession,
    recorder: CallRecorder,
    rules: RestaurantRules,
    dates: DateResolver,
) -> list[Callable[..., Any]]:
    grid = service_time_grid(rules.hours, rules.slot_minutes)

    def record(name: str, args: dict[str, Any], outcome: str, started: float) -> None:
        recorder.record_tool_call(name, args, outcome, (perf_counter() - started) * 1000)
        state.log_tool_call(name, args, outcome)

    async def offer_times_on(day: str) -> str:
        """What the API will actually seat on a day, for use after a rejection."""
        try:
            times = await dates.service_times_on(day, grid)
        except APIError:
            return ""
        return ", ".join(spoken_time(t) for t in times)

    @function_tool
    async def find_bookable_date(context: RunContext, weekday: str) -> str:
        """Turn a weekday the caller named into a real date.

        Use this whenever the caller says something like "Friday" without giving
        a date. Do not guess the date yourself.

        Args:
            weekday: The day the caller said, for example "Friday".
        """
        started = perf_counter()
        args = {"weekday": weekday}
        try:
            resolved = await dates.resolve_weekday(weekday)
        except APIError as exc:
            record("find_bookable_date", args, f"error:{exc.code}", started)
            return UPSTREAM_DOWN if exc.retryable else f"Could not check dates: {exc.message}"

        if not resolved:
            record("find_bookable_date", args, "none", started)
            return (
                f"We are not taking bookings on a {weekday} at the moment. Ask the caller "
                "which other day suits them."
            )
        record("find_bookable_date", args, f"resolved:{resolved}", started)
        return (
            f"{weekday.title()} is {spoken_date(resolved)} ({resolved}). Use this date, and "
            "say it aloud when you read the booking back so the caller can correct it."
        )

    @function_tool
    async def list_seating_times(context: RunContext, date: str) -> str:
        """Tell the caller which seating times the restaurant offers on a date.

        Use when the caller asks what times are open or available on a day.
        These are the times that exist, not a promise of a free table --
        check_availability still decides whether a given table is free.

        Args:
            date: Date as YYYY-MM-DD.
        """
        started = perf_counter()
        args = {"date": date}
        try:
            times = await dates.service_times_on(date, grid)
        except APIError as exc:
            record("list_seating_times", args, f"error:{exc.code}", started)
            return UPSTREAM_DOWN if exc.retryable else f"Could not check: {exc.message}"
        if not times:
            record("list_seating_times", args, "none", started)
            return (
                f"We are not taking bookings on {spoken_date(date)}. Ask which other day "
                "suits the caller."
            )
        spoken = ", ".join(spoken_time(t) for t in times)
        record("list_seating_times", args, f"listed:{len(times)}", started)
        return (
            f"On {spoken_date(date)} we seat at: {spoken}. Offer these; availability for "
            "a specific table still comes from check_availability."
        )

    @function_tool
    async def check_availability(context: RunContext, date: str, time: str, party_size: int) -> str:
        """Check whether a table is free at a given date and time.

        Call this before telling the caller anything is open.

        Args:
            date: Date as YYYY-MM-DD.
            time: Seating time in 24-hour form, for example 18:30.
            party_size: Number of guests.
        """
        started = perf_counter()
        args = {"date": date, "time": time, "party_size": party_size}
        try:
            validate_party_size(party_size, rules.max_party_size)
        except ValidationIssue as issue:
            record("check_availability", args, f"rejected:{issue.code}", started)
            return issue.message

        try:
            result = await client.availability(date, time, party_size)
        except APIError as exc:
            if exc.code == "INVALID_SLOT":
                options = await offer_times_on(date)
                record("check_availability", args, "invalid_slot", started)
                if options:
                    return (
                        f"We do not seat at {spoken_time(time)} on {spoken_date(date)}. "
                        f"That day we seat at: {options}. Offer these."
                    )
                return (
                    f"We are not taking bookings on {spoken_date(date)}. Ask the caller for "
                    "another day."
                )
            if exc.retryable:
                record("check_availability", args, "upstream_down", started)
                return UPSTREAM_DOWN
            record("check_availability", args, f"error:{exc.code}", started)
            return f"The system rejected that request ({exc.message}). Ask the caller to clarify."

        if result.get("available"):
            state.verified_slots.add((date, time, party_size))
            record("check_availability", args, "available", started)
            return (
                f"Free: {spoken_time(time)} on {spoken_date(date)} can seat {party_size}. "
                "If this is the time the caller asked for and you have the name and phone, "
                "go straight to stage_booking -- its read-back is the confirmation, so do "
                "not ask your own 'shall I hold it' first."
            )

        alternatives = result.get("alternatives") or []
        record("check_availability", args, f"unavailable:{len(alternatives)}_alts", started)
        if not alternatives:
            return (
                f"{spoken_time(time)} on {spoken_date(date)} is full and there is nothing else "
                "that day. Offer a different day."
            )
        options = ", ".join(spoken_time(a["time"]) for a in alternatives)
        return (
            f"{spoken_time(time)} is full. The open times that day are: {options}. Offer "
            "exactly these and let the caller pick."
        )

    @function_tool
    async def find_reservation(
        context: RunContext,
        confirmation_code: str | None = None,
        phone: str | None = None,
    ) -> str:
        """Look up a reservation before changing or cancelling it.

        Args:
            confirmation_code: The caller's code, for example LUMA-4821.
            phone: The number on the booking, if they have no code.
        """
        started = perf_counter()
        args = {"confirmation_code": confirmation_code, "phone": phone}

        if not confirmation_code and not phone:
            # Do not send the caller looking for a code the agent already has.
            known = state.current_reservation()
            if known:
                outcome = f"from_session:{known['confirmation_code']}"
                record("find_reservation", args, outcome, started)
                return (
                    f"You already have this one from earlier in the call: "
                    f"{known['confirmation_code']}, {known['name']}, party of "
                    f"{known['party_size']}, {spoken_date(known['date'])} at "
                    f"{spoken_time(known['time'])}. Use it; do not ask for the code again."
                )
            record("find_reservation", args, "missing_criteria", started)
            return "Ask for the confirmation code or the phone number on the booking."

        try:
            results = await client.search(phone=phone, confirmation_code=confirmation_code)
        except APIError as exc:
            record("find_reservation", args, f"error:{exc.code}", started)
            return UPSTREAM_DOWN if exc.retryable else f"Lookup failed: {exc.message}"

        live = [r for r in results if r.get("status") != "cancelled"]
        if not live:
            record("find_reservation", args, "cancelled" if results else "not_found", started)
            if results:
                return "That booking was already cancelled. Offer to book a new table."
            return (
                "Nothing matches. Read the code or number back digit by digit and check you "
                "heard it right."
            )

        state.remember_reservations(live)
        found = live[0]
        record("find_reservation", args, f"found:{found['confirmation_code']}", started)
        return (
            f"Found {found['confirmation_code']}: {found['name']}, party of "
            f"{found['party_size']}, {spoken_date(found['date'])} at "
            f"{spoken_time(found['time'])}. If the caller has already said what they want "
            "done, stage it NOW, in this same turn. Do not ask whether to go ahead first -- "
            "the read-back you get back repeats these details and IS that question. Asking "
            "twice wastes the caller's time."
        )

    @function_tool
    async def stage_booking(
        context: RunContext,
        name: str,
        phone: str,
        date: str,
        time: str,
        party_size: int,
        notes: str | None = None,
    ) -> str:
        """Validate a new booking and get the wording to read back.

        This checks availability itself, so a booking can never rest on a time
        nobody confirmed. Read the returned sentence to the caller, wait for a
        yes, then pass the token to commit_booking. If they correct anything,
        call this again with the new details.

        Args:
            name: Name for the reservation.
            phone: Caller's phone number.
            date: Date as YYYY-MM-DD.
            time: Seating time as 24-hour HH:MM.
            party_size: Number of guests.
            notes: Optional request, such as a window seat.
        """
        started = perf_counter()
        args = {"name": name, "phone": phone, "date": date, "time": time, "party_size": party_size}

        missing = [
            label
            for label, value in (
                ("name", name), ("phone number", phone), ("date", date), ("time", time)
            )
            if not (value or "").strip()
        ]
        if missing:
            record("stage_booking", args, f"missing:{','.join(missing)}", started)
            return (
                f"Do not stage yet -- missing: {', '.join(missing)}. Every detail the "
                "caller already said this call still stands; reuse those values and ask "
                "only for what was never given."
            )
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) or not re.fullmatch(r"\d{2}:\d{2}", time):
            record("stage_booking", args, "bad_datetime_format", started)
            return (
                "The date must be YYYY-MM-DD and the time 24-hour HH:MM. Convert what the "
                "caller said -- use find_bookable_date for a bare weekday -- and stage again."
            )

        try:
            clean_name = validate_name(name)
            clean_phone = validate_phone(phone)
            validate_party_size(party_size, rules.max_party_size)
        except ValidationIssue as issue:
            record("stage_booking", args, f"rejected:{issue.code}", started)
            return issue.message

        if (date, time, party_size) not in state.verified_slots:
            try:
                result = await client.availability(date, time, party_size)
            except APIError as exc:
                if exc.code == "INVALID_SLOT":
                    options = await offer_times_on(date)
                    record("stage_booking", args, "invalid_slot", started)
                    return f"We cannot seat {spoken_time(time)} on {spoken_date(date)}." + (
                        f" That day we seat at: {options}." if options else ""
                    )
                record("stage_booking", args, f"error:{exc.code}", started)
                return UPSTREAM_DOWN if exc.retryable else f"Could not verify: {exc.message}"
            if not result.get("available"):
                alternatives = result.get("alternatives") or []
                options = (
                    ", ".join(spoken_time(a["time"]) for a in alternatives) or "nothing that day"
                )
                record("stage_booking", args, "unavailable", started)
                return (
                    f"{spoken_time(time)} is no longer free for {party_size}. Open times: "
                    f"{options}. Offer these and stage again once they pick."
                )
            state.verified_slots.add((date, time, party_size))

        payload = {
            "name": clean_name,
            "phone": clean_phone,
            "date": date,
            "time": time,
            "party_size": party_size,
            "notes": (notes or "").strip() or None,
        }
        state.caller_name, state.caller_phone = clean_name, clean_phone

        existing = state.committed_for_key(state.booking_key(payload))
        if existing:
            record("stage_booking", args, "already_booked", started)
            return (
                f"This exact booking already exists as {existing['confirmation_code']}. Tell "
                "the caller it is confirmed rather than booking it twice."
            )

        action = state.stage("booking", payload, spoken_summary(payload))
        record("stage_booking", args, f"staged:{action.token}", started)
        return (
            f"Read this back, then wait for a yes: {action.readback}. On a clear yes call "
            f"commit_booking with confirmation_token {action.token}. If the caller changes "
            "ANY detail instead of agreeing, call stage_booking again with the corrected "
            "details first -- this token no longer counts."
        )

    @function_tool
    async def commit_booking(context: RunContext, confirmation_token: str) -> str:
        """Create the reservation the caller just confirmed.

        Args:
            confirmation_token: The token returned by stage_booking.
        """
        started = perf_counter()
        args = {"confirmation_token": confirmation_token}

        previous = state.already_committed(confirmation_token)
        if previous:
            record("commit_booking", args, "duplicate_suppressed", started)
            return (
                f"Already confirmed as {previous['confirmation_code']}. Do not book again; "
                "just restate the code."
            )

        try:
            action = state.take_staged(confirmation_token, "booking")
        except ConfirmationError as exc:
            record("commit_booking", args, "confirmation_invalid", started)
            return str(exc)

        if not state.caller_spoke_since(action):
            record("commit_booking", args, "not_yet_confirmed", started)
            return NOT_YET_CONFIRMED

        payload = action.payload
        key = state.booking_key(payload)
        try:
            reservation = await client.create_reservation(
                name=payload["name"],
                phone=payload["phone"],
                date=payload["date"],
                time_=payload["time"],
                party_size=payload["party_size"],
                notes=payload["notes"],
                idempotency_key=key,
            )
        except APIError as exc:
            if exc.status == 409:
                alternatives = exc.payload.get("alternatives") or []
                options = (
                    ", ".join(spoken_time(a["time"]) for a in alternatives) or "nothing that day"
                )
                record("commit_booking", args, "slot_taken", started)
                return (
                    f"That table went while you were confirming. Open times: {options}. "
                    "Apologise briefly, offer these, and stage again."
                )
            record("commit_booking", args, f"error:{exc.code}", started)
            return UPSTREAM_DOWN if exc.retryable else f"The booking failed: {exc.message}"

        state.record_commit(confirmation_token, reservation, key)
        record("commit_booking", args, f"created:{reservation['confirmation_code']}", started)
        return (
            f"Booked. Give the caller the code {reservation['confirmation_code']}, reading the "
            "letters and digits clearly."
        )

    @function_tool
    async def stage_change(
        context: RunContext,
        action: str,
        confirmation_code: str | None = None,
        new_date: str | None = None,
        new_time: str | None = None,
        new_party_size: int | None = None,
        notes: str | None = None,
    ) -> str:
        """Prepare a change or cancellation and get the wording to read back.

        Use find_reservation first.

        Args:
            action: Either "modify" or "cancel".
            confirmation_code: Code of the reservation being changed. Leave it
                out if only one booking has come up in this call -- the code you
                already have is used automatically.
            new_date: New date as YYYY-MM-DD, if it is moving.
            new_time: New 24-hour time, if it is moving.
            new_party_size: New guest count, if it is changing.
            notes: Replacement note, if any.
        """
        started = perf_counter()
        args = {"confirmation_code": confirmation_code, "action": action}
        kind = action.strip().lower()
        if kind not in {"modify", "cancel"}:
            record("stage_change", args, "bad_action", started)
            return 'The action must be "modify" or "cancel".'

        reservation = state.lookup(confirmation_code) if confirmation_code else None
        if reservation is None:
            reservation = state.current_reservation()
        if not reservation:
            record("stage_change", args, "not_looked_up", started)
            return (
                "No booking in hand. If the caller has a code or the phone number on the "
                "booking, look it up with find_reservation first."
            )
        confirmation_code = reservation["confirmation_code"]
        args["confirmation_code"] = confirmation_code

        if kind == "cancel":
            payload = {"reservation_id": reservation["reservation_id"], "code": confirmation_code}
            readback = (
                f"cancelling {confirmation_code}, {reservation['name']}, party of "
                f"{reservation['party_size']} on {spoken_date(reservation['date'])} at "
                f"{spoken_time(reservation['time'])}"
            )
            staged = state.stage("cancellation", payload, readback)
            record("stage_change", args, f"staged_cancel:{staged.token}", started)
            return (
                f"Say that you are {readback}, and that it cannot be undone. On a yes call "
                f"commit_change with confirmation_token {staged.token}."
            )

        # The reservation API's PATCH accepts date, time, party_size and notes.
        # Name and phone are not editable, and a modify that changes none of the
        # four is a write that does nothing -- which the model will then report
        # as success. Both are refused here rather than left to the prompt.
        target_date = new_date or reservation["date"]
        target_time = new_time or reservation["time"]
        target_size = new_party_size or reservation["party_size"]

        # Compare against what the booking already holds rather than against the
        # arguments. Checking only for empty arguments left a hole: the model
        # would pass the CURRENT date, time and party size back and get a write
        # that changed nothing, then report it as a successful update.
        unchanged = (
            target_date == reservation["date"]
            and target_time == reservation["time"]
            and target_size == reservation["party_size"]
            and not (notes or "").strip()
        )
        if unchanged:
            record("stage_change", args, "no_actual_change", started)
            return (
                "That would change nothing, so there is nothing to confirm. A booking's "
                "date, time, party size and note can be edited; the name and phone number "
                "on it cannot. If the caller wants a different name or number, say so "
                "plainly and offer to cancel this booking and take a new one instead."
            )
        try:
            validate_party_size(target_size, rules.max_party_size)
        except ValidationIssue as issue:
            record("stage_change", args, f"rejected:{issue.code}", started)
            return issue.message

        # Only worth checking availability when the slot itself moves. Same
        # slot with a bigger party is the one case a plain availability read
        # gets wrong: it cannot see that the move frees this booking's own
        # seats, so the PATCH's 409 is the only honest answer there.
        slot_moved = (target_date, target_time) != (reservation["date"], reservation["time"])
        if slot_moved:
            try:
                result = await client.availability(target_date, target_time, target_size)
            except APIError as exc:
                if exc.code == "INVALID_SLOT":
                    options = await offer_times_on(target_date)
                    record("stage_change", args, "invalid_slot", started)
                    return (
                        f"We cannot seat {spoken_time(target_time)} on "
                        f"{spoken_date(target_date)}."
                        + (f" That day we seat at: {options}." if options else "")
                    )
                record("stage_change", args, f"error:{exc.code}", started)
                return UPSTREAM_DOWN if exc.retryable else f"Could not verify: {exc.message}"
            if not result.get("available"):
                alternatives = result.get("alternatives") or []
                options = (
                    ", ".join(spoken_time(a["time"]) for a in alternatives)
                    or "nothing else that day"
                )
                record("stage_change", args, "unavailable", started)
                return (
                    f"{spoken_time(target_time)} on {spoken_date(target_date)} is full. "
                    f"Open times: {options}. Offer these and stage again once they pick."
                )

        payload = {
            "reservation_id": reservation["reservation_id"],
            "code": confirmation_code,
            "date": target_date,
            "time": target_time,
            "party_size": target_size,
            "notes": (notes or "").strip() or None,
        }
        readback = (
            f"moving {confirmation_code} to {spoken_date(target_date)} at "
            f"{spoken_time(target_time)} for {target_size}"
        )
        staged = state.stage("modification", payload, readback)
        staged.speech_ref = getattr(context, "speech_handle", None)
        record("stage_change", args, f"staged_modify:{staged.token}", started)
        return (
            f"Read this back, then wait for a yes: {readback}. On a clear yes call "
            f"commit_change with confirmation_token {staged.token}. If the caller changes "
            "any detail instead, stage again first -- this token no longer counts."
        )

    @function_tool
    async def commit_change(context: RunContext, confirmation_token: str) -> str:
        """Apply the change or cancellation the caller just confirmed.

        Args:
            confirmation_token: The token returned by stage_change.
        """
        started = perf_counter()
        args = {"confirmation_token": confirmation_token}

        if state.already_committed(confirmation_token):
            record("commit_change", args, "duplicate_suppressed", started)
            return "That change is already applied. Do not repeat it; restate the outcome."

        staged = state.staged
        if staged is None or staged.token != confirmation_token:
            record("commit_change", args, "confirmation_invalid", started)
            return (
                "That token is not the current confirmation, so the details changed. Stage "
                "again and read the corrected details back."
            )

        if not state.caller_spoke_since(staged):
            record("commit_change", args, "not_yet_confirmed", started)
            return NOT_YET_CONFIRMED
        if staged.kind == "cancellation" and state.ending:
            record("commit_change", args, "blocked_while_ending", started)
            return "The call is ending; do not cancel anything now."

        payload = staged.payload
        try:
            if staged.kind == "cancellation":
                result = await client.cancel_reservation(payload["reservation_id"])
                outcome = f"cancelled:{payload['code']}"
                spoken = f"Cancelled. Confirm {payload['code']} is released and offer to rebook."
            else:
                result = await client.update_reservation(
                    payload["reservation_id"],
                    date=payload["date"],
                    time_=payload["time"],
                    party_size=payload["party_size"],
                    notes=payload["notes"],
                )
                outcome = f"modified:{payload['code']}"
                spoken = (
                    "Updated. Confirm the new details and that the code stays "
                    f"{result.get('confirmation_code', payload['code'])}."
                )
        except APIError as exc:
            if exc.status == 409:
                alternatives = exc.payload.get("alternatives") or []
                options = (
                    ", ".join(spoken_time(a["time"]) for a in alternatives) or "nothing that day"
                )
                record("commit_change", args, "slot_taken", started)
                return f"That time is not free. Open times: {options}. Offer these and stage again."
            record("commit_change", args, f"error:{exc.code}", started)
            return UPSTREAM_DOWN if exc.retryable else f"The change failed: {exc.message}"

        state.record_commit(confirmation_token, result)
        record("commit_change", args, outcome, started)
        return spoken

    @function_tool
    async def transfer_to_human(context: RunContext, reason: str, summary: str) -> str:
        """Hand the call to a colleague, passing on everything collected.

        Use for parties over the house limit, an explicit request for a person,
        or anything outside taking and changing reservations.

        Args:
            reason: Short reason, for example "party larger than eight".
            summary: What the caller wants plus every detail gathered so far.
        """
        started = perf_counter()
        args = {"reason": reason}
        enriched = summary.strip()
        if state.caller_name or state.caller_phone:
            enriched += (
                f"\nCaller: {state.caller_name or 'unknown'} / {state.caller_phone or 'unknown'}"
            )
        if state.staged:
            enriched += f"\nPending {state.staged.kind}: {state.staged.readback}"
        if state.committed:
            codes = ", ".join(r.get("confirmation_code", "?") for r in state.committed.values())
            enriched += f"\nCompleted this call: {codes}"

        try:
            result = await client.handoff(
                reason=reason, conversation_summary=enriched, customer_phone=state.caller_phone
            )
        except APIError as exc:
            record("transfer_to_human", args, f"error:{exc.code}", started)
            return (
                "The handoff queue did not accept it. Apologise, give the caller the "
                "restaurant's direct line, and stay with them."
            )

        state.handoff = result
        record("transfer_to_human", args, f"queued:{result.get('handoff_id')}", started)
        return (
            "A colleague has the details. Tell the caller you are passing them across and "
            "that their information went with them."
        )

    @function_tool
    async def end_call(context: RunContext, reason: str = "caller said goodbye") -> str:
        """End the call after the caller says goodbye or has nothing else.

        Speaks the farewell itself -- do not say a goodbye of your own before or
        after calling this.

        Args:
            reason: Why the call is ending, in a few words.
        """
        started = perf_counter()
        state.ending = True
        record("end_call", {"reason": reason}, "closing", started)

        session = getattr(context, "session", None)
        try:
            if session is not None:
                handle = session.say(FAREWELL, allow_interruptions=False)
                if handle is not None:
                    await handle
        except Exception as exc:  # a farewell must never crash the close
            logger.warning("farewell playback failed: %s", exc)

        # delete_room ends a real call. In console mode it is a documented no-op,
        # so the session has to be shut down explicitly or the agent keeps
        # answering after it has said goodbye.
        try:
            job = get_job_context(required=False)
            if job is not None and getattr(job, "room", None) is not None:
                await job.delete_room()
        except Exception as exc:
            logger.info("delete_room unavailable (%s); shutting the session down", exc)

        try:
            if session is not None:
                session.shutdown(drain=False)
        except Exception as exc:
            logger.warning("session shutdown failed: %s", exc)

        return "The call is ending. Say nothing further."

    return [
        find_bookable_date,
        check_availability,
        find_reservation,
        stage_booking,
        commit_booking,
        stage_change,
        commit_change,
        transfer_to_human,
        list_seating_times,
        end_call,
    ]
