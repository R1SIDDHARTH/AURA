# ─────────────────────────────────────────────────────────────────────────────
#  arca/memory.py
#
#  ARCA Cloud Memory Layer
#
#  A standalone, reusable memory manager backed by AWS DynamoDB. It stores and
#  retrieves user-specific information so the assistant can give personalised
#  responses across sessions:
#
#     • Profile      — name, relationship, preferences, medication, last mood
#     • Conversations — full turn-by-turn history + rolling one-line summaries
#     • Reminders     — free-text reminders with an optional due time
#
#  Design notes:
#    - Uses the boto3 *resource* API (high-level) so we work with native Python
#      types instead of the {"S": "..."} attribute-value maps.
#    - Every public method is defensive: a DynamoDB / network failure logs an
#      error and returns a safe empty value rather than crashing the assistant.
#    - Nothing here is specific to the voice daemon — import Memory anywhere.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key

import config

log = logging.getLogger("arca.memory")


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string (used for timestamps/sort keys)."""
    return datetime.now(timezone.utc).isoformat()


def _clean(obj: Any) -> Any:
    """
    Recursively convert DynamoDB Decimal values back into int/float so callers
    (and json.dumps) never have to think about Decimal.
    """
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, Decimal):
        # Whole numbers → int, otherwise float
        return int(obj) if obj % 1 == 0 else float(obj)
    return obj


# ─────────────────────────────────────────────────────────────────────────────
#  Memory manager
# ─────────────────────────────────────────────────────────────────────────────

class Memory:
    """
    Cloud memory manager for a single ARCA deployment.

    Usage:
        mem = Memory()
        profile = mem.get_profile("alice")
        mem.set_preference("alice", "tea", "milk, no sugar")
        mem.add_reminder("alice", "Take heart tablets", due_time="2026-08-02T09:00:00+00:00")
        context = mem.build_context("alice")   # ready to inject into a prompt
    """

    def __init__(self, region_name: str | None = None):
        self._dynamo = boto3.resource(
            "dynamodb",
            region_name=region_name or config.AWS_REGION,
        )
        self._profiles = self._dynamo.Table(config.TABLE_PROFILES)
        self._conversations = self._dynamo.Table(config.TABLE_CONVERSATIONS)
        self._reminders = self._dynamo.Table(config.TABLE_REMINDERS)

    # ── Profiles ────────────────────────────────────────────────────────────

    def get_profile(self, user_id: str) -> dict:
        """
        Return a person's profile, or an empty dict on first meeting / error.
        Preferences are stored as a map: {topic: detail}.
        """
        try:
            resp = self._profiles.get_item(Key={"user_id": user_id})
            item = resp.get("Item")
            if not item:
                log.info(f"No profile for user_id={user_id} — first meeting")
                return {}
            return _clean(item)
        except Exception as e:
            log.error(f"get_profile error: {e}")
            return {}

    def create_profile(self, name: str, relationship: str = "unknown") -> str | None:
        """
        Create a brand-new profile for a person the assistant has just met
        (typically called right after face-based enrolment). Returns the
        generated user_id on success, or None if the DynamoDB write failed —
        callers must check for None and abort enrolment (e.g. don't register
        the face in Rekognition) rather than handing off a dangling id with
        no backing profile.
        """
        user_id = str(uuid.uuid4())
        try:
            self._profiles.put_item(
                Item={
                    "user_id": user_id,
                    "name": name,
                    "relationship": relationship,
                    "preferences": {},
                    "conversation_summaries": [],
                    "created_at": _now_iso(),
                    "last_seen": _now_iso(),
                }
            )
            log.info(f"Created new profile {user_id}: name={name}, relationship={relationship}")
            return user_id
        except Exception as e:
            log.error(f"create_profile error: {e}")
            return None

    def upsert_profile(self, user_id: str, **fields) -> None:
        """
        Create or update arbitrary top-level profile fields (name, relationship,
        medication, last_emotion, ...). Only the provided fields are touched.
        """
        if not fields:
            return
        try:
            set_parts, names, values = [], {}, {}
            for i, (k, v) in enumerate(fields.items()):
                set_parts.append(f"#f{i} = :v{i}")
                names[f"#f{i}"] = k
                values[f":v{i}"] = v
            # Always stamp last_seen
            set_parts.append("last_seen = :ls")
            values[":ls"] = _now_iso()

            self._profiles.update_item(
                Key={"user_id": user_id},
                UpdateExpression="SET " + ", ".join(set_parts),
                ExpressionAttributeNames=names,
                ExpressionAttributeValues=values,
            )
            log.info(f"Profile updated for {user_id}: {list(fields)}")
        except Exception as e:
            log.error(f"upsert_profile error: {e}")

    def set_name(self, user_id: str, name: str) -> None:
        self.upsert_profile(user_id, name=name)

    def set_preference(self, user_id: str, topic: str, detail: str) -> None:
        """Store a single preference under profile.preferences[topic] = detail."""
        try:
            self._profiles.update_item(
                Key={"user_id": user_id},
                UpdateExpression=(
                    "SET preferences = if_not_exists(preferences, :empty), "
                    "last_seen = :ls"
                ),
                ExpressionAttributeValues={":empty": {}, ":ls": _now_iso()},
            )
            self._profiles.update_item(
                Key={"user_id": user_id},
                UpdateExpression="SET preferences.#t = :d",
                ExpressionAttributeNames={"#t": topic},
                ExpressionAttributeValues={":d": detail},
            )
            log.info(f"Preference saved for {user_id}: {topic} = {detail}")
        except Exception as e:
            log.error(f"set_preference error: {e}")

    # ── Conversations ─────────────────────────────────────────────────────────

    def log_turn(self, user_id: str, role: str, content: str) -> None:
        """
        Persist a single conversation turn to the conversations table.
        Sort key is an ISO timestamp so history reads back in order.
        """
        try:
            self._conversations.put_item(
                Item={
                    "user_id": user_id,
                    "timestamp": _now_iso(),
                    "role": role,
                    "content": content,
                }
            )
        except Exception as e:
            log.error(f"log_turn error: {e}")

    def get_recent_turns(self, user_id: str, limit: int = 10) -> list[dict]:
        """Return the most recent conversation turns, oldest-first."""
        try:
            resp = self._conversations.query(
                KeyConditionExpression=Key("user_id").eq(user_id),
                ScanIndexForward=False,   # newest first
                Limit=limit,
            )
            items = _clean(resp.get("Items", []))
            items.reverse()               # back to chronological order
            return items
        except Exception as e:
            log.error(f"get_recent_turns error: {e}")
            return []

    def add_conversation_summary(self, user_id: str, summary: str) -> None:
        """
        Append a one-line summary to profile.conversation_summaries, keeping only
        the last CONVERSATION_HISTORY_N entries.
        """
        if not summary:
            return
        try:
            profile = self.get_profile(user_id)
            summaries = profile.get("conversation_summaries", [])
            summaries.append({"timestamp": _now_iso(), "summary": summary})
            summaries = summaries[-config.CONVERSATION_HISTORY_N:]
            self._profiles.update_item(
                Key={"user_id": user_id},
                UpdateExpression="SET conversation_summaries = :s, last_seen = :t",
                ExpressionAttributeValues={":s": summaries, ":t": _now_iso()},
            )
            log.info(f"Conversation summary saved for {user_id}")
        except Exception as e:
            log.error(f"add_conversation_summary error: {e}")

    def get_recent_summaries(self, user_id: str, n: int = 3) -> list[str]:
        profile = self.get_profile(user_id)
        summaries = profile.get("conversation_summaries", [])
        return [s["summary"] for s in summaries[-n:]]

    # ── Reminders ─────────────────────────────────────────────────────────────

    def add_reminder(
        self, user_id: str, text: str, due_time: str | None = None
    ) -> str:
        """
        Store a reminder. due_time is an optional ISO-8601 string. Returns the
        generated reminder_id.
        """
        reminder_id = str(uuid.uuid4())
        try:
            self._reminders.put_item(
                Item={
                    "user_id": user_id,
                    "reminder_id": reminder_id,
                    "text": text,
                    "due_time": due_time or "",
                    "done": False,
                    "created": _now_iso(),
                }
            )
            log.info(f"Reminder added for {user_id}: {text} (due {due_time})")
        except Exception as e:
            log.error(f"add_reminder error: {e}")
        return reminder_id

    def get_reminders(
        self, user_id: str, include_done: bool = False
    ) -> list[dict]:
        """Return a user's reminders, soonest due-time first."""
        try:
            resp = self._reminders.query(
                KeyConditionExpression=Key("user_id").eq(user_id)
            )
            items = _clean(resp.get("Items", []))
            if not include_done:
                items = [r for r in items if not r.get("done")]
            # Sort: reminders with a due_time first (ascending), then undated
            items.sort(key=lambda r: (r.get("due_time") == "", r.get("due_time")))
            return items
        except Exception as e:
            log.error(f"get_reminders error: {e}")
            return []

    def get_due_reminders(self, user_id: str, as_of: str | None = None) -> list[dict]:
        """Return not-done reminders whose due_time is at or before `as_of` (now)."""
        as_of = as_of or _now_iso()
        return [
            r for r in self.get_reminders(user_id)
            if r.get("due_time") and r["due_time"] <= as_of
        ]

    def complete_reminder(self, user_id: str, reminder_id: str) -> None:
        try:
            self._reminders.update_item(
                Key={"user_id": user_id, "reminder_id": reminder_id},
                UpdateExpression="SET done = :d",
                ExpressionAttributeValues={":d": True},
            )
            log.info(f"Reminder completed: {reminder_id}")
        except Exception as e:
            log.error(f"complete_reminder error: {e}")

    # ── Retrieval for prompting ───────────────────────────────────────────────

    def build_context(self, user_id: str) -> str:
        """
        Build a human-readable context block summarising everything ARCA knows
        about this person. Inject this straight into the LLM system prompt.
        """
        profile = self.get_profile(user_id)
        if not profile:
            return (
                "You have not met this person before. "
                "Greet them warmly and ask for their name."
            )

        name = profile.get("name", "this person")
        relation = profile.get("relationship", "")
        prefs = profile.get("preferences", {}) or {}
        meds = profile.get("medication", "")
        emotion = profile.get("last_emotion", "neutral")
        summaries = self.get_recent_summaries(user_id, n=3)
        reminders = self.get_reminders(user_id)

        prefs_text = (
            "; ".join(f"{k}: {v}" for k, v in prefs.items())
            if prefs else "none recorded yet"
        )
        history_text = (
            "\n".join(f"  - {s}" for s in summaries)
            if summaries else "  (no prior conversations)"
        )
        reminder_text = (
            "\n".join(
                f"  - {r['text']}"
                + (f" (due {r['due_time']})" if r.get("due_time") else "")
                for r in reminders
            )
            if reminders else "  (none)"
        )

        return (
            f"Current person: {name}\n"
            f"Relationship: {relation or 'not specified'}\n"
            f"Preferences: {prefs_text}\n"
            f"Medication schedule: {meds or 'none recorded'}\n"
            f"Last detected mood: {emotion}\n"
            f"Recent conversation history:\n{history_text}\n"
            f"Active reminders:\n{reminder_text}"
        )
