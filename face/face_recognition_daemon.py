#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  arca/face_recognition_daemon.py
#
#  Aura's event-driven orchestrator: an IDLE/ACTIVE state machine.
#
#  IDLE   — only the wake-word listener runs (mic only, camera off, no cloud
#           calls). This is where Aura spends most of its time.
#  ACTIVE — triggered by the wake word. Camera turns on, Rekognition
#           identifies who's in frame (registering them if they're new), and
#           a full voice conversation runs (STT -> GPT-4o w/ tools -> TTS),
#           reusing their DynamoDB profile so returning people are greeted by
#           name and never re-asked who they are. Drops back to IDLE (camera
#           off) on a goodbye phrase or a period of silence.
#
#  Mid-conversation, two voice tools let people introduce themselves or
#  others without a separate enrolment flow:
#    "Aura, this is my friend John"   -> introduce_person tool
#    "Aura, I am Siddharth, the son"  -> register_family_member tool
#  Both need the frame captured for the current turn, which only this
#  orchestrator has access to — see _make_introduce_handler / _make_family_handler.
#
#  Run:
#      python face_recognition_daemon.py
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import logging
import os
import sys
import time

import cv2

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "common"))  # config, memory
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "voice"))   # voice_daemon, wake_word
# face_identity is a sibling of this file, so its own directory (added
# automatically by Python when this script is run directly) covers it.

import config
import face_identity
from memory import Memory
from voice_daemon import VoiceDaemon, speech_to_text_stream, text_to_speech
from wake_word import WakeWordListener

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [FACE] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("arca.face_daemon")

_mem = Memory()


def _capture_frame_jpeg(cap) -> bytes:
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed to read from webcam")
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return buf.tobytes()


# How many voice-hallucination retries to tolerate before giving up on a
# question rather than looping forever on garbage transcripts.
_MAX_ENROLMENT_RETRIES = 4

# Extra frames captured (beyond the one already in hand) so the Rekognition
# match is robust to a single bad angle/lighting frame, rather than pinned to
# one snapshot.
_ENROLMENT_EXTRA_FRAMES = 2
_ENROLMENT_FRAME_GAP_S = 0.4


def _ask_until_answered(question: str, retry_question: str) -> str | None:
    """Ask a question via voice, retrying on empty/hallucinated answers up to
    _MAX_ENROLMENT_RETRIES times. Returns the answer, or None if we gave up."""
    text_to_speech(question)
    for _ in range(_MAX_ENROLMENT_RETRIES):
        answer = (speech_to_text_stream() or "").strip()
        if answer:
            return answer
        text_to_speech(retry_question)
    return None


def _enroll_new_person(cap, image_bytes: bytes) -> str | None:
    """
    Voice-driven enrolment for a person Rekognition has never seen before:
    ask their name, ask their relationship to the owner, create their
    DynamoDB profile, then register several frames of their face so they're
    recognised reliably from now on. Returns the new user_id, or None if the
    profile couldn't be saved (caller should treat them as still unknown).
    """
    name = _ask_until_answered(
        "Hello! What is your name?",
        "Sorry, I didn't catch that. What is your name?",
    )
    if not name:
        text_to_speech("I'm having trouble hearing you — let's try again later.")
        return None

    relationship = _ask_until_answered(
        f"Nice to meet you, {name}. What is your relationship with my owner? "
        f"For example, friend, family member, colleague, or neighbor.",
        "Sorry, I didn't catch that — what's your relationship with my owner?",
    ) or "unknown"

    user_id = _mem.create_profile(name=name, relationship=relationship)
    if user_id is None:
        text_to_speech(
            "I'm sorry, I had trouble saving your details just now. "
            "I may ask again next time."
        )
        return None

    frames = [image_bytes]
    for _ in range(_ENROLMENT_EXTRA_FRAMES):
        time.sleep(_ENROLMENT_FRAME_GAP_S)
        try:
            frames.append(_capture_frame_jpeg(cap))
        except RuntimeError:
            pass  # skip a dropped frame, we still have the others

    registered = 0
    for f in frames:
        try:
            face_identity.register_new_face(f, user_id)
            registered += 1
        except Exception as e:
            log.warning(f"Enrolment frame failed for {name} ({user_id}): {e}")

    if registered == 0:
        text_to_speech(
            "I've saved your details, but I had trouble getting a clear "
            "look at your face. I may ask your name again next time."
        )
    else:
        text_to_speech(f"Thanks, {name}! I'll remember you next time.")

    return user_id


def _make_introduce_handler(frame_holder: dict):
    """
    Builds the on_introduce_person callback for VoiceDaemon: registers or
    updates whoever is currently in frame under the name/relationship given
    mid-conversation ("this is my friend John"), using the most recent frame
    captured by the orchestrator's main loop.
    """
    def handler(name: str, relationship: str) -> str:
        frame = frame_holder.get("jpeg")
        if frame is None:
            return "I can't see anyone clearly right now to remember them by."

        result = face_identity.identify_face(frame)

        if result.matched:
            _mem.upsert_profile(result.user_id, name=name, relationship=relationship)
            return f"Got it, I've updated {name}'s profile."

        if not result.face_detected:
            return "I couldn't get a clear look at their face — could they look at the camera?"

        user_id = _mem.create_profile(name=name, relationship=relationship)
        if user_id is None:
            return "I had trouble saving that just now, sorry."

        try:
            face_identity.register_new_face(frame, user_id)
        except Exception as e:
            log.error(f"introduce_person face registration failed for {name}: {e}")
            return f"I've saved {name}'s details, but couldn't get a clear look at their face."

        return f"Nice to meet {name}! I'll remember them next time."

    return handler


def _make_family_handler(frame_holder: dict):
    """
    Builds the on_register_family callback for VoiceDaemon: registers or
    updates the owner's family profile when someone identifies themselves
    ("I am Siddharth", "I'm the son in this family").
    """
    def handler(name: str, role: str) -> str:
        frame = frame_holder.get("jpeg")
        if frame is None:
            return "I can't see you clearly right now to remember you by."

        result = face_identity.identify_face(frame)

        if result.matched:
            _mem.upsert_profile(result.user_id, name=name, relationship=role, is_family=True)
            return f"Got it, {name} — I'll remember you as {role}."

        if not result.face_detected:
            return "I couldn't get a clear look at your face — could you look at the camera?"

        user_id = _mem.create_profile(name=name, relationship=role)
        if user_id is None:
            return "I had trouble saving that just now, sorry."

        _mem.upsert_profile(user_id, is_family=True)
        try:
            face_identity.register_new_face(frame, user_id)
        except Exception as e:
            log.error(f"register_family_member face registration failed for {name}: {e}")
            return f"I've saved your details, {name}, but couldn't get a clear look at your face."

        return f"Nice to meet you, {name}! I'll remember you as {role} from now on."

    return handler


def main():
    face_identity.ensure_collection()
    face_identity.ensure_bucket()

    wake_word = WakeWordListener()
    voice = VoiceDaemon()

    frame_holder: dict = {"jpeg": None}
    voice.on_introduce_person = _make_introduce_handler(frame_holder)
    voice.on_register_family  = _make_family_handler(frame_holder)

    log.info("Aura ready. Waiting for the wake word...")

    try:
        while True:
            # ── IDLE: only the wake-word listener runs, camera stays off ──
            wake_word.wait_for_wake_word()

            # ── ACTIVE: open the camera and start a conversation ──
            cap = cv2.VideoCapture(config.WEBCAM_INDEX)
            if not cap.isOpened():
                log.warning(f"Could not open webcam at index {config.WEBCAM_INDEX} "
                            f"-- continuing in voice-only mode")
                cap = None

            text_to_speech("Yes? I'm listening.")
            last_activity = time.time()

            # Sticky identity across turns: a single bad-angle/motion-blur frame
            # shouldn't drop the known person back to "unknown" and re-trigger
            # the greeting. Only give up on them after a few consecutive misses.
            known_user_id = "unknown"
            miss_streak = 0
            MISS_TOLERANCE = 2

            while True:
                frame_holder["jpeg"] = None
                this_turn_user_id = "unknown"

                if cap is not None:
                    try:
                        frame = _capture_frame_jpeg(cap)
                        frame_holder["jpeg"] = frame
                        result = face_identity.identify_face(frame)
                        if result.matched:
                            this_turn_user_id = result.user_id
                        elif result.face_detected and known_user_id == "unknown":
                            # Only run enrolment when nobody is currently known —
                            # otherwise a brief misread of the known person's face
                            # would wrongly enrol them as a second "new" profile.
                            this_turn_user_id = _enroll_new_person(cap, frame) or "unknown"
                    except RuntimeError as e:
                        log.warning(f"{e} -- continuing without a frame this turn")

                if this_turn_user_id != "unknown":
                    known_user_id = this_turn_user_id
                    miss_streak = 0
                else:
                    miss_streak += 1
                    if miss_streak > MISS_TOLERANCE:
                        known_user_id = "unknown"

                transcript = voice.conversation_turn(known_user_id)

                if transcript is None:
                    if time.time() - last_activity > config.CONVERSATION_IDLE_TIMEOUT_S:
                        log.info("No speech for a while -- returning to idle.")
                        break
                    continue

                last_activity = time.time()
                if any(p in transcript.lower() for p in config.GOODBYE_PHRASES):
                    text_to_speech("Goodbye! Take care.")
                    break

            voice.end_conversation()
            if cap is not None:
                cap.release()
            log.info("Back to idle -- camera off.")

    except KeyboardInterrupt:
        log.info("Shutting down Aura.")
    finally:
        wake_word.close()


if __name__ == "__main__":
    main()
