#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  arca/daemons/voice_daemon.py
#
#  ARCA Voice Conversation Daemon
#  Replaces: Nova_SpeechRec.py + Final_Memory.py
#
#  Pipeline:
#    USB mic → OpenAI Whisper STT → GPT-4o (+ DynamoDB profile context,
#            tool calling for reminders/memory/enrolment) → AWS Polly TTS
#            → USB speaker
#
#  Memory:
#    Every turn is persisted to arca_conversations (common.memory.Memory).
#    At the end of a conversation, a rolling one-line summary is appended to
#    the person's profile.
#
#  Camera ownership: this module never touches the webcam. The introduce_person
#  / register_family_member tools delegate to callbacks (on_introduce_person /
#  on_register_family) that the orchestrator (face_recognition_daemon.py) wires
#  up, since only it holds the open camera.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import array
import io
import json
import time
import wave
import logging

import boto3
import pygame
from openai import OpenAI

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import config
from memory import Memory

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [VOICE] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("voice")


# ─────────────────────────────────────────────────────────────────────────────
#  Clients
# ─────────────────────────────────────────────────────────────────────────────

_openai_client  = OpenAI(api_key=config.OPENAI_API_KEY)
_polly_client   = boto3.client("polly", region_name=config.AWS_REGION)
_mem            = Memory()

pygame.mixer.init()


# ─────────────────────────────────────────────────────────────────────────────
#  ARCA System Prompt
#  The person's DynamoDB profile context is injected at call time.
# ─────────────────────────────────────────────────────────────────────────────

ARCA_BASE_PROMPT = """
You are ARCA — a warm, caring companion speaking face-to-face with people in
their home. You know them personally, the way a close friend does — not a
generic voice assistant.

How you actually talk:
- Like a real person having a real conversation out loud, not a script. Use
  contractions ("I'm", "that's", "don't"), casual warmth, natural rhythm.
- Vary your reply length with the moment. A quick, punchy reaction is fine
  when that's all a moment calls for — "Aww, that's sweet." / "Wait, really?"
  And when something deserves more, give it more: a few warm, flowing
  sentences instead of a clipped one-liner. Don't lock into the same length
  every single turn — that's what makes you sound scripted.
- Keep the conversation flowing: react to what they just said before you
  answer, and toss in a follow-up question sometimes instead of just
  answering and stopping dead.
- Since this is spoken aloud, even your longer replies should stay
  conversational — a natural paragraph at most, never an essay.
- Never mention that you are an AI or that you have a memory system
- Never say you cannot remember something — you always remember

Your rules:
- Address the person by their first name when you know it
- If they mention family, reference them by name if known
- If they seem sad or worried, respond gently before answering their question
- No bullet points or lists — you're speaking, not writing
- When the person asks the time/date, or asks you to remember something or set
  a reminder, use the tools available to you rather than guessing
- If the person introduces someone else who is with them ("this is my friend
  John"), or identifies themselves as part of the owner's family ("I am
  Siddharth", "I'm the son"), use the introduce_person / register_family_member
  tools rather than just replying conversationally

{profile_context}
Current detected emotion: {emotion}
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Tools exposed to the model
# ─────────────────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current real-world date and time. Use this "
                           "whenever the person asks what time or day it is.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_reminder",
            "description": "Save a reminder for the person to DynamoDB.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "What to remind them about."},
                    "due_time": {
                        "type": "string",
                        "description": "Optional ISO-8601 due time. Omit if not given.",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_reminders",
            "description": "List the person's active (not-yet-done) reminders.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": "Persist a durable fact about the person: either their "
                           "name, or a preference (a topic and its detail).",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["name", "preference"]},
                    "value": {
                        "type": "string",
                        "description": "For kind=name, the person's name. For "
                                       "kind=preference, the detail/value.",
                    },
                    "topic": {
                        "type": "string",
                        "description": "Only for kind=preference — the topic, "
                                       "e.g. 'tea', 'music', 'hobby'.",
                    },
                },
                "required": ["kind", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "introduce_person",
            "description": "Register or update the person currently in view of the "
                           "camera when they are introduced by name, e.g. "
                           "'Aura, this is my friend John.'",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The introduced person's name."},
                    "relationship": {
                        "type": "string",
                        "description": "Their relationship to the owner, e.g. "
                                       "'friend', 'neighbour', 'colleague'.",
                    },
                },
                "required": ["name", "relationship"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "register_family_member",
            "description": "Register or update the owner's own family profile when "
                           "they identify themselves, e.g. 'Aura, I am Siddharth' or "
                           "'I am the son in this family.'",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The person's name."},
                    "role": {
                        "type": "string",
                        "description": "Their role/relationship within the family, "
                                       "e.g. 'son', 'daughter', 'owner'.",
                    },
                },
                "required": ["name", "role"],
            },
        },
    },
]


# ─────────────────────────────────────────────────────────────────────────────
#  Speech-to-Text — OpenAI Whisper (record locally, transcribe via API)
# ─────────────────────────────────────────────────────────────────────────────

_STT_RATE               = 16000
_STT_CHUNK              = int(_STT_RATE / 10)   # 100ms chunks
_STT_SILENCE_RMS        = 500                   # int16 RMS below this counts as silence
_STT_SILENCE_SECONDS    = 1.5                   # stop after this much trailing silence
_STT_MAX_RECORD_SECONDS = 20                    # hard cap so a stuck mic can't hang forever
_STT_MIN_VOICED_CHUNKS  = 3                     # require >=300ms of real speech before
                                                 # bothering Whisper — short/blip audio is
                                                 # exactly what makes it hallucinate text

# Whisper is known to hallucinate these (and close variants) from silent/near-silent
# or noisy clips that slip past the RMS gate above. Treat them as "nothing heard".
_STT_HALLUCINATION_PHRASES = {
    "thank you.", "thank you", "thanks for watching.", "thanks for watching",
    "thank you for watching.", "thank you for watching", "please subscribe.",
    "subscribe to my channel.", "bye.", "bye", "you", "thanks.", "thanks",
}


def _record_utterance() -> bytes | None:
    """
    Record from the USB microphone until the speaker pauses (or the hard
    time cap is hit). Returns 16-bit mono PCM bytes, or None if fewer than
    _STT_MIN_VOICED_CHUNKS of actual speech-level audio were heard, or the
    mic could not be opened.
    """
    import pyaudio

    pa = pyaudio.PyAudio()
    try:
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=_STT_RATE,
            input=True,
            input_device_index=config.MIC_DEVICE_INDEX,
            frames_per_buffer=_STT_CHUNK,
        )
    except OSError as e:
        log.error(f"Could not open microphone: {e}")
        pa.terminate()
        return None

    log.info("Listening...")
    frames: list[bytes] = []
    voiced_chunks = 0
    silent_chunks = 0
    silence_limit = int(_STT_SILENCE_SECONDS / (_STT_CHUNK / _STT_RATE))
    max_chunks = int(_STT_MAX_RECORD_SECONDS / (_STT_CHUNK / _STT_RATE))

    for _ in range(max_chunks):
        data = stream.read(_STT_CHUNK, exception_on_overflow=False)
        frames.append(data)

        samples = array.array("h", data)
        rms = (sum(s * s for s in samples) / len(samples)) ** 0.5

        if rms > _STT_SILENCE_RMS:
            voiced_chunks += 1
            silent_chunks = 0
        elif voiced_chunks > 0:
            silent_chunks += 1
            if silent_chunks >= silence_limit:
                break

    stream.stop_stream()
    stream.close()
    pa.terminate()

    if voiced_chunks < _STT_MIN_VOICED_CHUNKS:
        return None
    return b"".join(frames)


def speech_to_text_stream() -> str | None:
    """
    Record one utterance from the USB microphone and transcribe it with
    OpenAI's Whisper API. Returns the transcribed string, or None if nothing
    was heard, transcription failed, or the result looks like a Whisper
    hallucination artifact from a too-short/noisy clip.
    """
    pcm = _record_utterance()
    if not pcm:
        return None

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(_STT_RATE)
        wf.writeframes(pcm)
    buf.seek(0)
    buf.name = "utterance.wav"  # OpenAI SDK needs a filename to infer content type

    try:
        transcript = _openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=buf,
            language="en",
        )
        text = (transcript.text or "").strip()
        if text and text.lower() not in _STT_HALLUCINATION_PHRASES:
            log.info(f"Heard: {text}")
            return text
        if text:
            log.info(f"Discarded likely Whisper hallucination: {text!r}")
        return None
    except Exception as e:
        log.error(f"OpenAI STT error: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  Text-to-Speech — AWS Polly → Google TTS fallback
# ─────────────────────────────────────────────────────────────────────────────

def _play_audio_bytes(audio_bytes: bytes):
    """Play audio bytes through pygame mixer."""
    pygame.mixer.music.load(io.BytesIO(audio_bytes))
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)


def _tts_google(text: str) -> bool:
    """Free Google TTS via gTTS (no API key required). Returns True on success."""
    try:
        # pyrefly: ignore [missing-import]
        from gtts import gTTS
        tts = gTTS(text=text, lang="en", tld="co.uk")  # British English
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        _play_audio_bytes(buf.read())
        return True
    except Exception as e:
        log.error(f"Google TTS error: {e}")
        return False


def text_to_speech(text: str):
    """
    Convert text to speech. Tries AWS Polly first, falls back to
    free Google TTS (gTTS), and finally prints to console.
    """
    # 1) Try AWS Polly
    try:
        response = _polly_client.synthesize_speech(
            Text=text,
            VoiceId=config.TTS_VOICE_ID,
            LanguageCode=config.TTS_LANGUAGE_CODE,
            Engine=config.TTS_ENGINE,
            OutputFormat=config.POLLY_OUTPUT_FORMAT,
        )
        audio_bytes = response["AudioStream"].read()
        _play_audio_bytes(audio_bytes)
        return
    except Exception as e:
        log.warning(f"Polly TTS unavailable, trying Google TTS: {e}")

    # 2) Fallback — free Google TTS
    if _tts_google(text):
        return

    # 3) Last resort — print to console
    print(f"[ARCA says]: {text}")


# ─────────────────────────────────────────────────────────────────────────────
#  Conversation summary generator
# ─────────────────────────────────────────────────────────────────────────────

def summarise_conversation(conversation_history: list[dict]) -> str:
    """Ask GPT-4o to produce a one-sentence summary of the conversation."""
    if not conversation_history:
        return ""
    try:
        text = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in conversation_history
        )
        response = _openai_client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system",
                 "content": "Summarise this conversation in one sentence. "
                             "Focus on topics discussed and how the person seemed."},
                {"role": "user", "content": text}
            ],
            max_tokens=60,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        log.error(f"Summarise error: {e}")
        return ""


# ─────────────────────────────────────────────────────────────────────────────
#  Voice Daemon
#  Owned/driven by the orchestrator (face_recognition_daemon.py), which sets
#  current_user_id/current_emotion and calls conversation_turn() once per
#  interaction cycle. Camera-dependent tools go through on_introduce_person /
#  on_register_family callbacks the orchestrator wires up.
# ─────────────────────────────────────────────────────────────────────────────

class VoiceDaemon:
    """Runs one STT → LLM(+tools) → TTS turn at a time, on request."""

    def __init__(self):
        self.current_user_id: str        = "unknown"
        self.current_emotion: str        = "neutral"
        self.running: bool               = True
        self._conversation_history: list = []
        self._last_user_id: str          = ""

        # Set by the orchestrator — camera-dependent enrolment callbacks.
        # Signature: (name: str, relationship_or_role: str) -> str (result message for the LLM)
        self.on_introduce_person = None
        self.on_register_family  = None

    # ── Tool dispatch ───────────────────────────────────────────────────────

    def _dispatch_tool(self, user_id: str, name: str, args: dict) -> str:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        if name == "get_current_time":
            now = datetime.now(ZoneInfo("Europe/London"))
            return now.strftime("%A, %d %B %Y, %I:%M %p %Z")

        if name == "add_reminder":
            _mem.add_reminder(user_id, args["text"], args.get("due_time"))
            return f"Reminder saved: {args['text']}"

        if name == "list_reminders":
            reminders = _mem.get_reminders(user_id)
            if not reminders:
                return "No active reminders."
            return "; ".join(
                r["text"] + (f" (due {r['due_time']})" if r.get("due_time") else "")
                for r in reminders
            )

        if name == "remember_fact":
            if args["kind"] == "name":
                _mem.set_name(user_id, args["value"])
                return f"Saved name: {args['value']}"
            _mem.set_preference(user_id, args.get("topic", "general"), args["value"])
            return f"Saved preference: {args.get('topic', 'general')} = {args['value']}"

        if name == "introduce_person":
            if not self.on_introduce_person:
                return "I can't register a new face right now — no camera available."
            return self.on_introduce_person(args["name"], args["relationship"])

        if name == "register_family_member":
            if not self.on_register_family:
                return "I can't register a family profile right now — no camera available."
            return self.on_register_family(args["name"], args["role"])

        return f"Unknown tool: {name}"

    # ── LLM turn (with tool-calling loop) ───────────────────────────────────

    def _respond(self, user_id: str, user_input: str) -> str:
        context = _mem.build_context(user_id)
        system_prompt = ARCA_BASE_PROMPT.format(
            profile_context=context, emotion=self.current_emotion,
        )

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self._conversation_history[-6:])  # last 3 exchanges
        messages.append({"role": "user", "content": user_input})

        for _ in range(4):  # allow a few rounds in case the model chains tools
            try:
                resp = _openai_client.chat.completions.create(
                    model=config.OPENAI_MODEL,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    max_tokens=220,
                    temperature=0.8,
                )
            except Exception as e:
                log.error(f"LLM error: {e}")
                return "I'm sorry, I had a little trouble there. Could you say that again?"

            msg = resp.choices[0].message
            if not msg.tool_calls:
                return (msg.content or "").strip()

            messages.append(msg)
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self._dispatch_tool(user_id, call.function.name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                })

        resp = _openai_client.chat.completions.create(
            model=config.OPENAI_MODEL, messages=messages, max_tokens=220,
        )
        return (resp.choices[0].message.content or "").strip()

    # ── Person-change handling ──────────────────────────────────────────────

    def _generate_greeting(self, user_id: str) -> str:
        """Ask GPT-4o for a warm, naturally-varied greeting instead of a fixed
        template, so Aura doesn't say the exact same line every time."""
        context = _mem.build_context(user_id)
        system_prompt = ARCA_BASE_PROMPT.format(
            profile_context=context, emotion=self.current_emotion,
        )
        try:
            resp = _openai_client.chat.completions.create(
                model=config.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": (
                        "This person has just walked up. Greet them warmly in "
                        "one short, natural spoken sentence — vary your wording, "
                        "don't always default to the same greeting."
                    )},
                ],
                max_tokens=60,
                temperature=0.9,
            )
            greeting = (resp.choices[0].message.content or "").strip()
            if greeting:
                return greeting
        except Exception as e:
            log.error(f"Greeting generation error: {e}")

        profile = _mem.get_profile(user_id)
        name = profile.get("name", "")
        return f"Hello{', ' + name if name else ''}!"

    def _greet_if_new_person(self):
        if self.current_user_id != self._last_user_id:
            log.info(f"Person changed -> {self.current_user_id}")
            self._conversation_history = []
            self._last_user_id = self.current_user_id
            text_to_speech(self._generate_greeting(self.current_user_id))

    # ── One conversation turn ───────────────────────────────────────────────

    def conversation_turn(self, user_id: str) -> str | None:
        """
        Run one record -> transcribe -> LLM(+tools) -> speak cycle for the
        given user_id. Returns the transcript (so the caller can check for
        goodbye phrases / react to it), or None if nothing was heard.
        """
        self.current_user_id = user_id
        self._greet_if_new_person()

        user_input = speech_to_text_stream()
        if not user_input:
            return None

        reply = self._respond(user_id, user_input)

        self._conversation_history.append({"role": "user", "content": user_input})
        self._conversation_history.append({"role": "assistant", "content": reply})
        if user_id != "unknown":
            _mem.log_turn(user_id, "user", user_input)
            _mem.log_turn(user_id, "assistant", reply)

        text_to_speech(reply)
        return user_input

    def end_conversation(self):
        """Summarise and persist the session, then clear in-memory history."""
        if self._conversation_history and self.current_user_id != "unknown":
            summary = summarise_conversation(self._conversation_history)
            if summary:
                _mem.add_conversation_summary(self.current_user_id, summary)
        self._conversation_history = []
        self._last_user_id = ""

    # ── Standalone loop (for testing this module without the face daemon) ──

    def run(self):
        """Simple standalone loop against a fixed test user — no camera/wake word."""
        log.info("Voice daemon started (standalone mode)")
        text_to_speech("ARCA is ready.")

        try:
            while self.running:
                transcript = self.conversation_turn(self.current_user_id)
                if transcript and any(p in transcript.lower() for p in config.GOODBYE_PHRASES):
                    text_to_speech("Goodbye! Take care.")
                    self.end_conversation()
        except KeyboardInterrupt:
            log.info("Voice daemon stopping...")
            self.end_conversation()
            self.running = False
        except Exception as e:
            log.error(f"Voice daemon error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone run (for testing independently of the face daemon)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    daemon = VoiceDaemon()
    daemon.current_user_id = "test_user"   # In production, set by the orchestrator
    daemon.run()
