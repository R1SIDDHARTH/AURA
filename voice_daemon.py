#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  arca/daemons/voice_daemon.py
#
#  ARCA Voice Conversation Daemon — Phase 1
#  Replaces: Nova_SpeechRec.py + Final_Memory.py
#
#  Pipeline:
#    USB mic → Google Cloud STT → GPT-4o (+ DynamoDB profile context)
#            → AWS Polly TTS → USB speaker
#
#  Memory:
#    Before each conversation: loads person's DynamoDB profile
#    After each conversation:  saves summary back to DynamoDB
# ─────────────────────────────────────────────────────────────────────────────

import io
import json
import queue
import threading
import time
import logging
from datetime import datetime, timezone

import boto3
import pygame
from openai import OpenAI

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

# Import Google Cloud STT only if credentials are available
if config.GOOGLE_STT_AVAILABLE:
    from google.cloud import speech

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
_polly_client   = boto3.client("polly",    region_name=config.AWS_REGION)
_dynamo_client  = boto3.client("dynamodb", region_name=config.AWS_REGION)

_stt_client = None
if config.GOOGLE_STT_AVAILABLE:
    _stt_client = speech.SpeechClient()
    log.info("Google Cloud STT initialised")
else:
    log.warning("Google Cloud STT unavailable — using keyboard input fallback")

pygame.mixer.init()


# ─────────────────────────────────────────────────────────────────────────────
#  ARCA System Prompt
#  This replaces Nova's generic "assistant" prompt.
#  The person's DynamoDB profile is injected at call time.
# ─────────────────────────────────────────────────────────────────────────────

ARCA_BASE_PROMPT = """
You are ARCA — Autonomous Robot to Care for the Aged. You are a friendly,
warm companion robot speaking face-to-face with an elderly person in their home.

Your personality:
- Warm, patient, and caring — like a trusted friend
- Concise: 1–2 short sentences per response (this is spoken aloud)
- Never mention that you are an AI or that you have a memory system
- Never say you cannot remember something — you always remember

Your rules:
- Address the person by their first name when you know it
- If they mention family, reference them by name if known
- If they seem sad or worried, respond gently before answering their question
- Always speak naturally, as if in normal conversation
- Avoid bullet points or lists — you are speaking, not writing

{profile_context}
"""


# ─────────────────────────────────────────────────────────────────────────────
#  DynamoDB — load and save person profile
# ─────────────────────────────────────────────────────────────────────────────

def load_profile(user_id: str) -> dict:
    """
    Load a person's profile from DynamoDB.
    Returns empty dict if person is not yet enrolled (first meeting).
    """
    try:
        response = _dynamo_client.get_item(
            TableName=config.TABLE_PROFILES,
            Key={"user_id": {"S": user_id}}
        )
        if "Item" not in response:
            log.info(f"No profile found for user_id={user_id} — first meeting")
            return {}

        item = response["Item"]
        return {
            "user_id":           item.get("user_id",           {}).get("S", ""),
            "name":              item.get("name",              {}).get("S", ""),
            "relationship":      item.get("relationship",      {}).get("S", ""),
            "preferences":       item.get("preferences",       {}).get("S", ""),
            "medication":        item.get("medication",        {}).get("S", ""),
            "last_emotion":      item.get("last_emotion",      {}).get("S", "neutral"),
            "conversation_summaries": json.loads(
                item.get("conversation_summaries", {}).get("S", "[]")
            ),
        }
    except Exception as e:
        log.error(f"DynamoDB load_profile error: {e}")
        return {}


def save_conversation_summary(user_id: str, summary: str):
    """
    Append a short conversation summary to the person's DynamoDB profile.
    Keeps only the last N summaries (defined in config).
    """
    try:
        profile = load_profile(user_id)
        summaries = profile.get("conversation_summaries", [])
        summaries.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary":   summary,
        })
        # Keep only the last N summaries
        summaries = summaries[-config.CONVERSATION_HISTORY_N:]

        _dynamo_client.update_item(
            TableName=config.TABLE_PROFILES,
            Key={"user_id": {"S": user_id}},
            UpdateExpression="SET conversation_summaries = :s, last_seen = :t",
            ExpressionAttributeValues={
                ":s": {"S": json.dumps(summaries)},
                ":t": {"S": datetime.now(timezone.utc).isoformat()},
            }
        )
        log.info("Conversation summary saved to DynamoDB")
    except Exception as e:
        log.error(f"DynamoDB save_summary error: {e}")


def build_profile_context(profile: dict) -> str:
    """Build the profile block that gets injected into the system prompt."""
    if not profile:
        return (
            "You have not met this person before. "
            "Greet them warmly and ask for their name."
        )

    name     = profile.get("name", "this person")
    relation = profile.get("relationship", "")
    prefs    = profile.get("preferences", "")
    meds     = profile.get("medication", "")
    emotion  = profile.get("last_emotion", "neutral")
    summaries = profile.get("conversation_summaries", [])

    history_text = ""
    if summaries:
        lines = [f"  - {s['summary']}" for s in summaries[-3:]]
        history_text = "Recent conversation history:\n" + "\n".join(lines)

    context = f"""
Current person: {name}
Relationship: {relation or 'not specified'}
Preferences: {prefs or 'none recorded yet'}
Medication schedule: {meds or 'none recorded'}
Last detected mood: {emotion}
{history_text}
"""
    return context.strip()


# ─────────────────────────────────────────────────────────────────────────────
#  Speech-to-Text — Google Cloud STT (streaming)
#  Replaces: speech_recognition.recognize_google()
# ─────────────────────────────────────────────────────────────────────────────

def speech_to_text_stream() -> str | None:
    """
    Capture audio from USB microphone and transcribe with Google Cloud STT.
    If STT is unavailable, falls back to keyboard text input.
    Returns the transcribed string, or None on failure.
    """
    # ── Fallback: keyboard input when Google STT is not configured ──
    if _stt_client is None:
        try:
            user_input = input("You> ").strip()
            if user_input:
                log.info(f"Typed: {user_input}")
                return user_input
            return None
        except EOFError:
            return None

    # ── Normal: Google Cloud STT streaming ──
    import pyaudio

    RATE        = 16000
    CHUNK       = int(RATE / 10)  # 100ms chunks
    MAX_SILENCE = 2.0             # Stop listening after 2s of silence

    stt_config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=RATE,
        language_code="en-GB",
        enable_automatic_punctuation=True,
    )
    streaming_config = speech.StreamingRecognitionConfig(
        config=stt_config,
        interim_results=False,
        single_utterance=True,   # Stop after first complete utterance
    )

    audio_queue: queue.Queue = queue.Queue()
    stop_event = threading.Event()

    def mic_thread():
        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=RATE,
            input=True,
            input_device_index=config.MIC_DEVICE_INDEX,
            frames_per_buffer=CHUNK,
        )
        log.info("Listening...")
        while not stop_event.is_set():
            data = stream.read(CHUNK, exception_on_overflow=False)
            audio_queue.put(data)
        stream.stop_stream()
        stream.close()
        pa.terminate()

    def audio_generator():
        while True:
            chunk = audio_queue.get()
            if chunk is None:
                return
            yield speech.StreamingRecognizeRequest(audio_content=chunk)

    thread = threading.Thread(target=mic_thread, daemon=True)
    thread.start()

    try:
        responses = _stt_client.streaming_recognize(
            config=streaming_config,
            requests=audio_generator()
        )
        for response in responses:
            for result in response.results:
                if result.is_final:
                    transcript = result.alternatives[0].transcript.strip()
                    log.info(f"Heard: {transcript}")
                    stop_event.set()
                    audio_queue.put(None)
                    return transcript
    except Exception as e:
        log.error(f"STT error: {e}")
    finally:
        stop_event.set()
        audio_queue.put(None)

    return None


# ─────────────────────────────────────────────────────────────────────────────
#  LLM — GPT-4o with DynamoDB profile context
#  Replaces: Gemini 1.5-flash call in Nova scripts
# ─────────────────────────────────────────────────────────────────────────────

def get_llm_response(
    user_input: str,
    profile: dict,
    conversation_history: list[dict],
    emotion_context: str = "neutral",
) -> str:
    """
    Send the user's message to GPT-4o with their DynamoDB profile as context.
    Returns the AI response string.
    """
    profile_context = build_profile_context(profile)

    system_prompt = ARCA_BASE_PROMPT.format(
        profile_context=f"Person profile:\n{profile_context}\n"
                        f"Current detected emotion: {emotion_context}"
    )

    # Build messages list: system + last few turns + new user message
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(conversation_history[-6:])   # Keep last 3 exchanges
    messages.append({"role": "user", "content": user_input})

    try:
        response = _openai_client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=messages,
            max_tokens=120,       # Short — this is spoken aloud
            temperature=0.7,
        )
        reply = response.choices[0].message.content.strip()
        log.info(f"GPT-4o: {reply}")
        return reply
    except Exception as e:
        log.error(f"LLM error: {e}")
        return "I'm sorry, I had a little trouble there. Could you say that again?"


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
#  Called at end of each conversation to save a short summary to DynamoDB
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
#  Voice Daemon — main loop
#  Called as a thread from arca_main.py
#  Shares: current_user_id (set by face recognition daemon when face matched)
#          current_emotion  (set by emotion detection daemon)
# ─────────────────────────────────────────────────────────────────────────────

class VoiceDaemon:
    """
    Runs the full STT → LLM → TTS pipeline in a loop.
    Other daemons set self.current_user_id and self.current_emotion.
    """

    def __init__(self):
        self.current_user_id: str        = "unknown"
        self.current_emotion: str        = "neutral"
        self.running: bool               = True
        self._profile: dict              = {}
        self._conversation_history: list = []
        self._last_user_id: str          = ""

    def _reload_profile_if_needed(self):
        """Reload DynamoDB profile when the recognised person changes."""
        if self.current_user_id != self._last_user_id:
            log.info(f"Person changed → loading profile for: {self.current_user_id}")
            self._profile = load_profile(self.current_user_id)
            self._conversation_history = []
            self._last_user_id = self.current_user_id

            # Greet the person when first recognised
            name = self._profile.get("name", "")
            greeting = f"Hello{', ' + name if name else ''}! How are you today?"
            text_to_speech(greeting)

    def _end_conversation(self):
        """Save conversation summary to DynamoDB."""
        if self._conversation_history and self.current_user_id != "unknown":
            summary = summarise_conversation(self._conversation_history)
            if summary:
                save_conversation_summary(self.current_user_id, summary)
        self._conversation_history = []

    def run(self):
        """Main voice loop — runs forever until self.running = False."""
        log.info("Voice daemon started")
        text_to_speech("ARCA is ready.")

        silence_count = 0
        MAX_SILENCE   = 5   # End conversation after 5 consecutive silent turns

        while self.running:
            try:
                self._reload_profile_if_needed()

                # Listen
                user_input = speech_to_text_stream()

                if not user_input:
                    silence_count += 1
                    if silence_count >= MAX_SILENCE:
                        self._end_conversation()
                        silence_count = 0
                    continue

                silence_count = 0

                # Check for sleep/shutdown command
                if any(w in user_input.lower() for w in ["goodbye", "sleep", "shut down"]):
                    text_to_speech("Goodbye! Take care.")
                    self._end_conversation()
                    continue

                # Get LLM response
                reply = get_llm_response(
                    user_input=user_input,
                    profile=self._profile,
                    conversation_history=self._conversation_history,
                    emotion_context=self.current_emotion,
                )

                # Update conversation history
                self._conversation_history.append({"role": "user",      "content": user_input})
                self._conversation_history.append({"role": "assistant", "content": reply})

                # Speak reply
                text_to_speech(reply)

            except KeyboardInterrupt:
                log.info("Voice daemon stopping...")
                self._end_conversation()
                self.running = False
            except Exception as e:
                log.error(f"Voice daemon error: {e}")
                time.sleep(1)


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone run (for testing Phase 1 independently)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    daemon = VoiceDaemon()
    daemon.current_user_id = "test_user"   # In production, set by face recognition
    daemon.run()
