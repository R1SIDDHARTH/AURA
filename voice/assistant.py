#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  arca/assistant.py
#
#  ARCA text assistant — demonstrates the cloud memory layer end-to-end.
#
#  What it shows:
#    1. Loads the person's memory from DynamoDB (name, preferences, reminders,
#       recent conversation summaries) and injects it into the system prompt so
#       every reply is personalised.
#    2. Answers general-knowledge questions with GPT-4o ("Who is Elon Musk?").
#    3. Uses OpenAI tool calling for things the model genuinely cannot know or
#       must persist:
#          • get_current_time   — the real clock (the LLM has no clock)
#          • add_reminder       — save a reminder to DynamoDB
#          • list_reminders     — read reminders back
#          • remember_fact      — save the person's name or a preference
#    4. Persists the conversation and a rolling summary back to the cloud.
#
#  This keeps the ARCA care-robot persona. Run it as a plain terminal chat:
#      python assistant.py               # user_id defaults to "test_user"
#      python assistant.py alice         # specify a user_id
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import config
from memory import Memory

logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
log = logging.getLogger("arca.assistant")

_client = OpenAI(api_key=config.OPENAI_API_KEY)
_mem = Memory()

try:
    import speech_recognition as sr
    _SR_AVAILABLE = True
except ImportError:
    _SR_AVAILABLE = False


def listen() -> str | None:
    """Capture one utterance from the default microphone via Google's free
    Web Speech API and return the transcript, or None if nothing was heard."""
    if not _SR_AVAILABLE:
        print("ARCA> Voice input needs 'pip install SpeechRecognition PyAudio'.")
        return None
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            print("You (listening)> ", end="", flush=True)
            audio = recognizer.listen(source, timeout=6, phrase_time_limit=15)
    except sr.WaitTimeoutError:
        print("(no speech detected)")
        return None
    except OSError as e:
        print(f"(microphone error: {e})")
        return None

    try:
        text = recognizer.recognize_google(audio)
        print(text)
        return text
    except sr.UnknownValueError:
        print("(could not understand audio)")
        return None
    except sr.RequestError as e:
        print(f"(speech recognition service error: {e})")
        return None

# Default timezone for "what time is it" — matches the en-GB Polly voice.
LOCAL_TZ = ZoneInfo("Europe/London")


# ─────────────────────────────────────────────────────────────────────────────
#  Persona
# ─────────────────────────────────────────────────────────────────────────────

ARCA_BASE_PROMPT = """\
You are ARCA — a warm, caring companion chatting with someone who knows you
personally, not a generic assistant.

How you actually talk:
- Like a real person texting/chatting, not a script. Use contractions
  ("I'm", "that's", "don't"), casual warmth, natural rhythm.
- Vary your reply length with the moment. A quick, punchy reaction is fine
  when that's all a moment calls for — "Aww, that's sweet." / "Wait, really?"
  And when something deserves more, give it more: a few warm, flowing
  sentences instead of a clipped one-liner. Don't lock into the same length
  every single turn — that's what makes you sound scripted.
- Keep the conversation flowing: react to what they just said before you
  answer, and toss in a follow-up question sometimes instead of just
  answering and stopping dead.
- Never mention that you are an AI or that you have a memory system
- Never say you cannot remember something — you always remember

Your rules:
- Address the person by their first name when you know it
- If they mention family, reference them by name if known
- If they seem sad or worried, respond gently before answering their question
- No bullet points or lists — write the way you'd actually talk
- You can still answer general-knowledge questions (history, science, people,
  places) clearly when asked
- When the person asks the time/date, or asks you to remember something or set a
  reminder, use the tools available to you rather than guessing

What you know about the person you are speaking with:
{context}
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
                        "description": "Optional ISO-8601 due time, e.g. "
                                       "2026-08-02T09:00:00. Omit if not given.",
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
                    "kind": {
                        "type": "string",
                        "enum": ["name", "preference"],
                    },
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
]


def _dispatch_tool(user_id: str, name: str, args: dict) -> str:
    """Execute a tool call and return a short string result for the model."""
    if name == "get_current_time":
        now = datetime.now(LOCAL_TZ)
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

    return f"Unknown tool: {name}"


# ─────────────────────────────────────────────────────────────────────────────
#  Core reply function
# ─────────────────────────────────────────────────────────────────────────────

def respond(user_id: str, user_input: str, history: list[dict]) -> str:
    """
    Produce ARCA's reply to one user message. Handles the tool-calling loop:
    the model may call tools (time, reminders, memory) before giving its final
    spoken answer. `history` is the in-session message list (mutated in place).
    """
    context = _mem.build_context(user_id)
    system_prompt = ARCA_BASE_PROMPT.format(context=context)

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-6:])                       # last 3 exchanges
    messages.append({"role": "user", "content": user_input})

    # Tool-calling loop — allow a few rounds in case the model chains tools.
    for _ in range(4):
        try:
            resp = _client.chat.completions.create(
                model=config.OPENAI_MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=200,
                temperature=0.85,
            )
        except Exception as e:
            log.error(f"LLM error: {e}")
            return "I'm sorry, I had a little trouble there. Could you say that again?"

        msg = resp.choices[0].message

        if not msg.tool_calls:
            return (msg.content or "").strip()

        # Append the assistant's tool-call turn, then each tool result.
        messages.append(msg)
        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = _dispatch_tool(user_id, call.function.name, args)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })

    # Fell out of the loop without a final message — ask for a final answer.
    resp = _client.chat.completions.create(
        model=config.OPENAI_MODEL, messages=messages, max_tokens=200,
    )
    return (resp.choices[0].message.content or "").strip()


def summarise(history: list[dict]) -> str:
    """One-sentence summary of the session, saved to the rolling profile memory."""
    if not history:
        return ""
    try:
        text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history)
        resp = _client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "Summarise this conversation in one "
                 "sentence: topics discussed and how the person seemed."},
                {"role": "user", "content": text},
            ],
            max_tokens=60,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        log.error(f"summarise error: {e}")
        return ""


# ─────────────────────────────────────────────────────────────────────────────
#  Terminal chat loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    user_id = sys.argv[1] if len(sys.argv) > 1 else "test_user"

    profile = _mem.get_profile(user_id)
    name = profile.get("name", "")
    print(f"\nARCA> Hello{', ' + name if name else ''}! How are you today?")
    print("      (type 'goodbye' to end, 'voice' to switch to mic input, 'text' to switch back)\n")

    history: list[dict] = []
    use_voice = False
    try:
        while True:
            if use_voice:
                user_input = (listen() or "").strip()
            else:
                user_input = input("You> ").strip()

            if not user_input:
                continue

            lowered = user_input.lower()
            if lowered in {"goodbye", "bye", "sleep", "quit", "exit"}:
                print("ARCA> Goodbye! Take care.")
                break
            if lowered == "voice":
                use_voice = True
                print("ARCA> Switched to voice input. Say something after the prompt.\n")
                continue
            if lowered == "text":
                use_voice = False
                print("ARCA> Switched to typed input.\n")
                continue

            reply = respond(user_id, user_input, history)
            print(f"ARCA> {reply}\n")

            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": reply})
            _mem.log_turn(user_id, "user", user_input)
            _mem.log_turn(user_id, "assistant", reply)
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        summary = summarise(history)
        if summary:
            _mem.add_conversation_summary(user_id, summary)
            print(f"\n[memory] Saved session summary: {summary}")


if __name__ == "__main__":
    main()
