# ARCA — Chatbot with AWS Cloud Memory

A chatbot (text + voice) that remembers you across sessions using AWS DynamoDB
as a persistent memory layer, plus GPT-4o for conversation.

## Stack

- **LLM**: OpenAI GPT-4o
- **Memory**: AWS DynamoDB (profile, preferences, reminders, conversation summaries)
- **Voice**: Google Cloud STT + AWS Polly TTS (optional — falls back to text if not configured)

## Files

| File | Purpose |
|---|---|
| `config.py` | Loads all settings from `.env` |
| `memory.py` | DynamoDB memory layer |
| `assistant.py` | Text-only chat (no hardware needed) |
| `voice_daemon.py` | Full voice pipeline (mic → STT → LLM → TTS) |
| `setup_dynamodb.py` | Creates the required DynamoDB tables |
| `test_setup.py` | Checks your environment is configured correctly |

## Setup

```bash
git clone https://github.com/R1SIDDHARTH/chatbot-AWS-cloud-memory.git
cd chatbot-AWS-cloud-memory
pip install -r requirements.txt
cp .env.example .env      # fill in your OpenAI + AWS keys
python setup_dynamodb.py  # one-time: create DynamoDB tables
python test_setup.py      # verify everything is connected
python assistant.py       # run the chatbot
```

## Notes

- Also designed to run on a Raspberry Pi 5 (64-bit) as a physical companion robot — GPIO/motor/sensor config is scaffolded in `config.py` for that future use, but not required to run the chatbot.
- `.env` and `keys/` are gitignored — never commit real credentials.
