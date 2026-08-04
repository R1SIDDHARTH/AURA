# ─────────────────────────────────────────────────────────────────────────────
#  arca/config.py
#  Single source of truth for all ARCA configuration.
#  Every daemon imports from here — no hardcoded values anywhere else.
# ─────────────────────────────────────────────────────────────────────────────

import os
import logging
from dotenv import load_dotenv

# Project root = parent of this file's directory (common/), regardless of
# which directory a daemon is launched from.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

_log = logging.getLogger("arca.config")


def _optional(key: str, default: str = "") -> str:
    """Load an optional env variable — return default and warn if missing."""
    value = os.getenv(key, default)
    if not value:
        _log.warning(f"Optional env variable not set: {key} (using default)")
    return value


def _require(key: str) -> str:
    """Load a required env variable — crash loudly if missing."""
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"[ARCA Config] Missing required environment variable: {key}\n"
            f"  → Copy .env.example to .env and fill in your values."
        )
    return value


def _resolve_path(value: str) -> str:
    """Resolve a possibly-relative .env path against the project root."""
    if not value:
        return value
    return value if os.path.isabs(value) else os.path.join(PROJECT_ROOT, value)


# ── OpenAI ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY = _require("OPENAI_API_KEY")
OPENAI_MODEL   = "gpt-4o"

# ── AWS ───────────────────────────────────────────────────────────────────────
AWS_REGION     = os.getenv("AWS_DEFAULT_REGION", "eu-west-2")
SNS_TOPIC_ARN  = _optional("SNS_ALERT_TOPIC_ARN")

# ── DynamoDB Table Names ──────────────────────────────────────────────────────
TABLE_PROFILES       = os.getenv("DYNAMO_PROFILES_TABLE",      "arca_profiles")
TABLE_CONVERSATIONS  = os.getenv("DYNAMO_CONVERSATIONS_TABLE", "arca_conversations")
TABLE_EMOTIONS       = os.getenv("DYNAMO_EMOTIONS_TABLE",      "arca_emotion_logs")
TABLE_REMINDERS      = os.getenv("DYNAMO_REMINDERS_TABLE",     "arca_medication_reminders")
TABLE_EVENTS         = os.getenv("DYNAMO_EVENTS_TABLE",        "arca_event_logs")

# ── AWS IoT Core ─────────────────────────────────────────────────────────────
IOT_ENDPOINT  = _optional("IOT_ENDPOINT")
IOT_CERT_PATH = _resolve_path(_optional("IOT_CERT_PATH"))
IOT_KEY_PATH  = _resolve_path(_optional("IOT_KEY_PATH"))
IOT_CA_PATH   = _resolve_path(_optional("IOT_CA_PATH"))
IOT_DEVICE_ID = os.getenv("IOT_DEVICE_ID", "arca-pi-001")

# MQTT topic structure
TOPIC_EVENTS   = f"arca/{IOT_DEVICE_ID}/events"    # Pi → Cloud
TOPIC_COMMANDS = f"arca/{IOT_DEVICE_ID}/commands"  # Cloud → Pi

# ── Hardware ──────────────────────────────────────────────────────────────────
WEBCAM_INDEX             = int(os.getenv("WEBCAM_INDEX", "0"))
MIC_DEVICE_INDEX         = int(os.getenv("MIC_DEVICE_INDEX", "1"))
OBSTACLE_THRESHOLD_CM    = int(os.getenv("OBSTACLE_THRESHOLD_CM", "30"))

# ── Face Recognition (legacy local dlib matching, unused by the cloud daemon) ─
FACE_MATCH_THRESHOLD     = 0.6   # Euclidean distance — below = match
FACE_CHECK_INTERVAL_S    = 2.0   # How often to run recognition on a new frame

# ── Cloud Face Recognition (AWS Rekognition) ─────────────────────────────────
REKOGNITION_COLLECTION_ID    = os.getenv("REKOGNITION_COLLECTION_ID", "arca-family-faces")
ARCA_FACES_BUCKET            = _optional("ARCA_FACES_BUCKET")            # must be globally unique
DYNAMO_FACES_TABLE           = os.getenv("DYNAMO_FACES_TABLE", "arca_faces")
# Rekognition similarity score (0-100), distinct from the legacy FACE_MATCH_THRESHOLD above.
REKOGNITION_MATCH_THRESHOLD  = float(os.getenv("REKOGNITION_MATCH_THRESHOLD", "90"))

# ── Emotion Detection ────────────────────────────────────────────────────────
EMOTION_CHECK_INTERVAL_S       = 30    # Run emotion detection every 30 seconds
EMOTION_PERSIST_COUNT          = 6     # 6 readings × 30s = 30 minutes sustained
EMOTION_CONFIDENCE_THRESHOLD   = 0.70  # Minimum softmax confidence to count

# ── Fall Detection ───────────────────────────────────────────────────────────
FALL_ACCEL_THRESHOLD_G   = 2.5   # MPU-6050 g-force threshold
FALL_VERBAL_WAIT_S       = 30    # Seconds to wait for verbal response

# ── Voice Conversation ────────────────────────────────────────────────────────
TTS_VOICE_ID             = "Amy"          # AWS Polly voice
TTS_LANGUAGE_CODE        = "en-GB"
TTS_ENGINE               = "neural"
CONVERSATION_HISTORY_N   = 5              # Last N conversation summaries to load

# ── Wake Word (openWakeWord) ──────────────────────────────────────────────────
# Stock pretrained keyword used as Aura's trigger phrase until a custom-trained
# "Aura" model is available (openWakeWord ships no such model out of the box).
WAKE_WORD_MODEL           = os.getenv("WAKE_WORD_MODEL", "hey_jarvis")
WAKE_WORD_THRESHOLD       = float(os.getenv("WAKE_WORD_THRESHOLD", "0.5"))

# ── Conversation lifecycle ────────────────────────────────────────────────────
# How long (seconds) with no speech before an active conversation ends and
# Aura drops back to wake-word-only listening (camera off).
CONVERSATION_IDLE_TIMEOUT_S = 30
GOODBYE_PHRASES = ["goodbye", "bye", "see you later", "sleep", "shut down"]

# ── Polly output format ───────────────────────────────────────────────────────
POLLY_OUTPUT_FORMAT      = "mp3"

# ── GPIO Pin Mapping (BCM numbering) ─────────────────────────────────────────
# DC Motors (L298N)
MOTOR_IN1  = 17
MOTOR_IN2  = 18
MOTOR_IN3  = 27
MOTOR_IN4  = 22
MOTOR_ENA  = 25  # PWM enable A
MOTOR_ENB  = 24  # PWM enable B

# Servos (SG90 pan-tilt)
SERVO_PAN  = 12  # GPIO 12 — horizontal
SERVO_TILT = 13  # GPIO 13 — vertical

# Ultrasonic (HC-SR04)
ULTRASONIC_TRIG = 23
ULTRASONIC_ECHO = 24

# IMU (MPU-6050 via I2C)
MPU6050_I2C_ADDRESS = 0x68
