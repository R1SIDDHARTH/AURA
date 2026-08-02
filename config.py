# ─────────────────────────────────────────────────────────────────────────────
#  arca/config.py
#  Single source of truth for all ARCA configuration.
#  Every daemon imports from here — no hardcoded values anywhere else.
# ─────────────────────────────────────────────────────────────────────────────

import os
import logging
from dotenv import load_dotenv

load_dotenv()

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


# ── Google Cloud STT ──────────────────────────────────────────────────────────
GOOGLE_CREDENTIALS_PATH = _optional("GOOGLE_APPLICATION_CREDENTIALS")
GOOGLE_STT_AVAILABLE = False
if GOOGLE_CREDENTIALS_PATH and os.path.isfile(GOOGLE_CREDENTIALS_PATH):
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GOOGLE_CREDENTIALS_PATH
    GOOGLE_STT_AVAILABLE = True
else:
    _log.warning(
        "Google Cloud STT credentials not found — STT will be disabled.\n"
        "  To enable: place your service-account JSON at the path in .env"
    )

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
IOT_CERT_PATH = _optional("IOT_CERT_PATH")
IOT_KEY_PATH  = _optional("IOT_KEY_PATH")
IOT_CA_PATH   = _optional("IOT_CA_PATH")
IOT_DEVICE_ID = os.getenv("IOT_DEVICE_ID", "arca-pi-001")

# MQTT topic structure
TOPIC_EVENTS   = f"arca/{IOT_DEVICE_ID}/events"    # Pi → Cloud
TOPIC_COMMANDS = f"arca/{IOT_DEVICE_ID}/commands"  # Cloud → Pi

# ── Hardware ──────────────────────────────────────────────────────────────────
WEBCAM_INDEX             = int(os.getenv("WEBCAM_INDEX", "0"))
MIC_DEVICE_INDEX         = int(os.getenv("MIC_DEVICE_INDEX", "1"))
OBSTACLE_THRESHOLD_CM    = int(os.getenv("OBSTACLE_THRESHOLD_CM", "30"))

# ── Face Recognition ─────────────────────────────────────────────────────────
FACE_MATCH_THRESHOLD     = 0.6   # Euclidean distance — below = match
FACE_CHECK_INTERVAL_S    = 2.0   # How often to run recognition on a new frame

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
