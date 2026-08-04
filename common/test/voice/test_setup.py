#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  arca/test_setup.py
#  Run this FIRST on your Pi 5 to confirm everything is connected correctly.
#  Usage:  python3 test_setup.py
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os

# This file lives at common/test/voice/test_setup.py — config.py, memory.py,
# and .env live two levels up in common/.
_COMMON_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _COMMON_DIR)

PASS = "[PASS]"
FAIL = "[FAIL]"
SKIP = "[SKIP]"

print("\n" + "=" * 55)
print("  ARCA — Phase 0 Setup Test")
print("=" * 55 + "\n")


# ─── 1. Check .env file exists ───────────────────────────────────────────────
print("1. Checking .env file...")
_env_path = os.path.join(_COMMON_DIR, ".env")
if os.path.exists(_env_path):
    print(f"   {PASS} .env file found ({_env_path})")
else:
    print(f"   {FAIL} .env file NOT found at {_env_path}")
    print("        → Copy common/.env.example to common/.env and fill in your keys")
    sys.exit(1)


# ─── 2. Load config ──────────────────────────────────────────────────────────
print("\n2. Loading config...")
try:
    import config
    print(f"   {PASS} config.py loaded successfully")
except EnvironmentError as e:
    print(f"   {FAIL} {e}")
    sys.exit(1)
except Exception as e:
    print(f"   {FAIL} Unexpected error: {e}")
    sys.exit(1)


# ─── 3. Test webcam ──────────────────────────────────────────────────────────
print("\n3. Testing USB webcam...")
try:
    import cv2
    cap = cv2.VideoCapture(config.WEBCAM_INDEX)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"   {PASS} Webcam working — frame size: {w}x{h}")
        else:
            print(f"   {FAIL} Webcam opened but could not read frame")
    else:
        print(f"   {FAIL} Could not open webcam at index {config.WEBCAM_INDEX}")
        print(f"        → Try changing WEBCAM_INDEX in .env (try 0, 1, 2)")
    cap.release()
except ImportError:
    print(f"   {FAIL} OpenCV not installed — run: pip install opencv-python --break-system-packages")


# ─── 4. Test microphone ──────────────────────────────────────────────────────
print("\n4. Testing microphone...")
try:
    import speech_recognition as sr
    r = sr.Recognizer()
    mics = sr.Microphone.list_microphone_names()
    if mics:
        print(f"   {PASS} Found {len(mics)} microphone(s):")
        for i, name in enumerate(mics):
            marker = " ← selected" if i == config.MIC_DEVICE_INDEX else ""
            print(f"        [{i}] {name}{marker}")
    else:
        print(f"   {FAIL} No microphones found")
except ImportError:
    print(f"   {SKIP} speech_recognition not installed")


# ─── 5. Test AWS credentials ─────────────────────────────────────────────────
print("\n5. Testing AWS connection (DynamoDB)...")
try:
    import boto3
    from botocore.exceptions import NoCredentialsError, ClientError
    client = boto3.client("dynamodb", region_name=config.AWS_REGION)
    tables = client.list_tables()["TableNames"]
    print(f"   {PASS} AWS connected — region: {config.AWS_REGION}")

    expected = [
        config.TABLE_PROFILES,
        config.TABLE_CONVERSATIONS,
        config.TABLE_EMOTIONS,
        config.TABLE_REMINDERS,
        config.TABLE_EVENTS,
    ]
    for table in expected:
        if table in tables:
            print(f"        {PASS} Table exists: {table}")
        else:
            print(f"        [MISSING] Table not yet created: {table}")
            print(f"                  → Will be created in Phase 4 (Step 4.1)")

except NoCredentialsError:
    print(f"   {FAIL} AWS credentials not found")
    print(f"        → Check AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env")
except ClientError as e:
    print(f"   {FAIL} AWS error: {e.response['Error']['Message']}")
except ImportError:
    print(f"   {FAIL} boto3 not installed — run: pip install boto3 --break-system-packages")


# ─── 6. Test OpenAI key ──────────────────────────────────────────────────────
print("\n6. Testing OpenAI API key...")
try:
    from openai import OpenAI
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    models = client.models.list()
    has_gpt4o = any("gpt-4o" in m.id for m in models.data)
    if has_gpt4o:
        print(f"   {PASS} OpenAI key valid — gpt-4o available")
    else:
        print(f"   {PASS} OpenAI key valid (gpt-4o not listed — check your plan)")
except Exception as e:
    print(f"   {FAIL} OpenAI error: {e}")
    print(f"        → Check OPENAI_API_KEY in .env")


# ─── 7. Test GPIO (Pi only) ──────────────────────────────────────────────────
print("\n7. Testing RPi.GPIO...")
try:
    import RPi.GPIO as GPIO
    GPIO.setmode(GPIO.BCM)
    GPIO.cleanup()
    print(f"   {PASS} RPi.GPIO available")
except ImportError:
    print(f"   {SKIP} RPi.GPIO not available (running on non-Pi hardware — OK for dev)")
except RuntimeError as e:
    print(f"   {FAIL} GPIO error: {e}")


# ─── Summary ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  Setup test complete.")
print("  Fix any [FAIL] items above before moving to Phase 1.")
print("=" * 55 + "\n")
