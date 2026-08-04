# ─────────────────────────────────────────────────────────────────────────────
#  arca/face_identity.py
#
#  Cloud face recognition layer for ARCA, built on Amazon Rekognition
#  Collections.
#
#  Responsibilities:
#    - Match a captured face against known people (SearchFacesByImage)
#    - Register a brand-new face (IndexFaces + S3 upload)
#    - Resolve a Rekognition FaceId -> ARCA user_id via DynamoDB
#
#  This module deliberately does NOT touch conversation logic, tool calling,
#  or TTS/STT. It hands a resolved user_id off to face_recognition_daemon.py,
#  which drives memory.py (profiles) and voice_daemon.py (conversation).
#
#  AWS resources this module depends on:
#    - DynamoDB table  config.DYNAMO_FACES_TABLE   (face_id -> user_id)
#    - S3 bucket       config.ARCA_FACES_BUCKET    (raw captured face images)
#    - Rekognition collection  config.REKOGNITION_COLLECTION_ID
#
#  IAM permissions needed (in addition to the existing DynamoDB/Polly perms):
#    rekognition:CreateCollection
#    rekognition:IndexFaces
#    rekognition:SearchFacesByImage
#    s3:CreateBucket / s3:PutObject on the faces bucket
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import io
import logging
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import boto3
from botocore.exceptions import ClientError

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import config

log = logging.getLogger("arca.face_identity")

REGION = config.AWS_REGION
COLLECTION_ID = config.REKOGNITION_COLLECTION_ID
FACES_BUCKET = config.ARCA_FACES_BUCKET
FACES_TABLE = config.DYNAMO_FACES_TABLE

# Rekognition similarity threshold (0-100). 90+ is a solid default for a small
# family collection where false positives (greeting the wrong person) matter
# more than false negatives (asking a known person's name again).
FACE_MATCH_THRESHOLD = config.REKOGNITION_MATCH_THRESHOLD

_rekognition = boto3.client("rekognition", region_name=REGION)
_s3 = boto3.client("s3", region_name=REGION)
_dynamodb = boto3.resource("dynamodb", region_name=REGION)


@dataclass
class FaceMatchResult:
    matched: bool
    user_id: Optional[str] = None
    face_id: Optional[str] = None
    similarity: Optional[float] = None
    # True whenever Rekognition could detect *a* face in the frame at all,
    # even if it didn't match anyone. Lets the caller tell "empty frame" /
    # "bad angle" apart from "this is a genuinely new person" — only the
    # latter should trigger the enrolment flow.
    face_detected: bool = False


def ensure_collection() -> None:
    """Create the Rekognition collection if it doesn't already exist. Safe to call every startup."""
    try:
        _rekognition.create_collection(CollectionId=COLLECTION_ID)
        log.info("Created Rekognition collection '%s'", COLLECTION_ID)
    except _rekognition.exceptions.ResourceAlreadyExistsException:
        pass  # already set up, nothing to do
    except ClientError as e:
        log.error("Failed to create/verify Rekognition collection: %s", e)
        raise


def ensure_bucket() -> None:
    """Create the S3 faces bucket if configured and it doesn't already exist. Safe to call every startup."""
    if not FACES_BUCKET:
        log.warning("ARCA_FACES_BUCKET not set — captured face images will not be archived to S3.")
        return
    try:
        _s3.head_bucket(Bucket=FACES_BUCKET)
    except ClientError:
        try:
            kwargs = {"Bucket": FACES_BUCKET}
            if REGION != "us-east-1":
                kwargs["CreateBucketConfiguration"] = {"LocationConstraint": REGION}
            _s3.create_bucket(**kwargs)
            log.info("Created S3 bucket '%s'", FACES_BUCKET)
        except ClientError as e:
            log.warning("Could not create/verify S3 bucket '%s': %s", FACES_BUCKET, e)


def _faces_table():
    return _dynamodb.Table(FACES_TABLE)


def identify_face(image_bytes: bytes) -> FaceMatchResult:
    """
    Search the Rekognition collection for a match to the given image.
    Returns FaceMatchResult(matched=False, face_detected=False) if Rekognition
    can't detect a face at all (empty frame, bad angle, motion blur), or
    FaceMatchResult(matched=False, face_detected=True) if a face was detected
    but nobody in the collection was similar enough (a genuinely new person).
    """
    try:
        response = _rekognition.search_faces_by_image(
            CollectionId=COLLECTION_ID,
            Image={"Bytes": image_bytes},
            MaxFaces=1,
            FaceMatchThreshold=FACE_MATCH_THRESHOLD,
        )
    except _rekognition.exceptions.InvalidParameterException:
        # Thrown when Rekognition can't detect a face in the frame at all.
        return FaceMatchResult(matched=False, face_detected=False)
    except ClientError as e:
        log.error("Rekognition search_faces_by_image failed: %s", e)
        return FaceMatchResult(matched=False, face_detected=False)

    matches = response.get("FaceMatches", [])
    if not matches:
        return FaceMatchResult(matched=False, face_detected=True)

    best = matches[0]
    face_id = best["Face"]["FaceId"]
    similarity = best["Similarity"]

    try:
        item = _faces_table().get_item(Key={"face_id": face_id}).get("Item")
    except ClientError as e:
        log.error("DynamoDB lookup for face_id %s failed: %s", face_id, e)
        return FaceMatchResult(matched=False, face_detected=True)

    if not item:
        # Rekognition knows this face but our DynamoDB pointer is missing --
        # shouldn't normally happen, but fail safe into "unknown person" so
        # the assistant re-enrols rather than crashing.
        log.warning("FaceId %s has no %s record; treating as unknown", face_id, FACES_TABLE)
        return FaceMatchResult(matched=False, face_detected=True)

    return FaceMatchResult(
        matched=True,
        user_id=item["user_id"],
        face_id=face_id,
        similarity=similarity,
        face_detected=True,
    )


def register_new_face(image_bytes: bytes, user_id: str) -> str:
    """
    Index a new face into the Rekognition collection, upload the source image
    to S3 for audit/retraining purposes, and write the FaceId -> user_id
    pointer into DynamoDB.

    Call this only after the caller has already created the arca_profiles row
    for user_id (see memory.Memory.create_profile).

    Returns the new Rekognition FaceId.
    """
    s3_key = f"{user_id}/{uuid.uuid4().hex}.jpg"

    if FACES_BUCKET:
        try:
            _s3.upload_fileobj(io.BytesIO(image_bytes), FACES_BUCKET, s3_key)
        except ClientError as e:
            # Non-fatal: face registration can proceed without the S3 copy,
            # we just lose the audit trail / retraining source image.
            log.warning("S3 upload failed for %s: %s", s3_key, e)

    try:
        response = _rekognition.index_faces(
            CollectionId=COLLECTION_ID,
            Image={"Bytes": image_bytes},
            ExternalImageId=user_id,  # searchable tag, not used for lookup logic
            MaxFaces=1,
            QualityFilter="AUTO",
            DetectionAttributes=[],
        )
    except ClientError as e:
        log.error("Rekognition index_faces failed: %s", e)
        raise

    face_records = response.get("FaceRecords", [])
    if not face_records:
        raise RuntimeError(
            "Rekognition could not detect a usable face in the captured image "
            "(too blurry, too small, or bad angle). Ask the person to look at "
            "the camera and try again."
        )

    face_id = face_records[0]["Face"]["FaceId"]

    _faces_table().put_item(
        Item={
            "face_id": face_id,
            "user_id": user_id,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "s3_key": s3_key if FACES_BUCKET else "",
        }
    )

    log.info("Registered new face_id=%s for user_id=%s", face_id, user_id)
    return face_id


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(f"AWS region:            {REGION}")
    print(f"Rekognition collection: {COLLECTION_ID}")
    print(f"Faces S3 bucket:       {FACES_BUCKET or '(not set)'}")
    print(f"Faces DynamoDB table:  {FACES_TABLE}")
    try:
        ensure_collection()
        print("OK: Rekognition collection ready.")
    except Exception as e:
        print(f"FAILED: could not create/verify Rekognition collection: {e}")

    ensure_bucket()

    try:
        _faces_table().table_status
        print(f"OK: DynamoDB table '{FACES_TABLE}' reachable.")
    except ClientError as e:
        print(f"FAILED: could not reach DynamoDB table '{FACES_TABLE}': {e}")
