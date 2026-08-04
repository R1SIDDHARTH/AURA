#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  arca/setup_dynamodb.py
#
#  One-time setup: creates the DynamoDB tables ARCA's memory layer needs.
#  Safe to re-run — existing tables are detected and skipped.
#
#  Tables:
#    profiles       PK user_id (S)                      — one item per person
#    conversations  PK user_id (S) + SK timestamp (S)   — full turn history
#    reminders      PK user_id (S) + SK reminder_id (S) — reminders
#
#  Usage:
#    python setup_dynamodb.py            # create tables
#    python setup_dynamodb.py --delete   # tear them down again
#
#  Requires AWS credentials in the environment (see .env) with permission to
#  create/delete DynamoDB tables in your region.
# ─────────────────────────────────────────────────────────────────────────────

import sys

import boto3
from botocore.exceptions import ClientError

import config

# Each table: (name, key schema, attribute definitions)
TABLES = [
    {
        "name": config.TABLE_PROFILES,
        "KeySchema": [
            {"AttributeName": "user_id", "KeyType": "HASH"},
        ],
        "AttributeDefinitions": [
            {"AttributeName": "user_id", "AttributeType": "S"},
        ],
    },
    {
        "name": config.TABLE_CONVERSATIONS,
        "KeySchema": [
            {"AttributeName": "user_id", "KeyType": "HASH"},
            {"AttributeName": "timestamp", "KeyType": "RANGE"},
        ],
        "AttributeDefinitions": [
            {"AttributeName": "user_id", "AttributeType": "S"},
            {"AttributeName": "timestamp", "AttributeType": "S"},
        ],
    },
    {
        "name": config.TABLE_REMINDERS,
        "KeySchema": [
            {"AttributeName": "user_id", "KeyType": "HASH"},
            {"AttributeName": "reminder_id", "KeyType": "RANGE"},
        ],
        "AttributeDefinitions": [
            {"AttributeName": "user_id", "AttributeType": "S"},
            {"AttributeName": "reminder_id", "AttributeType": "S"},
        ],
    },
    {
        # Rekognition FaceId -> user_id pointer, written by face_identity.py
        "name": config.DYNAMO_FACES_TABLE,
        "KeySchema": [
            {"AttributeName": "face_id", "KeyType": "HASH"},
        ],
        "AttributeDefinitions": [
            {"AttributeName": "face_id", "AttributeType": "S"},
        ],
    },
]


def _client():
    return boto3.client("dynamodb", region_name=config.AWS_REGION)


def _exists(client, name: str) -> bool:
    try:
        client.describe_table(TableName=name)
        return True
    except client.exceptions.ResourceNotFoundException:
        return False


def create_tables():
    client = _client()
    for spec in TABLES:
        name = spec["name"]
        if _exists(client, name):
            print(f"  ✓ Table already exists: {name}")
            continue
        try:
            client.create_table(
                TableName=name,
                KeySchema=spec["KeySchema"],
                AttributeDefinitions=spec["AttributeDefinitions"],
                BillingMode="PAY_PER_REQUEST",   # on-demand — no capacity to manage
            )
            print(f"  → Creating table: {name} ...")
            client.get_waiter("table_exists").wait(TableName=name)
            print(f"  ✓ Created: {name}")
        except ClientError as e:
            print(f"  ✗ Failed to create {name}: {e}")


def delete_tables():
    client = _client()
    for spec in TABLES:
        name = spec["name"]
        if not _exists(client, name):
            print(f"  ✓ Already absent: {name}")
            continue
        client.delete_table(TableName=name)
        print(f"  → Deleting table: {name} ...")
        client.get_waiter("table_not_exists").wait(TableName=name)
        print(f"  ✓ Deleted: {name}")


if __name__ == "__main__":
    if "--delete" in sys.argv:
        print(f"Deleting ARCA tables in region {config.AWS_REGION}:")
        delete_tables()
    else:
        print(f"Setting up ARCA tables in region {config.AWS_REGION}:")
        create_tables()
    print("Done.")
