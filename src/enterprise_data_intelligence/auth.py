"""API-key authentication. Keys are stored only as SHA-256 hashes, never in plain text."""

import argparse
import hashlib
import json
import os
import secrets
from dataclasses import dataclass

DEPARTMENTS = frozenset({"Finance", "HR", "IT"})


@dataclass(frozen=True)
class User:
    name: str
    departments: frozenset[str]


def hash_key(key: str) -> str:
    # Plain SHA-256 is fine for long random keys; human passwords need bcrypt/argon2.
    return hashlib.sha256(key.encode()).hexdigest()


def load_users(raw: str | None = None) -> dict[str, User]:
    """Parse EDI_API_KEYS: {"<sha256 of key>": {"name": ..., "departments": [...]}}."""
    if raw is None:
        raw = os.getenv("EDI_API_KEYS") or "{}"  # unset or empty means no users
    users = {}
    for digest, entry in json.loads(raw).items():
        departments = frozenset(entry["departments"])
        if unknown := departments - DEPARTMENTS:
            raise ValueError(f"unknown departments for {entry['name']}: {unknown}")
        users[digest] = User(entry["name"], departments)
    return users


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an EDI API key")
    parser.add_argument("name")
    parser.add_argument("departments", nargs="+", choices=sorted(DEPARTMENTS))
    args = parser.parse_args()
    key = secrets.token_urlsafe(32)  # 256 random bits from the OS
    entry = {hash_key(key): {"name": args.name, "departments": args.departments}}
    print(f"API key for {args.name} (shown once, give it to the user): {key}")
    print(f"Add to EDI_API_KEYS: {json.dumps(entry)}")


if __name__ == "__main__":
    main()
