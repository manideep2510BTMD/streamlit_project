import hashlib
import hmac
import json
import re
import secrets
from pathlib import Path

USERS_FILE = Path(__file__).parent / "data" / "users.json"


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000
    ).hex()


def load_users() -> dict:
    if not USERS_FILE.exists():
        USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        USERS_FILE.write_text("{}", encoding="utf-8")
        return {}
    try:
        data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_users(users: dict) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


def register_user(username: str, password: str, confirm: str, role: str = "Analyst") -> tuple[bool, str]:
    clean_user = (username or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", clean_user):
        return False, "Username must be 3-32 characters (letters, numbers, _, ., -)."
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters."
    if password != confirm:
        return False, "Passwords do not match."
    users = load_users()
    if clean_user in users:
        return False, "Username is already registered."
    salt = secrets.token_hex(16)
    users[clean_user] = {
        "salt": salt,
        "password_hash": _hash_password(password, salt),
        "role": role,
    }
    save_users(users)
    return True, "Account created. You can now sign in."


def authenticate(username: str, password: str) -> tuple[bool, str, str]:
    clean_user = (username or "").strip().lower()
    if not clean_user or not password:
        return False, "Enter both username and password.", ""
    users = load_users()
    record = users.get(clean_user)
    if not record:
        return False, "Invalid username or password.", ""
    actual = _hash_password(password, record["salt"])
    if hmac.compare_digest(record["password_hash"], actual):
        return True, "", record.get("role", "Analyst")
    return False, "Invalid username or password.", ""
