import hashlib
import hmac
import json
from typing import Any


def canonical_json(data: Any) -> str:
    """Deterministic JSON serialization matching canonical SHA-256 hashing across services."""
    return json.dumps(data, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def sha256_hex(payload: str | bytes) -> str:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    return hashlib.sha256(raw).hexdigest()


def compute_hmac_signature(
    secret: str,
    timestamp: int,
    method: str,
    path: str,
    body: bytes,
) -> str:
    body_hash = sha256_hex(body)
    canonical_payload = f"{timestamp}.{method.upper()}.{path}.{body_hash}"
    return hmac.new(
        secret.encode("utf-8"),
        canonical_payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_hmac_signature(
    secret: str,
    signature: str,
    timestamp: int,
    method: str,
    path: str,
    body: bytes,
) -> bool:
    expected = compute_hmac_signature(secret, timestamp, method, path, body)
    return hmac.compare_digest(expected, signature)
