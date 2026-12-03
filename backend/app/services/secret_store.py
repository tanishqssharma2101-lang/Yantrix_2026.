from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from cryptography.fernet import Fernet, InvalidToken


class EncryptedSecretStore:
    """Server-side Fernet-encrypted store for runtime AI provider configuration and API keys."""

    def __init__(self, backend_dir: Path, *, fallback_seed: Optional[str] = None) -> None:
        self.backend_dir = backend_dir
        self.key_file = backend_dir / ".univex_master.key"
        self.store_file = backend_dir / ".univex_secrets.enc"
        self.fallback_seed = (fallback_seed or "").strip() or None

    def _get_or_create_master_key(self) -> bytes:
        env_key = (os.getenv("UNIVEX_SECRET_KEY") or "").strip()
        if env_key:
            return env_key.encode("utf-8")

        if self.key_file.exists():
            return self.key_file.read_bytes().strip()

        if self.fallback_seed:
            digest = hashlib.sha256(f"univex-secret-v1:{self.fallback_seed}".encode("utf-8")).digest()
            return base64.urlsafe_b64encode(digest)

        key = Fernet.generate_key()
        self.key_file.write_bytes(key)
        try:
            os.chmod(self.key_file, 0o600)
        except OSError:
            pass
        return key

    def decrypt_bytes(self, raw_bytes: bytes) -> Dict[str, Any]:
        try:
            fernet = Fernet(self._get_or_create_master_key())
            decrypted = fernet.decrypt(raw_bytes)
            data = json.loads(decrypted.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except (InvalidToken, ValueError, OSError):
            return {}

    def encrypt_dict(self, data: Dict[str, Any]) -> bytes:
        fernet = Fernet(self._get_or_create_master_key())
        payload = json.dumps(data).encode("utf-8")
        return fernet.encrypt(payload)

    def load(self) -> Dict[str, Any]:
        if not self.store_file.exists():
            return {}
        try:
            return self.decrypt_bytes(self.store_file.read_bytes())
        except OSError:
            return {}

    def save(self, data: Dict[str, Any]) -> None:
        encrypted = self.encrypt_dict(data)
        self.store_file.write_bytes(encrypted)
        try:
            os.chmod(self.store_file, 0o600)
        except OSError:
            pass

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        current = self.load()
        for k, v in patch.items():
            if v is None:
                current.pop(k, None)
            else:
                current[k] = v
        self.save(current)
        return current
