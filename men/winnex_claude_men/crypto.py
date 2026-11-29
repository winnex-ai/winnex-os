"""At-rest encryption for the memory index.

Threat model this defends against:

* the index files being read by another user or process on this machine
  (they were 0644 in a 0775 directory),
* the files being copied somewhere — backup, USB drive, cloud sync folder,
  `scp`, a snapshot — and read there,
* an agent summarising or transmitting memory contents without the user
  seeing it.

What it does NOT defend against: someone who can already read your key
(env var, shell config) or who is root on this box. Disk encryption for
those, or a passphrase you type per session.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

KEY_ENV = "WNNX_MEN_KEY"
KEY_FILENAME = "secret.key"


class VaultError(RuntimeError):
    pass


def default_home() -> Path:
    return Path(os.environ.get("WNNX_MEN_HOME", "~/.winnex-men")).expanduser()


def key_file_path() -> Path:
    return default_home() / KEY_FILENAME


def load_or_create_key(create: bool = True) -> bytes:
    """Resolve the Fernet key: env var first, then a 0600 key file.

    The key never lives inside the index directory, so copying the index
    does not copy the key with it.
    """
    from cryptography.fernet import Fernet

    env = os.environ.get(KEY_ENV, "").strip()
    if env:
        return env.encode() if isinstance(env, str) else env

    path = key_file_path()
    if path.exists():
        mode = path.stat().st_mode & 0o777
        if mode & 0o077:
            raise VaultError(
                f"{path} has permissions {oct(mode)[-3:]}; it must be 600. "
                f"Fix with: chmod 600 {path}"
            )
        return path.read_bytes().strip()

    if not create:
        raise VaultError(
            f"no encryption key: set ${KEY_ENV} or create {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    key = Fernet.generate_key()
    # O_EXCL: refuse to overwrite a key that raced into existence
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    return key


class Vault:
    """Authenticated symmetric encryption (AES-128-CBC + HMAC-SHA256 via Fernet)."""

    def __init__(self, key: bytes | None = None):
        from cryptography.fernet import Fernet

        if key is not None:
            self._fernet = Fernet(key)
        else:
            self._fernet = Fernet(load_or_create_key())

    def encrypt(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data)

    def decrypt(self, token: bytes) -> bytes:
        from cryptography.fernet import InvalidToken

        try:
            return self._fernet.decrypt(token)
        except InvalidToken as exc:
            raise VaultError(
                "cannot decrypt the index: wrong key, or the file was corrupted "
                "or tampered with (Fernet authenticates every blob)"
            ) from exc

    def encrypt_json(self, obj) -> bytes:
        return self.encrypt(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def decrypt_json(self, token: bytes):
        return json.loads(self.decrypt(token).decode("utf-8"))

    # File format: MAGIC, then repeated [4-byte big-endian length][Fernet token].
    # The length prefix is what makes the stream self-describing — scanning for
    # token markers would be ambiguous, because base64 body bytes can spell one.
    CHUNK = 8 * 1024 * 1024
    MAGIC = b"WNNXF1\n"

    def encrypt_file(self, src: Path, dest: Path) -> None:
        """Stream a file through the vault into a 0600 destination."""
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with src.open("rb") as fh, tmp.open("wb") as out:
            out.write(self.MAGIC)
            while True:
                block = fh.read(self.CHUNK)
                if not block:
                    break
                token = self.encrypt(block)
                out.write(len(token).to_bytes(4, "big"))
                out.write(token)
        os.chmod(tmp, 0o600)
        os.replace(tmp, dest)

    def decrypt_file(self, src: Path) -> bytes:
        """Inverse of encrypt_file."""
        raw = src.read_bytes()
        if not raw.startswith(self.MAGIC):
            raise VaultError("file is not a winnex-men encrypted blob")
        data = bytearray()
        pos = len(self.MAGIC)
        while pos < len(raw):
            if pos + 4 > len(raw):
                raise VaultError("truncated encrypted blob (length header)")
            (length,) = int.from_bytes(raw[pos : pos + 4], "big"),
            pos += 4
            token = raw[pos : pos + length]
            if len(token) != length:
                raise VaultError("truncated encrypted blob (token body)")
            pos += length
            data += self.decrypt(token)
        return bytes(data)

    @staticmethod
    def _write_private(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)


def shred(path: Path, passes: int = 2) -> None:
    """Overwrite then unlink. Best effort — see the module docstring.

    On a copy-on-write or journalled filesystem this is not a guarantee;
    it raises the cost of casual recovery, nothing more.
    """
    if not path.exists():
        return
    try:
        size = path.stat().st_size
        with path.open("r+b") as fh:
            for _ in range(passes):
                fh.seek(0)
                fh.write(os.urandom(size))
                fh.flush()
                os.fsync(fh.fileno())
    except OSError:
        pass
    path.unlink(missing_ok=True)


def harden_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
