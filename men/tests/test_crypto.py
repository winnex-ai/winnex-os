"""The vault: wrong key fails, plaintext never reaches disk, secrets get masked."""

from __future__ import annotations

import os

import numpy as np
import pytest
from cryptography.fernet import Fernet

from winnex_claude_men.crypto import Vault, VaultError
from winnex_claude_men.redact import redact, scan
from winnex_claude_men.sources import Doc
from winnex_claude_men.store import Store


class FakeEmbedder:
    model_id = "fake"
    dim = 16

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for i, ch in enumerate(text[: self.dim]):
            v[i % self.dim] += ord(ch)
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_documents(self, texts, batch_size=None):
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text):
        return self._vec(text)


# Built at runtime on purpose: a literal token-shaped string would trip
# scripts/scan_secrets.py --precommit even though it is fake.
SECRET = "KGAT_" + "fake" + "0123456789" + "abcdefXYZ"
DOCS = [Doc(id="d1", text=f"run with token {SECRET} please", source="t", meta={})]


def test_wrong_key_cannot_decrypt():
    a, b = Vault(Fernet.generate_key()), Vault(Fernet.generate_key())
    token = a.encrypt(b"top secret")
    with pytest.raises(VaultError, match="wrong key"):
        b.decrypt(token)


def test_tampered_blob_is_rejected():
    v = Vault(Fernet.generate_key())
    token = bytearray(v.encrypt(b"payload"))
    token[-1] ^= 0xFF
    with pytest.raises(VaultError):
        v.decrypt(bytes(token))


def test_index_has_no_plaintext_on_disk(tmp_path):
    v = Vault(Fernet.generate_key())
    store = Store(tmp_path / "idx", vault=v)
    store.build(DOCS, embedder=FakeEmbedder(), verbose=False)

    for name in os.listdir(store.dir):
        blob = (store.dir / name).read_bytes()
        assert SECRET.encode() not in blob, f"{name} leaks the token in clear"


def test_index_files_are_0600(tmp_path):
    v = Vault(Fernet.generate_key())
    store = Store(tmp_path / "idx", vault=v)
    store.build(DOCS, embedder=FakeEmbedder(), verbose=False)
    assert oct(store.dir.stat().st_mode)[-3:] == "700"
    for name in os.listdir(store.dir):
        assert oct((store.dir / name).stat().st_mode)[-3:] == "600", name


def test_encrypted_store_roundtrips_text(tmp_path):
    v = Vault(Fernet.generate_key())
    store = Store(tmp_path / "idx", vault=v)
    store.build(DOCS, embedder=FakeEmbedder(), verbose=False)

    reopened = Store(store.dir, vault=v)
    reopened.manifest = store.manifest
    reopened.docs = reopened._read_docs()
    assert reopened.docs[0].text == DOCS[0].text


def test_manifest_counts_secrets_without_storing_them(tmp_path):
    v = Vault(Fernet.generate_key())
    store = Store(tmp_path / "idx", vault=v)
    manifest = store.build(DOCS, embedder=FakeEmbedder(), verbose=False)
    assert manifest["encrypted_at_rest"] is True
    assert manifest["secret_occurrences"] >= 1
    assert SECRET not in (store.dir / "manifest.json").read_text()


@pytest.mark.parametrize(
    "text,secret_body",
    [
        (f"token is {SECRET}", "0123456789abcdefXYZ"),
        ("ghp_" + "A" * 30, "A" * 30),
        ("sk-ant-" + "b" * 30, "b" * 30),
        ("AKIA" + "C" * 16, "C" * 16),
        ("hf_" + "d" * 30, "d" * 30),
        ("password = hunter2hunter2hunter2", "hunter2hunter2hunter2"),
        ("https://user:supersecretpw@host/x", "supersecretpw"),
    ],
)
def test_redact_masks_secret_body(text, secret_body):
    """The credential body must not survive. A 5-char type prefix may, on
    purpose: it tells the user which token to rotate without revealing it."""
    out, n = redact(text)
    assert n >= 1
    assert secret_body not in out
    assert "redacted" in out


def test_redact_leaves_clean_text_alone():
    clean = "o benchmark do madhava deu recall 1.0 em 0.47 ms"
    out, n = redact(clean)
    assert n == 0 and out == clean


def test_scan_counts_without_modifying():
    found = scan(f"a {SECRET} b {SECRET}")
    assert found.get("kaggle") == 2


def test_large_file_roundtrip_uses_framing(tmp_path):
    """A file bigger than one chunk must survive the write/read round trip.

    This is the regression test for the original bug: block-wise encryption
    with unframed tokens cannot be read back with a different read size.
    """
    from cryptography.fernet import Fernet as F

    v = Vault(F.generate_key())
    payload = os.urandom(Vault.CHUNK * 2 + 12345)  # forces 3 blocks
    src, dst = tmp_path / "big.bin", tmp_path / "big.enc"
    src.write_bytes(payload)

    v.encrypt_file(src, dst)
    assert v.decrypt_file(dst) == payload
    assert payload[:64] not in dst.read_bytes()  # no plaintext prefix


def test_truncated_blob_is_rejected(tmp_path):
    from cryptography.fernet import Fernet as F

    v = Vault(F.generate_key())
    src, dst = tmp_path / "a.bin", tmp_path / "a.enc"
    src.write_bytes(os.urandom(Vault.CHUNK + 10))
    v.encrypt_file(src, dst)
    cut = dst.read_bytes()[:-8]
    dst.write_bytes(cut)
    with pytest.raises(VaultError):
        v.decrypt_file(dst)
