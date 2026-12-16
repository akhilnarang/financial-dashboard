"""Fernet encryption helpers for email source credentials."""

import json

from financial_dashboard.config import get_fernet


def encrypt_credentials(creds: dict) -> str:
    """Encrypt a credentials dict to a Fernet token string.

    Args:
        creds: The credentials. The values must be JSON-serializable.

    Returns:
        The encrypted token as text.
    """
    f = get_fernet()
    return f.encrypt(json.dumps(creds).encode()).decode()


def decrypt_credentials(token: str) -> dict:
    """Decrypt a Fernet token string back to a credentials dict.

    Args:
        token: The token from ``encrypt_credentials``.

    Returns:
        The credentials. The function raises an error when the master key does not fit
        the token.
    """
    f = get_fernet()
    return json.loads(f.decrypt(token.encode()))
