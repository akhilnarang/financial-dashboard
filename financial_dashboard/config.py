"""Application settings and Fernet key factory for financial-dashboard.

Settings are loaded from environment variables or a .env file via
pydantic-settings. All fields have defaults. EMAIL_SOURCE_MASTER_KEY defaults
to empty, but you must set it to a Fernet key generated with:

    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

If EMAIL_SOURCE_MASTER_KEY is not set, get_fernet() generates an ephemeral
key and emits a warning. Credentials encrypted with an ephemeral key will
not survive a server restart.

get_fernet() is a factory function (not a module-level instance) so that it
can be called lazily from functions that need it. This avoids import-time
failures when the key is not yet set in the environment.

ALLOW_EPHEMERAL_MASTER_KEY (default False): the startup guard
(services.settings.assert_master_key_or_no_secrets) refuses to boot when
EMAIL_SOURCE_MASTER_KEY is unset but encrypted data already exists in the DB,
because an ephemeral key would silently render those secrets undecryptable.
Set this to true to downgrade that fatal refusal to a warning (e.g. for a
throwaway/dev DB you don't mind re-entering secrets in).
"""

from typing import TYPE_CHECKING

from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from cryptography.fernet import Fernet


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    db_url: str = "sqlite+aiosqlite:///./data/financial_dashboard.db"

    # Telegram receipt files live outside SQLite. Paths persisted on a
    # transaction are always relative to this root.
    transaction_attachment_root: str = "./data/transaction_attachments"

    email_source_master_key: str = ""  # Fernet key for encrypting credentials

    # Optional .env fallback for the OpenAI-compatible categorization provider.
    # DB settings `openai.api_key` / `openai.base_url` take precedence when set.
    openai_api_key: str = ""
    openai_base_url: str = ""

    # When True, the startup guard downgrades a missing master key + existing
    # encrypted data from a fatal SystemExit to a warning. See module docstring.
    allow_ephemeral_master_key: bool = False

    # Removed settings. They are still accepted so an old .env does not stop
    # startup, but they do nothing.
    auth_username: str = ""
    auth_password: str = ""
    mcp_token: str = ""
    paisa_enabled: str = ""
    gemini_api_key: str = ""

    @property
    def removed_keys_set(self) -> list[str]:
        """Return the names of the removed settings that the .env still sets.

        Returns:
            The names in upper case. The list is empty when none is set.
        """
        return [
            name.upper()
            for name in (
                "auth_username",
                "auth_password",
                "mcp_token",
                "paisa_enabled",
                "gemini_api_key",
            )
            if getattr(self, name)
        ]


settings = Settings()


_fernet_instance: Fernet | None = None


def get_fernet() -> Fernet:
    """Return the Fernet cipher that encrypts stored secrets.

    The cipher is built once from ``EMAIL_SOURCE_MASTER_KEY``. When the key is not set,
    the function makes a temporary key and gives a warning. Secrets encrypted with a
    temporary key cannot be read after a restart.

    Returns:
        The shared cipher instance.
    """
    global _fernet_instance
    if _fernet_instance is not None:
        return _fernet_instance

    from cryptography.fernet import Fernet

    key = settings.email_source_master_key
    if not key:
        import warnings

        key = Fernet.generate_key().decode()
        warnings.warn(
            "No EMAIL_SOURCE_MASTER_KEY set. Generated ephemeral key. "
            "Set it in .env for persistence."
        )
    _fernet_instance = Fernet(key.encode() if isinstance(key, str) else key)
    return _fernet_instance
