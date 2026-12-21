import base64
import os
import sys
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PREFIX = "AUTOTRADE_"


class OpeningCloseRecovery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_id: PositiveInt
    trading_day: date
    deployment_key: Literal[
        "nifty-opening-close-reversal-atm-options", "nifty-immediate-100-reversal-atm-options"
    ] = "nifty-opening-close-reversal-atm-options"


class Settings(BaseSettings):
    # Unknown AUTOTRADE_ names are ignored (see obsolete_settings), so an old .env still starts.
    model_config = SettingsConfigDict(env_file=".env", env_prefix=ENV_PREFIX, extra="ignore")

    app_name: str = "AutoTrade"
    environment: Literal["development", "test", "production"] = "development"

    # SQLite for now; any SQLAlchemy async URL works later (e.g. postgresql+asyncpg://...).
    database_url: str = "sqlite+aiosqlite:///./autotrade.db"
    database_secret_arn: str = ""

    # App login (the /login page). Users live in the database:
    #   python -m app.auth.users create <username>
    # Signs session cookies. If empty, a random one is made at startup (logins end on restart).
    session_secret: str = ""
    session_max_age: int = 30 * 24 * 60 * 60  # seconds a login lasts (30 days)
    # Set true when serving over HTTPS so the session cookie is never sent over plain HTTP.
    secure_cookies: bool = False
    # Anyone may create an account with POST /api/auth/signup. Off: users are created with
    # `python -m app.auth.users create`.
    allow_signup: bool = False
    # Interactive API docs at /api/docs (and /api/openapi.json), for signed-in users only.
    enable_docs: bool = True
    # Browser origins of a separately hosted frontend, e.g. ["http://localhost:5173"]
    # (JSON list in .env). Allowed for CORS with credentials and for WebSocket connections.
    cors_origins: list[str] = []
    # Host names accepted by the production API (without scheme or path).
    trusted_hosts: list[str] = []
    # Where to send the browser after a broker login, e.g. "http://localhost:5173/settings".
    # Empty: show a small "login successful" page instead.
    frontend_url: str = ""

    # ---------- broker accounts ----------
    # Every user adds their own broker accounts (paper, Fyers, Zerodha) in the app; their
    # API keys/secrets and daily access tokens are stored encrypted (AES-256-GCM) with this key.
    # Generate one with: python -m app.accounts.vault generate-key
    # Keep it out of the database and its backups: whoever has both can decrypt.
    credentials_key: str = ""
    # Previous keys, still accepted for reading while `python -m app.accounts.vault rotate`
    # re-encrypts everything with credentials_key (JSON list in .env).
    credentials_old_keys: list[str] = []
    max_accounts_per_user: int = 10
    # Starting cash of a new paper account (each can set its own).
    paper_starting_cash: float = 1_000_000.0
    # Seconds between simulated price ticks from paper accounts.
    tick_interval: float = 1.0
    # Broker login redirects: register these on your Fyers app / Kite developer console. One
    # URL for every account: the login's `state` says which account it is for.
    fyers_redirect_uri: str = "http://127.0.0.1:8000/auth/fyers/callback"
    fyers_log_dir: str = "logs"
    # FYERS' native async endpoint queues single-order actions quickly; the broker then waits
    # for the exact id_fyers result on the General WebSocket (with a bounded orderbook fallback).
    # Directly constructed/injected test brokers remain synchronous unless explicitly enabled.
    fyers_async_orders: bool = True
    fyers_async_order_timeout: float = Field(2.0, gt=0)
    arrow_depth_fyers_account_id: PositiveInt | None = None
    event_loop_cpu: int | None = Field(None, ge=0)
    arrow_placement_cpu: int | None = Field(None, ge=0)
    python_thread_switch_interval_ms: float | None = Field(None, ge=0.001, allow_inf_nan=False)
    crossover_eager_actions: bool = False
    arrow_app_id: str = ""
    arrow_access_token: SecretStr = SecretStr("")
    # IST time (HH:MM) to log in, each day, every Fyers account that has its user id, PIN and
    # TOTP secret stored, and every Zerodha or Arrow account with its login credentials stored.
    # The legacy setting name applies to all three brokers (app/accounts/autologin.py).
    # Empty: no auto-login.
    fyers_auto_login_time: str = Field("08:45", pattern=r"^(([01]\d|2[0-3]):[0-5]\d)?$")
    # One more morning pass for accounts that still have no valid token. Empty disables it.
    fyers_auto_login_retry_time: str = Field("09:10", pattern=r"^(([01]\d|2[0-3]):[0-5]\d)?$")

    # ---------- reliability ----------
    # Only one server process may run strategies and place orders: it holds this lock file
    # (flock) while running, and a second one refuses to start. Empty = next to the SQLite file,
    # or ./autotrade.lock for other databases.
    lock_file: str = ""
    # Order placements + cancels sent per account per second (Fyers and Kite allow 10).
    broker_orders_per_second: float = Field(8.0, gt=0, le=10)
    # Protective exits/cancels may borrow one future token instead of waiting behind an entry.
    # The debt is repaid by the same limiter, so sustained throughput remains unchanged. The
    # default 8/s rate plus this single emergency request stays below the documented 10/s cap.
    broker_exit_priority_borrow: float = Field(1.0, ge=0, le=1)
    # IST window (weekdays, "HH:MM-HH:MM") in which periodic broker checks run: the order-book
    # resync, strategy reconciliation and resume retries (app/core/market.py). Outside it
    # nothing can change at the broker, so the checks would only spend its daily API quota.
    # Empty = always.
    background_hours: str = Field("09:00-15:45", pattern=r"^(([01]\d|2[0-3]):[0-5]\d-([01]\d|2[0-3]):[0-5]\d)?$")
    # Seconds between checks of each account's order book against our records (0 = only on
    # (re)connect). Catches order updates a socket never delivered.
    resync_interval: float = 60.0
    # Seconds between full running-strategy checks: recorded fills/open orders versus live
    # broker positions/open orders. 0 disables periodic checks (startup still reconciles).
    strategy_reconcile_interval: float = Field(120.0, ge=0)
    # Ticks queued per running strategy (and messages per WebSocket client) before the oldest
    # ticks are dropped (the client is disconnected) so one slow consumer can't stall the rest.
    strategy_queue_size: int = 1000
    ws_queue_size: int = 1000
    # Seconds between clock events for each running strategy (Strategy.on_clock), sent even
    # when no ticks arrive, so a dropped feed or quiet market can't delay a timed square-off.
    strategy_clock_interval: float = Field(5.0, gt=0)
    # Explicit startup recovery for flat NIFTY instances on the given IST date.
    # The singular format is retained for the regular opening-close deployment.
    opening_close_recovery: OpeningCloseRecovery | None = None
    opening_close_recoveries: list[OpeningCloseRecovery] = Field(default_factory=list)
    # Strategies order options with limit orders, never market ones: brokers cap or refuse
    # market orders on options (Kite needs market protection, Fyers caps them and may refuse
    # them on later expiries). Priced from market depth: buys at the best ask + this %, sells
    # at the best bid - this %, on the 0.05 tick, so they fill straight away.
    option_limit_buffer_pct: float = 0.5
    # Protective exits prioritize getting flat. The base buffer is widened dynamically to
    # three times the current spread (up to the cap) so a fast-moving quote is less likely to
    # turn into a resting order while the broker acknowledges it.
    option_exit_limit_buffer_pct: float = Field(1.0, ge=0)
    opening_option_exit_limit_buffer_pct: float = Field(2.0, ge=0)
    option_exit_spread_multiplier: float = Field(3.0, ge=0)
    option_exit_max_buffer_pct: float = Field(2.0, ge=0)
    # A held option is already subscribed. Only use its streamed BBO this recently; older
    # books fall back to a fresh REST depth request without changing entry-price freshness.
    option_exit_stream_bbo_max_age: float = Field(0.25, gt=0)
    # Used only when the relevant ask/bid depth is unavailable. The order remains a limit.
    option_ltp_buffer_pct: float = Field(3.0, ge=0)
    # Seconds between checks of an unfilled option order: entries stay patient while protective
    # exits refresh more quickly. A modification is sent only when the executable price moved.
    option_reprice_interval: float = Field(0.5, gt=0)
    option_exit_reprice_interval: float = Field(0.25, gt=0)
    # Entries give up instead: the order is cancelled and the trade skipped after this many
    # checks, or rather than reprice more than option_entry_max_chase_pct past its first price.
    # 60 checks at 0.5s preserves the previous roughly 30-second entry chase window.
    option_entry_max_reprices: int = Field(60, ge=0)
    option_entry_max_chase_pct: float = Field(5.0, ge=0)

    @field_validator("opening_close_recovery")
    @classmethod
    def validate_legacy_opening_close_recovery(cls, recovery: OpeningCloseRecovery | None) -> OpeningCloseRecovery | None:
        if recovery is not None and recovery.deployment_key != "nifty-opening-close-reversal-atm-options":
            raise ValueError("The singular opening-close recovery requires the regular deployment")
        return recovery

    @field_validator("opening_close_recoveries")
    @classmethod
    def validate_opening_close_recoveries(
        cls, recoveries: list[OpeningCloseRecovery], info: ValidationInfo,
    ) -> list[OpeningCloseRecovery]:
        instance_ids = [recovery.instance_id for recovery in recoveries]
        if legacy := info.data.get("opening_close_recovery"):
            instance_ids.append(legacy.instance_id)
        if len(instance_ids) != len(set(instance_ids)):
            raise ValueError("Opening-close recovery settings contain duplicate instance IDs")
        return recoveries


def obsolete_settings(env_file: str = ".env") -> list[str]:
    """AUTOTRADE_ names set in the environment or .env that are no longer settings (e.g. the
    old single-broker AUTOTRADE_BROKER / AUTOTRADE_FYERS_SECRET_KEY). Names only, never values."""
    names = {k for k in os.environ if k.startswith(ENV_PREFIX)}
    path = Path(env_file)
    if path.exists():
        for line in path.read_text().splitlines():
            name = line.split("=", 1)[0].strip().removeprefix("export ").strip()
            if name.startswith(ENV_PREFIX) and "=" in line:
                names.add(name)
    known = {ENV_PREFIX + f.upper() for f in Settings.model_fields}
    return sorted(names - known)


settings = Settings()


def production_config_errors(value: Settings = settings) -> list[str]:
    """Return unsafe/missing production settings without exposing their values."""
    if value.environment != "production":
        return []
    errors: list[str] = []
    if value.crossover_eager_actions and sys.version_info < (3, 12):
        errors.append("AUTOTRADE_CROSSOVER_EAGER_ACTIONS requires Python 3.12 or newer")
    if len(value.session_secret) < 32:
        errors.append("AUTOTRADE_SESSION_SECRET must contain at least 32 characters")
    if not value.secure_cookies:
        errors.append("AUTOTRADE_SECURE_COOKIES must be true")
    try:
        key = base64.b64decode(value.credentials_key + "=" * (-len(value.credentials_key) % 4),
                               altchars=b"-_", validate=True)
    except (ValueError, TypeError):
        key = b""
    if len(key) != 32:
        errors.append("AUTOTRADE_CREDENTIALS_KEY must be a valid generated 32-byte key")
    if not value.database_url.startswith(("postgresql+asyncpg://", "postgres+asyncpg://")):
        errors.append("AUTOTRADE_DATABASE_URL must use PostgreSQL with asyncpg")
    if not value.trusted_hosts:
        errors.append("AUTOTRADE_TRUSTED_HOSTS must contain the public API host")
    if value.enable_docs:
        errors.append("AUTOTRADE_ENABLE_DOCS must be false")
    if not value.fyers_redirect_uri.startswith("https://"):
        errors.append("AUTOTRADE_FYERS_REDIRECT_URI must use HTTPS")
    if value.frontend_url and not value.frontend_url.startswith("https://"):
        errors.append("AUTOTRADE_FRONTEND_URL must use HTTPS")
    if any(not origin.startswith("https://") for origin in value.cors_origins):
        errors.append("every AUTOTRADE_CORS_ORIGINS entry must use HTTPS")
    return errors
