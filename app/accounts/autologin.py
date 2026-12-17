"""Broker auto-login: log in configured Fyers, Zerodha and Arrow accounts each morning,
save the day's access token and reconnect the account.

Fyers (user id, PIN, TOTP secret): the flow Fyers' own web login uses (vagator API): send login
OTP -> verify the TOTP -> verify the PIN -> ask the token API for an auth code for our app ->
exchange it for an access token exactly like the browser callback does.

Zerodha (user id, password, TOTP secret): the flow the Kite web login uses: password login ->
TOTP 2FA -> open the Kite Connect login for our app with that session, which redirects to our
redirect URL with a request token (read from the redirect, never followed) -> exchange it for
an access token exactly like the browser callback does. The Kite app must have been authorized
once by a browser login, and the Kite account must use TOTP (external 2FA).

Arrow uses the Python SDK's documented password and TOTP login. Manual broker login
(/api/accounts/<id>/broker-login) is available for every live broker.

Runs at AUTOTRADE_FYERS_AUTO_LOGIN_TIME (IST; despite the name, for every broker), makes one
more pass at AUTOTRADE_FYERS_AUTO_LOGIN_RETRY_TIME for accounts still not logged in, and runs
once at startup if the server comes up after the first time with an account that has no token
for today.
"""

import asyncio
import base64
import hashlib
import hmac
import logging
import struct
import time
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import httpx
from fyers_apiv3.fyersModel import SessionModel
from kiteconnect import KiteConnect

from app.accounts import store
from app.accounts.models import BrokerAccount
from app.accounts.specs import AUTO_LOGIN_FIELDS
from app.accounts.store import IST
from app.accounts.vault import VaultError
from app.core.config import Settings

log = logging.getLogger(__name__)

VAGATOR = "https://api-t2.fyers.in/vagator/v2"
TOKEN_URL = "https://api-t1.fyers.in/api/v3/token"
PROFILE_URL = "https://api-t1.fyers.in/api/v3/profile"
KITE = "https://kite.zerodha.com"
KITE_HOSTS = {"kite.zerodha.com", "kite.trade"}  # redirects we follow (with the Kite session)
MAX_REDIRECTS = 10
ATTEMPTS = 3  # per account per run; each waits for a fresh TOTP code
RETRY_DELAY = 35.0  # seconds: longer than one TOTP step, so a retry never reuses a code


class AutoLoginError(RuntimeError):
    """The broker refused a step of the login (message says which)."""


class AutoLoginRefused(AutoLoginError):
    """Refused in a way retrying won't fix and might make worse (a wrong password: repeated
    tries can lock the broker account). Not retried."""


# ---------- TOTP (RFC 6238: SHA-1, 30 s, 6 digits, like Google Authenticator) ----------

def totp(secret: str, at: float | None = None, step: int = 30, digits: int = 6) -> str:
    key = base64.b32decode(secret.replace(" ", "").upper() + "=" * (-len(secret.replace(" ", "")) % 8))
    counter = int((time.time() if at is None else at) // step)
    digest = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset:offset + 4])[0] & 0x7FFFFFFF) % 10 ** digits
    return str(code).zfill(digits)


def has_auto_login(broker: str, creds: dict | None) -> bool:
    fields = AUTO_LOGIN_FIELDS.get(broker)
    return bool(fields and creds) and all(creds.get(f) for f in fields)


# ---------- Fyers ----------

def _b64(value: str) -> str:
    return base64.b64encode(value.encode()).decode()


def _check(resp: httpx.Response, step: str) -> dict:
    try:
        data = resp.json()
    except ValueError:
        raise AutoLoginError(f"{step}: HTTP {resp.status_code}") from None
    if data.get("s") == "error" or (resp.status_code >= 400 and resp.status_code != 308):
        raise AutoLoginError(f"{step}: {data.get('message') or data}")
    return data


def _exchange_auth_code(creds: dict, redirect_uri: str, auth_code: str) -> str:
    session = SessionModel(client_id=creds["client_id"], secret_key=creds["secret_key"],
                           redirect_uri=redirect_uri, response_type="code", grant_type="authorization_code")
    session.set_token(auth_code)
    resp = session.generate_token()
    if not resp.get("access_token"):
        raise AutoLoginError(f"token exchange: {resp.get('message', resp)}")
    return resp["access_token"]


async def validate_fyers_token(creds: dict, token: str, http: httpx.AsyncClient | None = None) -> None:
    """Raise when Fyers' trading API does not accept a stored or newly issued token."""
    own = http is None
    http = http or httpx.AsyncClient(timeout=20)
    try:
        r = await http.get(PROFILE_URL, headers={"Authorization": f"{creds['client_id']}:{token}"})
        data = _check(r, "validate access token")
        if data.get("s") != "ok":
            raise AutoLoginError(f"validate access token: {data.get('message') or data}")
    finally:
        if own:
            await http.aclose()


async def fyers_login(creds: dict, redirect_uri: str, http: httpx.AsyncClient | None = None) -> str:
    """Today's access token for a Fyers app, from the account holder's user id, PIN and TOTP."""
    own = http is None
    http = http or httpx.AsyncClient(timeout=20)
    try:
        r = await http.post(f"{VAGATOR}/send_login_otp_v2", json={"fy_id": _b64(creds["fy_id"]), "app_id": "2"})
        request_key = _check(r, "send login OTP")["request_key"]

        r = await http.post(f"{VAGATOR}/verify_otp", json={"request_key": request_key, "otp": totp(creds["totp_secret"])})
        request_key = _check(r, "verify TOTP")["request_key"]

        r = await http.post(f"{VAGATOR}/verify_pin_v2", json={
            "request_key": request_key, "identity_type": "pin", "identifier": _b64(creds["pin"])})
        trade_token = _check(r, "verify PIN")["data"]["access_token"]

        app_id, _, app_type = creds["client_id"].partition("-")
        r = await http.post(TOKEN_URL, headers={"Authorization": f"Bearer {trade_token}"}, json={
            "fyers_id": creds["fy_id"], "app_id": app_id, "redirect_uri": redirect_uri,
            "appType": app_type or "100", "code_challenge": "", "state": "autologin", "scope": "",
            "nonce": "", "response_type": "code", "create_cookie": True})
        data = _check(r, "authorize app")
        url = data.get("Url") or data.get("url") or ""
        auth_code = (parse_qs(urlparse(url).query).get("auth_code") or [""])[0]
        if not auth_code:
            raise AutoLoginError(f"authorize app: no auth code ({data.get('message') or 'check the redirect URI'})")

        # Fyers can complete the web flow yet issue a token its trading API rejects.  Do not
        # save that token as today's login: validate it now so AutoLogin.login retries with a
        # fresh TOTP/token instead of discovering the failure when the market opens.
        token = await asyncio.to_thread(_exchange_auth_code, creds, redirect_uri, auth_code)
        await validate_fyers_token(creds, token, http)
        return token
    finally:
        if own:
            await http.aclose()


# ---------- Zerodha ----------

def _kite_check(resp: httpx.Response, step: str, refused: type[AutoLoginError] = AutoLoginError) -> dict:
    try:
        body = resp.json()
    except ValueError:
        raise AutoLoginError(f"{step}: HTTP {resp.status_code}") from None
    if body.get("status") != "success" or resp.status_code >= 400:
        raise refused(f"{step}: {body.get('message') or body}")
    return body.get("data") or {}


def _exchange_request_token(creds: dict, request_token: str) -> str:
    session = KiteConnect(api_key=creds["api_key"]).generate_session(request_token, api_secret=creds["api_secret"])
    if not session.get("access_token"):
        raise AutoLoginError("token exchange: Kite returned no access token")
    return session["access_token"]


async def zerodha_login(creds: dict, http: httpx.AsyncClient | None = None) -> str:
    """Today's access token for a Kite Connect app, from the account holder's user id, password
    and TOTP."""
    own = http is None
    http = http or httpx.AsyncClient(timeout=20)
    try:
        r = await http.post(f"{KITE}/api/login", data={"user_id": creds["user_id"], "password": creds["password"]})
        data = _kite_check(r, "password login", refused=AutoLoginRefused)
        if data.get("twofa_type") not in (None, "totp"):
            raise AutoLoginRefused(f"Kite 2FA is {data['twofa_type']!r}; enable external TOTP on the Kite account")

        r = await http.post(f"{KITE}/api/twofa", data={
            "user_id": creds["user_id"], "request_id": data["request_id"],
            "twofa_value": totp(creds["totp_secret"]), "twofa_type": "totp", "skip_totp": "true"})
        _kite_check(r, "verify TOTP")

        # Kite Connect login for our app, in that session: a few redirects inside Kite, then one
        # to our redirect URL carrying the request token, which is read here and not followed.
        url = f"{KITE}/connect/login?{urlencode({'v': 3, 'api_key': creds['api_key']})}"
        request_token = ""
        for _ in range(MAX_REDIRECTS):
            r = await http.get(url, follow_redirects=False)
            if not r.is_redirect:
                break
            url = urljoin(url, r.headers["location"])
            request_token = (parse_qs(urlparse(url).query).get("request_token") or [""])[0]
            if request_token or urlparse(url).hostname not in KITE_HOSTS:
                break
        if not request_token:
            raise AutoLoginRefused("authorize app: no request token (log in once via the browser to "
                                   "authorize this Kite app, and check its redirect URL)")
    finally:
        if own:
            await http.aclose()
    return await asyncio.to_thread(_exchange_request_token, creds, request_token)


# ---------- Arrow ----------

def _arrow_login(creds: dict) -> str:
    from pyarrow_client import ArrowClient
    from pyarrow_client.exceptions import ArrowException

    class LoginClient(ArrowClient):
        def _request(self, method, route, *args, **kwargs):
            stage, hint = {
                self.DEFAULT_LOGIN_URL: (
                    "password sign-in", "Check your Arrow user ID and the password you use on Arrow’s website.",
                ),
                self.VALIDATE_2FA_URL: (
                    "TOTP verification", "Enter the base32 setup key from Arrow, rather than the six-digit code.",
                ),
            }.get(route, (
                "developer app token exchange", "Check that your Arrow app ID and app secret are from the same app.",
            ))
            # The SDK logs exceptions. Use only fixed text here so provider content,
            # session tokens, and login material stay out of logs and error responses.
            try:
                return super()._request(method, route, *args, **kwargs)
            except ArrowException as error:
                message = error.message.lower()
                if "captcha" in message:
                    raise AutoLoginRefused("Arrow requires a CAPTCHA. Log in through the Arrow website.") from None
                if "ip address" in message or "unregistered ip" in message:
                    raise AutoLoginRefused("Arrow refused the server IP. Check the static IP in your Arrow developer app.") from None
                if error.code == 404:
                    raise AutoLoginRefused(f"Arrow returned HTTP 404 during {stage}. Check that the developer app is active.") from None
                if error.code in {200, 400, 401, 403, 422}:
                    raise AutoLoginRefused(f"Arrow rejected {stage}. {hint}") from None
                if error.code == 429:
                    raise AutoLoginError(f"Arrow rate-limited {stage}. Try again later.") from None
                raise AutoLoginError(f"Arrow was unavailable during {stage}.") from None
            except Exception:
                raise AutoLoginError(f"Could not reach Arrow for {stage}.") from None

    client = LoginClient(app_id=creds["app_id"], pool_config={"max_retries": 0})
    client.req_session.max_redirects = 0
    try:
        with client.req_session:
            result = client.auto_login(
                user_id=creds["arrow_user_id"], password=creds["arrow_password"],
                app_secret=creds["app_secret"], totp_secret=creds["totp_secret"],
            )
            if str(result.get("userID") or "").upper() != creds["arrow_user_id"].upper():
                raise AutoLoginRefused("Arrow returned a different user ID")
            if token := client.get_token():
                return token
    except (KeyError, TypeError, ValueError):
        raise AutoLoginRefused("Arrow returned an incomplete login response. Check your Arrow 2FA setup.") from None
    raise AutoLoginError("Arrow did not return an access token")


async def arrow_login(creds: dict) -> str:
    return await asyncio.to_thread(_arrow_login, creds)


async def arrow_token_valid(creds: dict, token: str) -> bool:
    from pyarrow_client.exceptions import ArrowException

    from app.brokers.arrow import check_identity, new_client
    from app.brokers.base import MissingCredentials

    def verify() -> bool:
        client = new_client(creds["app_id"], token)
        with client.req_session:
            try:
                check_identity(client, creds["arrow_user_id"])
            except MissingCredentials:
                return False
            except ArrowException as error:
                if error.code in {401, 403}:
                    return False
                raise AutoLoginError("Arrow could not verify the saved session") from None
            except Exception:
                raise AutoLoginError("Arrow could not verify the saved session") from None
        return True

    return await asyncio.to_thread(verify)


# ---------- scheduling ----------

BROKER_TITLES = {"fyers": "Fyers", "zerodha": "Zerodha", "arrow": "Arrow"}
DETAILS = {
    "fyers": "Fyers user id, PIN and TOTP secret",
    "zerodha": "Kite user id, password and TOTP secret",
    "arrow": "Arrow password and TOTP key",
}


class AutoLogin:
    """Background job owned by the app (app.state.auto_login), for every broker in
    AUTO_LOGIN_FIELDS."""

    def __init__(self, accounts, settings: Settings) -> None:
        self.accounts = accounts  # AccountRegistry
        self.settings = settings
        self.retry_delay = RETRY_DELAY
        self.last: dict[int, dict] = {}  # account id -> {"at", "ok", "error"} of the last attempt
        self._task: asyncio.Task | None = None
        self._arrow_logins: set[int] = set()

    async def _token(self, broker: str, creds: dict) -> str:
        if broker == "fyers":
            return await fyers_login(creds, self.settings.fyers_redirect_uri)
        if broker == "arrow":
            return await arrow_login(creds)
        return await zerodha_login(creds)

    # One account, now (also used by POST /api/accounts/<id>/auto-login).
    async def login(self, account: BrokerAccount, attempts: int = ATTEMPTS) -> None:
        if account.broker != "arrow":
            await self._login(account, attempts)
            return
        if account.id in self._arrow_logins:
            raise AutoLoginRefused("Arrow login is already running")
        self._arrow_logins.add(account.id)
        try:
            await self._login(account, attempts)
        finally:
            self._arrow_logins.discard(account.id)

    async def _login(self, account: BrokerAccount, attempts: int) -> None:
        title = BROKER_TITLES.get(account.broker, account.broker)
        if account.broker not in AUTO_LOGIN_FIELDS:
            raise AutoLoginRefused(f"{title} accounts have no auto-login")
        creds = store.credentials_of(account)
        if not has_auto_login(account.broker, creds):
            raise AutoLoginRefused(f"Add the {DETAILS[account.broker]} to this account first")
        token, error = None, None
        for attempt in range(attempts):
            if attempt:
                await asyncio.sleep(self.retry_delay)
            try:
                token = await self._token(account.broker, creds)
                break
            except Exception as e:  # network or broker refusal: try again with the next code
                error = e
                log.warning("%s auto-login for account %s failed (attempt %d/%d): %s",
                            title, account.id, attempt + 1, attempts, e)
                if isinstance(e, AutoLoginRefused):
                    break  # e.g. a wrong password: retrying could lock the broker account
        if token is None:
            self.last[account.id] = {"at": datetime.now(IST).isoformat(), "ok": False, "error": str(error)}
            raise error if isinstance(error, AutoLoginError) else AutoLoginError(str(error))
        if account.broker == "arrow":
            try:
                await store.save_arrow_token(account, token)
            except store.AccountError as e:
                raise AutoLoginRefused(str(e)) from None
            try:
                runtime = await self.accounts.reconnect(account.id)
            except Exception:
                runtime = None
            if runtime is None or not runtime.service.connected:
                error = "Arrow login was saved, but the account could not connect"
                self.last[account.id] = {"at": datetime.now(IST).isoformat(), "ok": False, "error": error}
                raise AutoLoginError(error)
        else:
            await store.save_token(account.id, token)
            await self.accounts.reconnect(account.id)
        self.last[account.id] = {"at": datetime.now(IST).isoformat(), "ok": True, "error": None}
        log.info("%s auto-login for account %s succeeded", title, account.id)

    async def run_once(self, attempts: int = ATTEMPTS) -> None:
        """Log in accounts with no working token, including an expired early-morning token."""
        due = []
        for account in await store.list_accounts():
            if account.broker not in AUTO_LOGIN_FIELDS:
                continue
            try:
                creds = store.credentials_of(account)
                if not has_auto_login(account.broker, creds):
                    continue
                token = store.token_of(account)
                if token is None:
                    due.append(account)
                elif account.broker == "arrow":
                    if not await arrow_token_valid(creds, token):
                        due.append(account)
                    elif (runtime := self.accounts.get(account.id)) is not None and not runtime.service.connected:
                        try:
                            await self.accounts.reconnect(account.id)
                        except Exception:
                            raise AutoLoginError("Arrow could not reconnect with the saved session") from None
                elif account.broker == "fyers":
                    try:
                        await validate_fyers_token(creds, token)
                    except Exception as e:
                        log.warning("Stored Fyers token for account %s was rejected; logging in again: %s",
                                    account.id, e)
                        await store.clear_token(account.id)
                        await self.accounts.disconnect(account.id, "Stored Fyers token was rejected")
                        due.append(account)
            except (AutoLoginError, VaultError) as e:
                log.warning("Auto-login skipped for account %s: %s", account.id, e)
        results = await asyncio.gather(*(self.login(a, attempts=attempts) for a in due), return_exceptions=True)
        for account, result in zip(due, results):
            if isinstance(result, Exception):
                log.error("Auto-login for account %s (%s) gave up: %s", account.id, account.broker, result)

    def _today_at(self, now: datetime) -> datetime:
        hour, minute = map(int, self.settings.fyers_auto_login_time.split(":"))
        return now.replace(hour=hour, minute=minute, second=0, microsecond=0)

    def _run_times(self, now: datetime) -> list[datetime]:
        values = [self.settings.fyers_auto_login_time]
        if self.settings.fyers_auto_login_retry_time:
            values.append(self.settings.fyers_auto_login_retry_time)
        times = []
        for value in values:
            hour, minute = map(int, value.split(":"))
            times.append(now.replace(hour=hour, minute=minute, second=0, microsecond=0))
        return sorted(set(times))

    def _next_run(self, now: datetime) -> datetime:
        for at in self._run_times(now):
            if at > now:
                return at
        tomorrow = now + timedelta(days=1)
        return self._run_times(tomorrow)[0]

    def _attempts_at(self, at: datetime) -> int:
        retry = self.settings.fyers_auto_login_retry_time
        return 1 if retry and at.strftime("%H:%M") == retry else ATTEMPTS

    async def _loop(self) -> None:
        if datetime.now(IST) >= self._today_at(datetime.now(IST)):
            try:
                await self.run_once()  # started after today's run time: catch up
            except Exception:
                log.exception("Auto-login run failed")
        while True:
            now = datetime.now(IST)
            at = self._next_run(now)
            await asyncio.sleep((at - now).total_seconds())
            try:
                await self.run_once(attempts=self._attempts_at(at))
            except Exception:
                log.exception("Auto-login run failed")

    def start(self) -> None:
        if self.settings.fyers_auto_login_time and self._task is None:
            self._task = asyncio.create_task(self._loop(), name="broker-auto-login")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
