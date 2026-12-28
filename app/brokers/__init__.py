import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from app.brokers.base import Broker, MissingCredentials, OrderError
from app.brokers.paper import PaperBroker
from app.core.config import Settings

if TYPE_CHECKING:
    from app.brokers.zerodha import ZerodhaBroker

log = logging.getLogger(__name__)


def create_broker(
    settings: Settings,
    broker: str,
    credentials: dict | None,
    options: dict,
    access_token: str | None = None,
    account_id: int | None = None,
    paper_market_data: Callable[[], "ZerodhaBroker"] | None = None,
) -> Broker:
    """Build one account's broker from its (decrypted) credentials, options and today's
    access token. Raises MissingCredentials until it can connect (not logged in today ...)."""
    # Real brokers are imported lazily so paper accounts work without their SDKs.
    if broker == "paper":
        cash = options.get("starting_cash", settings.paper_starting_cash)
        if paper_market_data is None:
            return PaperBroker(cash, settings.tick_interval)
        from app.brokers.zerodha_paper import ZerodhaPaperBroker

        return ZerodhaPaperBroker(cash, settings.tick_interval, paper_market_data)
    if broker == "fyers":
        from app.brokers.fyers import FyersBroker

        creds = credentials or {}
        if not creds.get("client_id"):
            raise MissingCredentials("Add this account's Fyers app client id and secret")
        arrow_depth = None
        if account_id is not None and account_id == settings.arrow_depth_fyers_account_id:
            app_id = settings.arrow_app_id.strip()
            token = settings.arrow_access_token.get_secret_value().strip()
            if app_id and token:
                from app.brokers.arrow_depth import ArrowDepthFeed
                from app.brokers.fyers import resolve_arrow_tokens

                arrow_depth = ArrowDepthFeed(app_id, token, resolve_arrow_tokens)
            else:
                log.warning("Arrow depth requires an app ID and access token for FYERS account %s", account_id)
        return FyersBroker(
            client_id=creds["client_id"],
            access_token=access_token or "",
            product_type=options.get("product_type", "INTRADAY"),
            log_dir=str(Path(settings.fyers_log_dir) / f"account-{account_id}"),
            async_orders=settings.fyers_async_orders,
            async_order_timeout=settings.fyers_async_order_timeout,
            arrow_depth=arrow_depth,
        )
    if broker == "zerodha":
        from app.brokers.zerodha import ZerodhaBroker

        creds = credentials or {}
        if not creds.get("api_key"):
            raise MissingCredentials("Add this account's Kite Connect API key and secret")
        return ZerodhaBroker(
            api_key=creds["api_key"],
            access_token=access_token or "",
            product=options.get("product", "MIS"),
        )
    if broker == "arrow":
        from app.brokers.arrow import ArrowBroker

        creds = credentials or {}
        if not creds.get("app_id") or not creds.get("arrow_user_id"):
            raise MissingCredentials("Add this account's Arrow developer app credentials")
        return ArrowBroker(
            creds["app_id"], access_token or "", creds["arrow_user_id"],
            default_product=options.get("product", "INTRADAY"), placement_cpu=settings.arrow_placement_cpu,
        )
    raise ValueError(f"Unsupported broker: {broker!r}")


__all__ = ["Broker", "MissingCredentials", "OrderError", "PaperBroker", "create_broker"]
