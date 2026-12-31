"""Simulate orders and positions while reading market data from the user's Kite session."""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime
from math import isfinite

from app.brokers.base import Candle, Depth, Instrument, OptionContract, OrderError, Resolution
from app.brokers.paper import PaperBroker
from app.brokers.zerodha import IST, ZerodhaBroker
from app.core.market import in_market_hours
from app.orders.schemas import OrderStatus, _now

MAX_QUOTE_AGE_SECONDS = 15


def kite_symbol(symbol: str) -> str:
    if symbol == "NSE:NIFTY50-INDEX":
        return "NSE:NIFTY 50"
    if symbol.startswith(("NSE:", "BSE:")):
        return symbol.removesuffix("-EQ")
    return symbol


def last_price(quote: dict) -> float | None:
    price = quote.get("last_price")
    return price if type(price) in (int, float) and isfinite(price) and price > 0 else None


def quote_time(quote: dict) -> datetime | None:
    timestamp = quote.get("timestamp")
    if isinstance(timestamp, str):
        try:
            timestamp = datetime.fromisoformat(timestamp)
        except ValueError:
            return None
    if isinstance(timestamp, datetime):
        return timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=IST)
    return None


def quote_age(quote: dict) -> float | None:
    return _timestamp_age(quote_time(quote))


def _timestamp_age(timestamp: datetime | None) -> float | None:
    if timestamp is None:
        return None
    age = (_now() - timestamp).total_seconds()
    if -2 <= age <= MAX_QUOTE_AGE_SECONDS:
        return max(0.0, age)
    return None


class ZerodhaPaperBroker(PaperBroker):
    def __init__(
        self, starting_cash: float, tick_interval: float, market_data: Callable[[], ZerodhaBroker],
    ) -> None:
        super().__init__(starting_cash, tick_interval)
        self.prices.clear()
        self._market_data = market_data
        self._subscribed: set[str] = set()
        self._last_quotes: dict[str, tuple[datetime, float]] = {}
        self._quote_source: ZerodhaBroker | None = None

    async def subscribe(self, symbols: list[str]) -> None:
        self._subscribed.update(symbols)
        # Keep the subscription pending so it can recover when the user logs in to Kite.
        self._market_data()

    async def unsubscribe(self, symbols: list[str]) -> None:
        self._subscribed.difference_update(symbols)

    async def _quotes(self, symbols: list[str]) -> dict[str, dict]:
        source = self._market_data()
        mapped = {}
        for symbol in symbols:
            key = kite_symbol(symbol)
            exchange, _, ticker = key.partition(":")
            if exchange and ticker:
                mapped[symbol] = key
        if not mapped:
            return {}
        try:
            rows = await source.get_quote_snapshots(list(mapped.values()))
        except Exception as exc:
            raise OrderError(f"Zerodha quotes unavailable: {exc}") from exc
        if source is not self._market_data():
            raise OrderError("Zerodha session changed while reading quotes. Retry with the current session.")
        return {symbol: rows[key] for symbol, key in mapped.items() if key in rows}

    async def _price_loop(self) -> None:
        last_ticks: dict[str, tuple[datetime, float, int | None]] = {}
        while True:
            watched = self._subscribed | self.positions.keys() | {
                order.symbol for order in self.orders.values() if order.status == OrderStatus.OPEN
            }
            if watched:
                try:
                    started_at = _now()
                    source = self._market_data()
                    quotes = await self._quotes(sorted(watched))
                    ticks = {}
                    for symbol, row in quotes.items():
                        price, timestamp = last_price(row), quote_time(row)
                        if price is not None and timestamp is not None and _timestamp_age(timestamp) is not None:
                            ticks[symbol] = (timestamp, price)
                    self._quote_source, self._last_quotes = source, ticks
                    self.stream_error = None if ticks else "Waiting for current Zerodha quotes"
                    await self._match_limit_orders(
                        {symbol: price for symbol, (_, price) in ticks.items()}, observed_after=started_at,
                    )
                    published = {}
                    for symbol, (timestamp, price) in ticks.items():
                        volume = quotes[symbol].get("volume")
                        traded_volume = volume if type(volume) is int and volume >= 0 else None
                        published[symbol] = (timestamp, price, traded_volume)
                        if last_ticks.get(symbol) != published[symbol]:
                            await self._emit_tick(symbol, price, traded_epoch=int(timestamp.timestamp()),
                                                  traded_volume=traded_volume)
                    last_ticks = published
                except OrderError as exc:
                    self.stream_error = str(exc)
                    self._last_quotes = {}
            else:
                self._last_quotes = {}
            delay = self.tick_interval if in_market_hours() else 15.0
            await asyncio.sleep(max(1.0, delay))

    async def _order_price(self, symbol: str) -> float:
        row = (await self._quotes([symbol])).get(symbol, {})
        price = last_price(row)
        if price is None or quote_age(row) is None:
            raise OrderError(f"No current Zerodha price for {symbol}")
        return price

    async def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        return {
            symbol: price for symbol, row in (await self._quotes(symbols)).items()
            if (price := last_price(row)) is not None
        }

    async def get_depth(self, symbol: str, *, stream_max_age: float | None = None) -> Depth | None:
        row = (await self._quotes([symbol])).get(symbol, {})
        price = last_price(row)
        age = quote_age(row)
        if price is None or age is None:
            return None
        return Depth(bid=price, ask=price, source="zerodha_ltp", age_ms=age * 1000)

    def cached_order_depth(self, symbol: str) -> Depth | None:
        snapshot = self._last_quotes.get(symbol)
        if snapshot is None or self._quote_source is not self._market_data():
            return None
        timestamp, price = snapshot
        age = _timestamp_age(timestamp)
        if age is None:
            return None
        return Depth(bid=price, ask=price, source="zerodha_ltp", age_ms=age * 1000)

    async def get_history(self, symbol: str, resolution: Resolution, start: date, end: date) -> list[Candle]:
        return await self._market_data().get_history(kite_symbol(symbol), resolution, start, end)

    async def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        instruments = await self._market_data().get_instruments(exchange)
        # Keep the symbol spelling used in existing paper watchlists and strategies.
        return [
            replace(item, symbol="NSE:NIFTY50-INDEX") if item.symbol == "NSE:NIFTY 50"
            else replace(item, symbol=f"{item.symbol}-EQ") if item.kind == "stock"
            else item
            for item in instruments
        ]

    async def get_tick_size(self, symbol: str) -> float | None:
        return await self._market_data().get_tick_size(kite_symbol(symbol))

    async def get_lot_size(self, symbol: str) -> int | None:
        return await self._market_data().get_lot_size(kite_symbol(symbol))

    async def get_option_contracts(self, underlying: str) -> list[OptionContract]:
        return await self._market_data().get_option_contracts(kite_symbol(underlying))

    async def get_option_catalogue(self) -> dict[str, list[OptionContract]]:
        return await self._market_data().get_option_catalogue()

    async def get_future_instruments(self) -> list[Instrument]:
        return await self._market_data().get_future_instruments()
