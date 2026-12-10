"""Search broker-native cash and option catalogues."""

import re
from datetime import date
from heapq import nsmallest

from app.brokers.base import Instrument, OptionContract

NIFTY_OPTION_SYMBOL = re.compile(r"^(?:NSE|NFO):NIFTY\d.*\d(?:CE|PE)$")
OPTION_SYMBOL = re.compile(r"\d(CE|PE)$")


def _normalise(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def search_instruments(instruments: list[Instrument], query: str, limit: int) -> list[Instrument]:
    """Rank exact and prefix ticker matches ahead of company-name matches."""
    needle = _normalise(query)
    if not needle:
        return []

    def score(item: Instrument) -> tuple[int, int, str]:
        ticker = _normalise(item.ticker)
        symbol = _normalise(item.symbol.split(":", 1)[-1])
        name = _normalise(item.name)
        if needle == ticker or needle == symbol:
            rank = 0
        elif ticker.startswith(needle) or symbol.startswith(needle):
            rank = 1
        elif name.startswith(needle):
            rank = 2
        elif needle in ticker or needle in symbol:
            rank = 3
        else:
            rank = 4
        return rank, len(ticker), ticker

    matches = [item for item in instruments if any(
        needle in _normalise(value) for value in (item.ticker, item.symbol, item.name)
    )]
    return sorted(matches, key=score)[:limit]


def search_option_instruments(
    catalogue: dict[str, list[OptionContract]], query: str, today: date, limit: int,
) -> list[Instrument]:
    """Find listed contracts by exact symbol or terms such as ‘NIFTY 26000 CE’."""
    needle = _normalise(query)
    terms = [term for word in query.split() if (term := _normalise(word))]
    if not terms:
        return []
    side = terms[-1] if terms[-1] in ("CE", "PE") else None

    def matches():
        for ticker, contracts in catalogue.items():
            root = _normalise(ticker)
            for contract in contracts:
                if contract.expiry < today or (side and contract.kind != side):
                    continue
                exchange, _, code = contract.symbol.upper().rpartition(":")
                strike = format(contract.strike, "g")
                symbol = _normalise(code)
                name = f"{ticker} {contract.expiry:%d %b %Y} {strike} {contract.kind}"
                if needle in (symbol, exchange + symbol):
                    relevance = 0
                else:
                    searchable = _normalise(name) + " " + exchange + symbol
                    if not all(term in searchable for term in terms):
                        continue
                    relevance = 1 if terms[0] == root or symbol.startswith(needle) else 2
                rank = (relevance, contract.expiry, contract.strike, contract.kind, contract.symbol)
                yield rank, Instrument(contract.symbol, ticker, name, "option")

    return [item for _, item in nsmallest(limit, matches(), key=lambda match: match[0])]


def search_future_instruments(instruments: list[Instrument], query: str, limit: int) -> list[Instrument]:
    """Find futures by broker symbol or terms such as ‘NIFTY DEC FUT’."""
    needle = _normalise(query)
    terms = [term for word in query.split() if (term := _normalise(word))]
    if not terms:
        return []

    def matches():
        for item in instruments:
            ticker = _normalise(item.ticker)
            code = _normalise(item.symbol.split(":", 1)[-1])
            symbol = _normalise(item.symbol)
            name = _normalise(item.name)
            if needle in (code, symbol):
                rank = 0
            elif all(term in name or term in symbol for term in terms):
                rank = 1 if terms[0] == ticker else 2
            else:
                continue
            yield rank, item

    return [item for _, item in nsmallest(limit, matches(), key=lambda match: (match[0], match[1].symbol))]
