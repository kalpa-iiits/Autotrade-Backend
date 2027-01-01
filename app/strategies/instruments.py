"""Search broker-native cash and option catalogues."""

import re
from dataclasses import dataclass
from datetime import date
from heapq import nsmallest
from typing import Literal

from app.brokers.base import Instrument, OptionContract


@dataclass(frozen=True)
class OptionInstrument(Instrument):
    lot_size: int

# Arrow names NSE F&O as NFO:<root><DD><MON><YY><C|P><strike> or ...<YY>F.
_ARROW_EXPIRY = r"\d{2}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d{2}"
_ARROW_OPTION_TAIL = rf"{_ARROW_EXPIRY}(?P<arrow_side>[CP])\d+(?:\.\d+)?"
_ARROW_OPTION = rf"^(?:NFO|BFO|MCXFO):[A-Z0-9&_-]+?{_ARROW_OPTION_TAIL}$"
NIFTY_OPTION_SYMBOL = re.compile(rf"^(?:(?:NSE|NFO):NIFTY\d.*\d(?:CE|PE)|NFO:NIFTY{_ARROW_OPTION_TAIL})$")
OPTION_SYMBOL = re.compile(rf"\d(?:CE|PE)$|{_ARROW_OPTION}")
ARROW_FUTURE = re.compile(rf"^(?:NFO|BFO|MCXFO):[A-Z0-9&_-]+?{_ARROW_EXPIRY}F$")


def listed_option_side(symbol: str) -> Literal["CE", "PE"] | None:
    match = OPTION_SYMBOL.search(symbol)
    if match is None:
        return None
    return "CE" if match.group("arrow_side") == "C" or symbol.endswith("CE") else "PE"


def option_side(symbol: str) -> Literal["CE", "PE"] | None:
    if match := OPTION_SYMBOL.search(symbol):
        if side := match.group("arrow_side"):
            return "CE" if side == "C" else "PE"
    # Existing FYERS exercises and recovered symbols can expose only the side suffix.
    if symbol.partition(":")[0] not in {"BSE", "BFO", "MCXFO"}:
        if symbol.endswith("CE"):
            return "CE"
        if symbol.endswith("PE"):
            return "PE"
    return None


def pick_contract(
    contracts: list[OptionContract], kind: str, spot: float, itm_points: float, today: date,
) -> OptionContract | None:
    """The `kind` option `itm_points` in the money (strike below the index for a call, above it
    for a put), on the nearest expiry on or after today. The listed strike closest to that target;
    a tie goes to the deeper in-the-money one."""
    expiries = sorted({c.expiry for c in contracts if c.kind == kind and c.expiry >= today})
    if not expiries:
        return None
    chain = [c for c in contracts if c.kind == kind and c.expiry == expiries[0]]
    target = spot - itm_points if kind == "CE" else spot + itm_points
    deeper = 1 if kind == "CE" else -1  # lower strikes are deeper for calls, higher for puts
    return min(chain, key=lambda c: (abs(c.strike - target), deeper * c.strike))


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
                yield rank, OptionInstrument(contract.symbol, ticker, name, "option", contract.lot)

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
