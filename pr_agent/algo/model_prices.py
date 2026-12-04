"""Estimated USD cost of one AI call, priced from the host's ``config.model_prices`` table."""

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation

_TOKENS_PER_PRICE_UNIT = Decimal(1_000_000)


def _as_rate(value) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        rate = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return rate if rate.is_finite() and rate >= 0 else None


def _find_entry(model: str, prices: Mapping) -> Mapping | None:
    if model in prices:
        entry = prices[model]
    else:
        short_name = model.rsplit("/", 1)[-1]
        matches = [key for key in prices if str(key).rsplit("/", 1)[-1] == short_name]
        if len(matches) != 1:
            return None
        entry = prices[matches[0]]
    return entry if isinstance(entry, Mapping) else None


def _tier_rates(entry: Mapping, tier_above: bool) -> dict[str, Decimal] | None:
    """Rates in USD per million tokens. A tier rate missing from the entry keeps the base rate."""
    rates = {}
    for name in ("input", "output", "cache_read"):
        base = _as_rate(entry.get(name))
        if name in entry and base is None:
            return None
        rates[name] = base
    if rates["input"] is None or rates["output"] is None:
        return None
    if rates["cache_read"] is None:
        # Without a cache_read price, cache reads are billed at the input rate.
        rates["cache_read"] = rates["input"]
    for name in list(rates):
        above = entry.get(f"{name}_above")
        if above is None:
            continue
        above_rate = _as_rate(above)
        if above_rate is None:
            return None
        if tier_above:
            rates[name] = above_rate
    return rates


def price_call(
    model: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int,
    prices: Mapping,
) -> Decimal | None:
    """Return the USD cost of one call, or None when the model has no usable price entry.

    ``prompt_tokens`` includes ``cache_read_tokens``: cache reads are billed at ``cache_read`` and the
    rest of the prompt at ``input``. The ``*_above`` rates apply when the prompt exceeds ``above_tokens``.
    """
    if not model or not isinstance(prices, Mapping):
        return None
    entry = _find_entry(model, prices)
    if entry is None:
        return None
    threshold = _as_rate(entry.get("above_tokens"))
    if entry.get("above_tokens") is not None and threshold is None:
        return None
    tier_above = threshold is not None and prompt_tokens > threshold
    rates = _tier_rates(entry, tier_above)
    if rates is None:
        return None
    prompt_tokens = max(prompt_tokens, 0)
    cached = min(max(cache_read_tokens, 0), prompt_tokens)
    cost = (
        (prompt_tokens - cached) * rates["input"]
        + cached * rates["cache_read"]
        + max(completion_tokens, 0) * rates["output"]
    )
    return cost / _TOKENS_PER_PRICE_UNIT
