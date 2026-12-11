"""Deterministic rendering for the first pilot's English USD amounts."""

from decimal import Decimal
import re

from .models import SemanticSpec


USD = re.compile(
    r"\$(?P<amount>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<cents>\d{2}))?(?!\d|[.,]\d)",
    re.ASCII,
)
SMALL = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
)
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _number(value: int) -> str:
    if value < 20:
        return SMALL[value]
    for unit, name in ((1000, " thousand"), (100, " hundred"), (10, "")):
        count, remainder = divmod(value, unit)
        if count:
            prefix = _number(count) + name if name else TENS[count]
            return f"{prefix} {_number(remainder)}" if remainder else prefix
    raise AssertionError("unreachable number")


def render_usd(semantic: SemanticSpec) -> tuple[Decimal, str, str]:
    """Return the numeric value, the label representation and its spoken form."""
    if semantic.value.get("currency") != "USD":
        raise ValueError("amount_currency_unsupported")
    raw = semantic.value.get("amount", "")
    if not isinstance(raw, str) or not re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,2})?", raw):
        raise ValueError("amount_value_invalid")
    amount = Decimal(raw)
    dollars, cents = divmod(int(amount * 100), 100)
    label = f"${dollars:,}" if not cents else f"${dollars:,}.{cents:02d}"
    spoken = f"{_number(dollars)} {'dollar' if dollars == 1 else 'dollars'}"
    if cents:
        spoken += f" and {_number(cents)} {'cent' if cents == 1 else 'cents'}"
    return amount, label, spoken
