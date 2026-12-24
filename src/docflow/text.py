"""Text that is safe to store and show: file names and documents are untrusted input."""

import os
import re
from decimal import Decimal
from pathlib import Path

# Control characters except tab and newline; ESC and C1 codes would drive the terminal.
# U+FFFE, U+FFFF and lone surrogates cannot be written to XML or UTF-8.
_UNPRINTABLE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\ufffe\uffff\ud800-\udfff]")


def printable(text: str) -> str:
    return _UNPRINTABLE.sub("", text)


def amount(value: Decimal, places: int = 2) -> str:
    """13 568,52 with a no-break space; more decimals only if the value has them."""
    exact = max(places, len(f"{value:f}".partition(".")[2].rstrip("0")))
    return f"{value:,.{exact}f}".replace(",", "\u00a0").replace(".", ",")


def path_text(path: Path | str) -> str:
    """Linux allows any bytes in a file name; what is not UTF-8 is shown as \\xd0."""
    return os.fsencode(path).decode("utf-8", "backslashreplace")
