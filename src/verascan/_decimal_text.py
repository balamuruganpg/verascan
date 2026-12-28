"""Context-independent spelling of numbers on report surfaces."""

from __future__ import annotations

from decimal import Context, Decimal
from typing import Any

# ``str(Decimal)`` follows the ambient context's ``capitals`` setting, so a
# caller's ``capitals=0`` would turn the locked ``1E-300`` into ``1e-300``.
# ``Context.to_sci_string`` reads only this private context's ``capitals``.
# It does not round, consult the caller's context, or signal a flag.
_SCIENTIFIC = Context(capitals=1)


def decimal_text(value: Decimal) -> str:
    """Return the default-context scientific spelling of *value*."""
    return _SCIENTIFIC.to_sci_string(value)


def number_text(value: Any) -> str:
    """Spell a report number. Only a Decimal depends on the ambient context."""
    return decimal_text(value) if isinstance(value, Decimal) else str(value)
