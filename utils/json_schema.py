"""JSON Schema validation that reads decimal steps the way people write them."""

from fractions import Fraction
from functools import cache
import math
from typing import Any


def _exact_multiple_of(validator: Any, step: Any, instance: Any, _schema: Any):
    """``multipleOf`` on the written decimals. ``jsonschema`` divides floats, so ``19.99`` is refused by
    ``multipleOf: 0.01`` (the quotient is 1998.9999999999998) although it is exactly 1999 cents."""
    from jsonschema.exceptions import ValidationError  # type: ignore[import-untyped]  # health: allow PLC0415 -- optional dep
    if not validator.is_type(instance, "number"):
        return
    if not math.isfinite(instance) or Fraction(str(instance)) % Fraction(str(step)):
        yield ValidationError(f"{instance!r} is not a multiple of {step}")


@cache
def _with_exact_steps(validator_cls: Any) -> Any:
    from jsonschema.validators import extend  # type: ignore[import-untyped]  # health: allow PLC0415 -- optional dep
    return extend(validator_cls, {"multipleOf": _exact_multiple_of})


def schema_validator_class(schema: Any) -> Any:
    """The validator class for *schema*'s dialect, with exact ``multipleOf``. ImportError without ``jsonschema``."""
    from jsonschema.validators import validator_for  # type: ignore[import-untyped]  # health: allow PLC0415 -- optional dep
    return _with_exact_steps(validator_for(schema))
