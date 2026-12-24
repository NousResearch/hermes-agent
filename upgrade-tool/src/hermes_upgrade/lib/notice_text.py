"""Catalogue notice templates accept only exact integers, not general Python formatting."""

import re
from collections.abc import Mapping

# Braces not enclosing a bare identifier are literal; doubled braces stay literal too.
_FIELD = re.compile(r'(?<!\{)\{([A-Za-z_][A-Za-z_0-9]*)\}(?!\})')


def template_names(text: str) -> frozenset[str]:
    return frozenset(_FIELD.findall(text))


def render_notice(text: str, values: Mapping[str, int]) -> str:
    if not isinstance(values, Mapping) or values.keys() != template_names(text):
        raise ValueError('notice integer names do not match the template')
    if any(type(value) is not int for value in values.values()):
        raise ValueError('notice substitutions must be exact integers')
    return _FIELD.sub(lambda match: str(values[match[1]]), text)
