"""``prompt.btw`` admits the desktop pet's persona flag; ``prompt.background`` does not.

``validate_params`` only reports ``extra_forbidden`` keys by design (value/type checks belong to
the handler), so the contract boundary tested here is key admission, not value validation.
"""

from tui_gateway.contracts.registry import METHODS, validate_params


def test_btw_admits_pet_persona_and_background_refuses_it():
    base = {"session_id": "s1", "text": "quick question"}
    assert validate_params(METHODS["prompt.btw"], {**base, "persona": "pet"})[1] is None
    assert validate_params(METHODS["prompt.btw"], base)[1] is None
    assert validate_params(METHODS["prompt.background"], {**base, "persona": "pet"})[1] is not None
