"""The committed SDK reference page matches what the package says about itself."""

import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def test_sdk_reference_page_is_current():
    spec = importlib.util.spec_from_file_location("gen_sdk_docs", _ROOT / "scripts" / "gen_sdk_docs.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    assert gen.check() == 0, "run scripts/gen_sdk_docs.py and commit the page"
