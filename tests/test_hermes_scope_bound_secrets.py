"""A bound secret mapping copies, pickles and unpacks like a value, and its repr shows no secret.

The scope state that carries it is a value: copying or pickling it must not raise, and the repr that
logs and tracebacks print must name how many secrets it holds, never one of them.
"""

import copy
import pickle

from hermes_scope import BoundSecrets

_VALUE = "bound-secret-value-0001"


def test_bound_secrets_copy_pickle_and_unpack_like_a_value():
    bound = BoundSecrets({"API_KEY": _VALUE}, "/profiles/a")
    for clone in (copy.copy(bound), copy.deepcopy(bound), pickle.loads(pickle.dumps(bound))):
        assert clone == bound
    mapping, home = bound
    assert (mapping, home) == ({"API_KEY": _VALUE}, "/profiles/a")


def test_bound_secrets_repr_names_no_value():
    bound = BoundSecrets({"API_KEY": _VALUE}, None)
    assert _VALUE not in repr(bound)
    assert "1 names" in repr(bound)
