import pytest

from hermes_upgrade.lib.envfile import UNRESOLVED, bindings, resolved_layer


@pytest.mark.parametrize('target', ['0.22.6', '0.23.4', '0.23.5', '1.0.2'])
def test_ordered_startup_bindings(target):
    data = (b'\xef\xbb\xbfFIRST=${P}\r\nexport P=/before\r\nPIN=${P}\r\nP=/after\r\n'
            b'FALL=${MISSING:-d}\r\nBARE\r\nEMPTY=\r\n\'QUOTED\'=\'yes\'\r\n'
            b'"DOUBLE_NAME"="text\\tmore"\r\nMULTI="one\r\nP=still-value"\r\n'
            b'INVALID !\r\n\r\nLAST=${LOWER}\r\n')
    rows = [(b.name, b.raw, b.resolved, b.span) for b in bindings(data, target, {'LOWER': 'base'})]
    assert rows == [
        ('FIRST', '${P}', UNRESOLVED, (1, 1)), ('P', '/before', '/before', (2, 2)),
        ('PIN', '${P}', '/before', (3, 3)), ('P', '/after', '/after', (4, 4)),
        ('FALL', '${MISSING:-d}', 'd', (5, 5)), ('BARE', None, None, (6, 6)),
        ('EMPTY', '', '', (7, 7)), ('QUOTED', 'yes', 'yes', (8, 8)),
        ('"DOUBLE_NAME"', 'text\tmore', 'text\tmore', (9, 9)),
        ('MULTI', 'one\r\nP=still-value', 'one\r\nP=still-value', (10, 11)),
        ('LAST', '${LOWER}', 'base', (14, 14)),
    ]


def test_non_overriding_interpolation_prefers_lower_layer():
    rows = list(bindings(b'P=local\nRESULT=${P}\n', '0.23.5', {'P': 'lower'}, override=False))
    assert rows[-1].resolved == 'lower'


# SK02: the tag's resolved mapping for one layer. From 1.0.1 a bare key never erases an earlier value
# (v1.0.1/v1.0.2 hermes_cli/dotenv_parser.py:84-105 setdefault); before it, the bare key replaces it
# with None (v1.0.0 hermes_cli/env_loader.py:491-505), which the startup reader does not apply.
@pytest.mark.parametrize(('target', 'kept'),
                         [('0.23.5', None), ('1.0.0', None), ('1.0.1', 'v'), ('1.0.2', 'v')])
def test_trailing_bare_key_follows_the_tag(target, kept):
    values = resolved_layer(b'K=v\nONLY\nOTHER=x\nK\n', target)
    assert values == {'K': kept, 'ONLY': None, 'OTHER': 'x'}
    assert list(values) == ['K', 'ONLY', 'OTHER']  # a key keeps its first binding's position
    assert resolved_layer(b'K\nK=v\n', target) == {'K': 'v'}  # a later assignment always wins
