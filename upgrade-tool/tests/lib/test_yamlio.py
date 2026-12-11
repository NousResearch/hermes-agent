from pathlib import Path

import pytest

from hermes_upgrade.lib import yamlio as y


@pytest.mark.parametrize('tag', ['v0.22.0', 'v1.0.2'])
def test_release_template(tag: str) -> None:
    src = (Path(__file__).parent / 'fixtures' / f'{tag}.yaml').read_bytes().decode()
    d = y.load(src)
    assert y.dump(d) == src
    first = next(k for k, v in y.to_plain(d).items() if type(v) is int)
    before = y.get(d, (first,))
    y.set_value(d, (first,), before + 1)
    lines, changed = src.splitlines(), y.dump(d).splitlines()
    assert len(lines) == len(changed)
    assert [a for a, b in zip(lines, changed, strict=True) if a != b] == [
        next(line for line in lines if line.startswith(first + ':'))]


@pytest.mark.parametrize('spaces', ['', '  ', '    '])
def test_layout(spaces: str) -> None:
    src = ("# prelude\n\nitems:\n" + spaces + "- one\n" + spaces + "- two\n"
           "flow: {a: 'one', b: [1, 2]}\nlong: " + 'abc ' * 60 + '\n' +
           'single: \'hi\'   # attached\ndouble: "hi"\nblock: |\n    one\n    two\n'
           'anchored: &a [1, 2]\nalias: *a\nempty:   # null\nkey:')
    d = y.load(src)
    assert y.dump(d) == src
    assert y.get(d, ('empty',)) is None and y.has(d, ('key',))
    y.set_value(d, ('single',), 'ok')
    assert y.dump(d) == src.replace("'hi'", "'ok'")


def test_edit_paths() -> None:
    d = y.load('# lead\na: 1 # inline\nb: 2\n')
    assert y.rename(d, ('a',), ('z',))
    assert y.dump(d) == '# lead\nz: 1 # inline\nb: 2\n'
    y.insert_after(d, ('z',), 'new', 3)
    assert list(y.to_plain(d)) == ['z', 'new', 'b']
    y.set_value(d, ('nested', 'v'), 'one')
    assert y.rename(d, ('nested', 'v'), ('nested2', 'w'))
    assert y.delete(d, ('new',)) and not y.delete(d, ('new',))
    assert not y.rename(d, ('missing',), ('z',))
    assert y.to_plain(y.load(y.dump(d))) == {'z': 1, 'b': 2, 'nested': {}, 'nested2': {'w': 'one'}}
    assert y.get(d, ('absent',), 3) == 3


def test_edit_in_normalized_region() -> None:
    src = 'before:  [1,2]\na:    old  # attached\nafter:  [3,4]\n'
    d = y.load(src)
    y.set_value(d, ('a',), 'new')
    assert y.dump(d) == src.replace('old', 'new')
    y.insert_after(d, ('a',), 'new_key', 'new_value')
    out = y.dump(d)
    assert out.startswith('before:  [1,2]\n') and out.endswith('after:  [3,4]\n')
    assert y.get(y.load(out), ('new_key',)) == 'new_value'


def test_replace_flow_collection_retains_flow() -> None:
    d = y.load('a: [1,2]\nb: tail\n')
    y.set_value(d, ('a',), [1, 3])
    assert y.dump(d) == 'a: [1,3]\nb: tail\n'


def test_created_collections_are_editable() -> None:
    d = y.load('# prelude only')
    y.set_value(d, ('a',), {'nested': [1, 2]})
    y.set_value(d, ('a', 'more'), None)
    assert y.to_plain(y.load(y.dump(d))) == {'a': {'nested': [1, 2], 'more': None}}
    assert y.dump(d).startswith('# prelude only\n')
    assert y.to_plain(y.load('- "a"\n- b\n')) == ['a', 'b']
    with pytest.raises(TypeError):
        y.set_value(d, ('a', 'nested', 'x'), 0)
    with pytest.raises(KeyError):
        y.rename(d, ('a', 'more'), ('a', 'nested'))
    with pytest.raises(ValueError):
        y.load('single scalar')


@pytest.mark.parametrize('offset', [0, 2, 4])
def test_new_subtree_uses_existing_indentation(offset: int) -> None:
    pad = ' ' * offset
    src = f'section:\n    key: abc\nitems:\n{pad}- x\n'
    d = y.load(src)
    y.set_value(d, ('extra',), {'sub': 'ok'})
    y.set_value(d, ('more',), ['x'])
    assert y.dump(d) == src + f'extra:\n    sub: ok\nmore:\n{pad}- x\n'


def test_yaml_boolean_and_duplicate_merges() -> None:
    src = 'a: &yes true\nb: *yes\nleft: &l {x: 1}\nright: &r {x: 2}\nm:\n  <<: *l\n  <<: *r\n'
    d = y.load(src)
    assert d.had_duplicate_keys and y.dump(d) == src
    assert y.to_plain(d)['b'] is True and y.get(d, ('m', 'x')) == 2


def test_delete_all_duplicate_declarations_preserves_neighbour() -> None:
    src = 'before:  [1,2]\na: first\na: last\nb: x\nb: y\n'
    d = y.load(src)
    assert y.delete(d, ('a',)) and y.dump(d) == 'before:  [1,2]\nb: x\nb: y\n'


def test_duplicate_last_wins() -> None:
    src = 'nested:\n  a: first\n  a: last\n'
    d = y.load(src)
    assert d.had_duplicate_keys and y.dump(d) == src
    assert y.to_plain(d) == {'nested': {'a': 'last'}}
    y.set_value(d, ('nested', 'a'), 'updated')
    assert y.get(y.load(y.dump(d)), ('nested', 'a')) == 'updated'
