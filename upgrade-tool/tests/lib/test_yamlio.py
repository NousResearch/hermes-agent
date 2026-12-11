from pathlib import Path

import pytest

from hermes_upgrade.lib import yamlio as y


@pytest.mark.parametrize('tag', ['v0.22.0', 'v1.0.2'])
def test_release_template(tag: str) -> None:
    src = (Path(__file__).parent / 'fixtures' / f'{tag}.yaml').read_bytes().decode()
    d = y.load(src, reader='ruamel-1.1', duplicates='reject')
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
    assert y.to_plain(y.load('single scalar')) == 'single scalar'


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

# PyYAML 6.0.3 resolver.py / SafeConstructor, ruamel.yaml 0.18.16 implicit_resolvers.
@pytest.mark.parametrize('reader', ['pyyaml-1.1', 'ruamel-1.1'])
@pytest.mark.filterwarnings('ignore::ruamel.yaml.error.MantissaNoDotYAML1_1Warning')
def test_release_scalars(reader):
    from datetime import date, datetime

    modern = reader == 'ruamel-1.1'
    cases = [('yes', True), ('NO', False), ('On', True), ('OFF', False),
             ('y', True if modern else 'y'), ('N', False if modern else 'N'),
             ('._3', 0.3 if modern else '._3'), ('+_7', 7 if modern else '+_7'),
             ('010', 8), ('1:30', 90), ('~', None), ('1:30.5', 90.5),
             ('1e3', 1000.0 if modern else '1e3'), ('2.0e3', 2000.0 if modern else '2.0e3'),
             ('2.0e+3', 2000.0), ('2020-01-02', date(2020, 1, 2)),
             ('2020-01-02T03:04:05.1234567', datetime(2020, 1, 2, 3, 4, 5, 123457 if modern else 123456))]
    for spelling, expected in cases:
        src = f'\ufeffv: {spelling} # unchanged\r\nw: old'
        d = y.load(src, reader=reader)
        actual = y.get(d, ('v',))
        assert type(actual) is type(expected) and actual == expected
        assert y.dump(d) == src
        y.set_value(d, ('w',), spelling)
        out = y.dump(d)
        assert out.startswith(src.split('old')[0]) and not out.endswith('\n')
        assert y.get(y.load(out, reader=reader), ('w',)) == spelling


@pytest.mark.parametrize('src,kind', [('', 'empty'), ('  # comment\r', 'comments'), ('~', 'null'),
                                      ('[1]', 'sequence'), ('no', 'scalar'), ('a: yes', 'mapping')])
def test_document_kind(src, kind):
    d = y.load(src)
    assert d.kind == kind and y.dump(d) == src


def test_interleaved_duplicates():
    from hermes_upgrade.engine.api import UpgradeError

    src = 'nested:\r  b:  [1,2]\r  a: first\r  b:   [3,4]\r  a: last\r'
    with pytest.raises(y.DuplicateKeyError, match=r'nested.b.*line 4') as err:
        y.load(src, duplicates='reject')
    assert isinstance(err.value, (ValueError,)) and isinstance(err.value, UpgradeError)
    d = y.load(src, duplicates='last-wins')
    y.set_value(d, ('nested', 'a'), 'changed')
    assert y.dump(d) == src.replace('last', 'changed')
    y.delete(d, ('nested', 'a'))
    assert y.dump(d) == 'nested:\r  b:  [1,2]\r  b:   [3,4]\r'

@pytest.mark.parametrize('reader', ['pyyaml-1.1', 'ruamel-1.1'])
def test_generated_yaml_envelopes(reader):
    import random

    gen = random.Random(343)

    def ending():
        return gen.choice(['\r', '\n', '\r\n'])

    for _ in range(60):
        source = gen.choice(['\ufeff', '']) + '# prelude' + ending()
        for i in range(gen.randrange(1, 7)):
            value = gen.choice(['010', 'ON', 'y', '1:30', 'FALSE', 'null', '~', "'012'", '"Yes"'])
            source += f'key_{i}:   {value}   # note' + ending()
        source += 'change: initial' + gen.choice(['', ending()])
        doc = y.load(source, reader=reader)
        assert y.dump(doc) == source
        y.set_value(doc, ('change',), 'updated')
        assert y.dump(doc) == source.replace('initial', 'updated')


def test_yaml_directive_respects_reader():
    source = '%YAML 1.2\n---\na: yes\nb: old\n'
    for reader, value in [('ruamel-1.1', 'yes'), ('pyyaml-1.1', True)]:
        doc = y.load(source, reader=reader)
        assert y.get(doc, ('a',)) == value
        y.set_value(doc, ('b',), 'new')
        assert y.dump(doc) == source.replace('old', 'new')

def test_edited_scalar_preserves_unusual_surroundings():
    src = 'flag:    old   # keep this\n' + 'layout: [ yes,\n          010, no ]\n'
    doc = y.load(src)
    y.set_value(doc, ('flag',), 'older')
    assert y.dump(doc) == src.replace('old', 'older')


def test_merge_and_literal_merge_name_are_distinct():
    doc = y.load('base: &b {k: 1}\nobj: {<<: *b, "<<": text}', duplicates='reject')
    assert y.get(doc, ('obj',)) == {'k': 1, '<<': 'text'}

@pytest.mark.parametrize('reader', ['pyyaml-1.1', 'ruamel-1.1'])
def test_set_values_survive_reader(reader):
    for value in [False, 1, 0.000000001, 'on', '010', '1e3', 'n', None, ['yes', True]]:
        doc = y.load('a: 1\nflag: off\n', reader=reader)
        y.set_value(doc, ('a',), value)
        text = y.dump(doc)
        assert '%YAML' not in text and 'flag: off\n' in text
        actual = y.get(y.load(text, reader=reader), ('a',))
        assert type(actual) is type(value) and actual == value
