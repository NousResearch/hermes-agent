"""Run from the candidate root via python -m evals.evo_redact.bench /trusted/base/checkout."""
import argparse
import importlib.util
import random
import statistics
import string
import time
from pathlib import Path

from agent import redact


def load_base(root):
    # Only the old module is loaded. Its unchanged imports are taken from
    # the candidate tree, including the old spaced config scanner.
    spec = importlib.util.spec_from_file_location('agent._reference', root / 'agent/redact.py')
    if not spec or not spec.loader:
        raise ValueError('missing baseline')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(base, rng):
    alphabet = string.ascii_letters + string.digits + '_.- =:\t\n'
    words = ('key', 'password', 'pw', 'pass', 'auth', 'token', 'secret', 'credential', 'cookie',
             'password'.replace('s', 'ſ'), 'x', 'n', 'score', 'status', 'clock', 'count')
    for i in range(10000):
        prefix = ''.join(rng.choices(alphabet, k=rng.randrange(60)))
        name = rng.choice(words)
        if rng.getrandbits(1):
            name = name.upper()
        text = prefix + name + rng.choice(('=', ' = ', ': ', '_ID=')) + 'synthetic-value-' + str(i)
        options = dict(force=bool(i & 1), file_read=bool(i & 2), secret_file=bool(i & 4))
        if base.redact_credential_shapes(text, **options) != redact.redact_credential_shapes(text, **options):
            raise AssertionError(f'parity failed at generated case {i}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    root = parser.parse_args().base
    base = load_base(root)
    rng = random.Random(302)
    check(base, rng)
    print('10000 generated comparisons passed')
    source = (root / 'tools/results.py').read_text(encoding='utf-8')
    for label, text in [('progress', 'line42 val=128 ' * 4000), ('source', source),
                        ('unicode', '进度=10\n' * 4000), ('mixed', 'status=ok\n' * 2000 + 'APP_PASSWORD=synthetic-value-12345'),
                        ('short', 'done=4 total=8')]:
        functions = [base.redact_derived_text, redact.redact_derived_text]
        if functions[0](text) != functions[1](text):
            raise AssertionError(label)
        ratios = []
        for _ in range(21):
            times = [0., 0.]
            for arm in rng.sample([0, 1], 2):
                start = time.perf_counter()
                for _ in range(300 if label == 'short' else 1):
                    functions[arm](text)
                times[arm] = time.perf_counter() - start
            ratios.append(times[0] / times[1])
        print(label, 'median speedup', statistics.median(ratios))


if __name__ == '__main__':
    main()
