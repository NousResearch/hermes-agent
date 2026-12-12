"""A complete two-target registry run through the production CLI, including crash tests."""

import sys
from contextlib import contextmanager
from dataclasses import replace

from hermes_upgrade import cli, migrations
from hermes_upgrade.engine.api import Hold, Notice
from hermes_upgrade.passes.api import Binding, Pass, Registry, Slot, Variant


@contextmanager
def document(ctx, member, write, machine):
    yield int(member.home.read_text(member.key)), None


def pending(value, state):
    return value < int(state.target.split('.')[-1])


def advance(value, state):
    if pending(value, state):
        state.ctx.progress(63, 100)
        state.home.write_text(state.key, state.target.split('.')[-1])
        state.ctx.owe('files', 'refresh')
        if state.home.exists('broken.json'):
            state.ctx.owe('damaged', 'broken.json: invalid JSON')


TOY = Registry(
    {v: {'counter': (Slot('advance', None, '0.20.1'),)} for v in ('0.20.1', '0.20.2')},
    {'counter': Pass('counter', 'each-home', 'text', 'fixed', 'counter')},
    {'counter': Binding(document)},
    [Variant('advance', '0.20.1', pending, run=advance)],
)


def chain(*, externals=()):
    notice = Notice('notify', 'each-home', 'network', 'sync', applies=lambda home: True)
    hold = Hold('config.yaml', lambda h: 'invalid YAML' if h.read_text('config.yaml') == '[' else None)
    def steps(target):
        step, = TOY.steps(target)

        def apply(ctx):
            step.apply(ctx)
            for external in externals:
                ctx.external(external.id).write_bytes(ctx.target.encode())

        return (replace(step, apply=apply),) if externals else (step,)

    return tuple(
        replace(m, steps=steps(m.target), notices=(notice,), holds=(hold,), externals=externals)
        if m.target in TOY.plans
        else m
        for m in migrations.MIGRATIONS
    )


if __name__ == '__main__':
    migrations.MIGRATIONS = chain()
    raise SystemExit(cli.main(sys.argv[1:], coverage=TOY.coverage))
