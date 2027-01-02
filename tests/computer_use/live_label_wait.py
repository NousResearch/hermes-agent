"""Opt-in GTK regression. Run once per case in a disposable X11 seat with an
isolated session bus, empty HOME, capture_after_mode: ax and HERMES_INTERACTIVE=1.
Pass the case name (ready, missing, partial, renamed). Requires system PyGObject.
"""
import json
import os
import subprocess
import sys
import time

from tools.computer_use import tool
from tools.computer_use.cua_backend import CuaDriverBackend


_FIXTURE = """
import gi, sys
gi.require_version('Gtk', '3.0')
from gi.repository import GLib, Gtk
window = Gtk.Window(title='Label wait fixture')
window.set_default_size(500, 240)
button = Gtk.Button(label='Start')
window.add(button)

def clicked(button):
    print(button.get_label(), flush=True)
    button.set_label('Loading Ready')
    if sys.argv[1] == 'renamed':
        window.set_title('Other document')
    if sys.argv[1] != 'partial':
        GLib.timeout_add(900, lambda: button.set_label('Ready'))

button.connect('clicked', clicked)
window.show_all()
Gtk.main()
"""


def run(case):
    backend = CuaDriverBackend()
    backend.prepare_notebook()
    with subprocess.Popen(['/usr/bin/python3', '-c', _FIXTURE, case], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, text=True, encoding='utf-8') as app:
        try:
            backend.start()
            for _ in range(50):
                tool._do_program(backend, 'program', {'code': 'shot()'}, lambda: None, 'fixture')
                if (backend.notebook.target or {}).get('pid') == app.pid:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError('Fixture is not the active target')
            target = dict(backend.notebook.target)
            for mode in ('background', 'foreground'):
                opts = {'code': f"bind({app.pid},{target['window_id']})", 'delivery_mode': mode}
                result = json.loads(tool._do_program(backend, 'program', opts, lambda: None, 'fixture'))
                assert result['raised'] == (mode == 'foreground') and backend.notebook.target == target
            label = 'Missing' if case == 'missing' else 'Ready'
            code = f'live(function*(){{click(150,100); yield refresh("{label}"); click(150,100)}})'
            opts = {'code': code, 'delivery_mode': 'foreground', 'capture_after': False}
            result = json.loads(tool._do_program(backend, 'program', opts, lambda: None, 'fixture'))
            assert result['ok'] is (case == 'ready'), result
            assert result['completed'] == (2 if case == 'ready' else 1), result
            time.sleep(0.2)  # health: allow HX013 -- observe late unwanted clicks after the receipt
        finally:
            app.terminate()
            events = app.communicate(timeout=5)[0].splitlines()
            backend.stop()
        assert events == (['Start', 'Ready'] if case == 'ready' else ['Start']), events
        print(case, events, result.get('error'))


if __name__ == '__main__':
    if os.environ.get('HERMES_PRIVATE_X11_FIXTURE') != '1' or sys.argv[1:] not in (
            ['ready'], ['partial'], ['missing'], ['renamed']):
        raise SystemExit('Use a private X11 fixture seat and select a case')
    tool.set_approval_callback(lambda *_args, **_kwargs: 'once')
    run(sys.argv[1])
