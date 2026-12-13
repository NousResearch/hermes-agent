"""Child-side capture of the worker's bounded-restart WARNING (t_62260c49).

The patience wait logs exactly one WARNING when it succeeds; the parent tests assert
that count from this dedicated file, independent of whatever the child process's root
logger happens to be configured to.
"""
import logging


class WaitWarnings(logging.Handler):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def emit(self, record):
        text = record.getMessage()
        if 'owner connection waited' in text:
            with open(self.path, 'a', encoding='utf-8') as handle:
                handle.write(text + '\n')


def install(path):
    logging.getLogger('agent.runtime_session_store').addHandler(WaitWarnings(path))
