"""A person at a client that draws the Connect card, for tests that go through ``manage_connections``.

``Person(run("linear", TOKEN="x"), skip("figma"), CONTINUE)`` presses in that order, each as soon as the card offers
it. Pass it as ``card_channel``.
"""

import threading

from tools.cards.connect import RUN, SAID, SAY, SKIP, field_id
from tools.cards.connect import CONTINUE as _CONTINUE

CONTINUE = (_CONTINUE, {})


def run(name, **values):
    return f"{RUN}:{name}", {field_id(key, name): value for key, value in values.items()}


def skip(name):
    return f"{SKIP}:{name}", {}


def say(text):
    return SAY, {SAID: text}


class Person:
    def __init__(self, *presses, on_shown=lambda data: None, delay=0.01):
        self.presses, self.on_shown, self.delay = list(presses), on_shown, delay
        self.shown, self.updates = [], []
        self._question = None

    def __call__(self):
        return self

    @property
    def first(self):
        """The card's data as it was first shown."""
        return self.shown[0]["card"]["data"]

    def ask(self, request, on_answer):
        self.shown.append(request)
        self._question = (request, on_answer)
        self.on_shown(request["card"]["data"])
        self._press_next()
        return self._withdraw

    def draws(self, _card_type):
        return True

    def send(self, event, payload):
        if event == "card.update":
            self.updates.append(payload)

    def press(self, *presses):
        self.presses.extend(presses)
        self._press_next()

    def _withdraw(self, _reason):
        self._question = None

    def _press_next(self):
        question = self._question
        if question is None or not self.presses:
            return
        request, on_answer = question
        if self.presses[0][0] in [action["id"] for action in request["view"]["actions"]]:
            self._question = None
            action, values = self.presses.pop(0)
            answer = {"rev": request["rev"], "action": action, "values": values}
            timer = threading.Timer(self.delay, on_answer, (answer,))
            timer.daemon = True
            timer.start()
