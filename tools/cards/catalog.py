"""Every card type there is. Importing this module registers them; a new type adds its import here."""

from tools.cards import grant
from tools.cards.model import CARDS

__all__ = ["CARDS", "grant"]
