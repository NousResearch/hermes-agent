"""`CliContext.imports`: a reviewed plugin's writes into the profiles it imports into.

- `host`: the gate, and the calls of one CLI command in the process that owns the profiles.
- `target`: one profile's persona, memories and settings.
- `skills`: list and install a profile's skills.
- `facade`: what the plugin holds, in this process or in the plugin host.
"""

from .facade import Imports
from .host import open_imports

__all__ = ["Imports", "open_imports"]
