"""What a skill install prints, as plain text for a client that draws its own frames."""

import io

from rich.console import Console
from rich.panel import Panel


class InstallReport(Console):
    """Console for ``do_install`` that keeps each printed line whole, whatever its length: the client wraps
    to its own width, which is not known here."""

    def __init__(self) -> None:
        super().__init__(file=io.StringIO(), width=100, soft_wrap=True, color_system=None, emoji=False)

    def print(self, *objects, **kwargs) -> None:
        # A panel is drawn to a fixed width: long lines would be cut and a narrower client would break
        # its border. Its title and text say the same.
        flat = []
        for item in objects:
            flat += [item.title or "", item.renderable] if isinstance(item, Panel) else [item]
        super().print(*flat, **({"sep": "\n", **kwargs} if len(flat) > len(objects) else kwargs))

    def text(self) -> str:
        return self.file.getvalue().strip()
