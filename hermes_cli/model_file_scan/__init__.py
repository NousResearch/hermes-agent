"""Static checks on local model files, made before a model is used. Nothing here loads or runs a model.

- ``findings``: result types and the wording every surface shares
- ``text_rules``: what is suspicious in a chat template or Modelfile
- ``gguf``: GGUF structure, embedded templates, bytes outside the tensor data
- ``pickles``: imports named by pickle-based checkpoints, read as opcodes
- ``folder``: code, programs and configs shipped beside the weights; walks a folder
- ``reference``: comparing a template with the official one
- ``locate``: which file on disk a configured model name refers to
- ``startup``: the warning an agent shows before it uses a local model
- ``command``: ``hermes security scan-model``

A pattern scanner is a review aid, not a boundary (``SECURITY.md`` §2.4), and it says nothing about
what the weights were trained to do.
"""

from hermes_cli.model_file_scan.findings import FileScan, Finding, Severity
from hermes_cli.model_file_scan.folder import scan_path

__all__ = ["FileScan", "Finding", "Severity", "scan_path"]
