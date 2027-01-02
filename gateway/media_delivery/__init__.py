"""Media delivery policy. ``prose_paths`` decides which files a reply may attach by merely naming their path."""

from .prose_paths import WITHHELD_LOG, bare_path_withheld

__all__ = ["WITHHELD_LOG", "bare_path_withheld"]
