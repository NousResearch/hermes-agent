"""Dangerous-command detection behind the approval gate. Imports nothing from ``approval`` outside this folder.

- ``patterns``: normalization, tokenizing and the pattern tables; the entry point the gate calls.
- ``wrappers``: command-position normalization for the hardline floor.
- ``parser_budget``: work bounds for the shell scanners and the budgeted lexer.
- ``shell_tokens``: the span-keeping shell word lexer.
- ``shell_heredoc``: heredoc masking for shell-command scanners.
- ``quoted_newlines``: quote-aware newline masking.
- ``quote_preserving``: normalization that keeps escapes and quotes, for the quote-aware passes.
- ``variant_passes``: payload and command-word passes, for the shell's and the escape-stripped reading.
- ``ansi_c``: rewrites bash/zsh ANSI-C quoting into plain single quotes.
- ``env_split``: the GNU ``env -S`` projection.
- ``deny_projection``: the executable projections the ``approvals.deny`` matcher reads.
- ``home_fold``: folds the user home and ``HERMES_HOME`` to ``~/`` and ``~/.hermes/``.
- ``hermes_store``: shell-path patterns for the Hermes home and its protected stores.
- ``grep_spans``: quoted grep operand spans (inert data, not commands).
- ``config_set``: the ``hermes config set|unset`` approval-policy pattern.
- ``fetch_exec``: download-then-run detection.
- ``pipe_launchers``: the launcher option table for the pipe-to-shell rule.
- ``git_options``: git global-option grammar for the destructive-git rules.
- ``powershell_options``: the option walk that finds PowerShell's ``-EncodedCommand`` spellings.
- ``self_repo_guard``: git operations that can rewrite the checkout backing this process.
- ``remote_vcs``: remote repository writes (merge, release, repository, secret and workflow administration, ``gh api`` write, default-branch push) refused with nobody present.
- ``applescript``: AppleScript / JXA (``osascript``) classification.
- ``windows_hardline``: Windows hardline rules.
- ``wmic``: the ``wmic shadowcopy delete`` matcher.
- ``sudo_stdin``: the sudo stdin guard (``sudo -S`` with no profile ``SUDO_PASSWORD``).
- ``variation_selectors``: the hidden variation-selector matcher.
"""
from hermes_agent.compat.loaded_modules import rebind_loaded_modules

rebind_loaded_modules(__name__)
