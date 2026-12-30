"""`sed` with an in-place option anywhere among its arguments, for the in-place-edit approval rules.

GNU sed permutes its arguments, so `sed -E -i ...`, `sed -e ... -i FILE` and `sed ... FILE -i` all edit FILE.
"""

# The arguments of one sed: a quoted string is one atom (`'s|a|b|;p'` ends nothing), and the run stops at the
# next `sed`, whose own search covers the rest. A one-line `$(...)` (not nested) or backtick span is another command's text, and a
# `#` comment or the `)` that closes the sed's own subshell ends the arguments.
_SED_ARGS = r'''(?:"[^"]*"|'[^']*'|\([^()\n]*\)|`[^`\n]*`|(?!\bsed\s|(?<=\s)#)[^\n;&|"'()`])*?'''
# -i in a cluster of flags that take no value (`-Ei`, `-ni.bak`; in `-es/i/x/` the letter is script), and
# --in-place, which is the only long option starting with "i".
_SED_IN_PLACE = rf'\bsed\b(?={_SED_ARGS}\s(?:-(?-i:[nrsuzbE]*[iI])|--i)){_SED_ARGS}'
