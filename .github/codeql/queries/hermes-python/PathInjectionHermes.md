# Uncontrolled data used in path expression

A file path built from user-controlled data can let an attacker read or write files outside the intended directory, for example with `../` segments or an absolute path.

This is the repository's version of `py/path-injection`. It knows that `hermes_cli.profiles.get_profile_dir` and `hermes_cli.kanban_db._normalize_board_slug` validate a name against an anchored pattern, and it does not report the spot-editor save route (`fs_write_text`), which writes a caller-chosen path by design.

## Recommendation

Resolve a profile or board name through the validating helper and use the value it returns. For any other path component, check it against an allowlist or an anchored pattern, or resolve the final path and confirm it is inside the intended root, before using it.

## Example

The first function uses the caller's text as a path component. The second resolves it through the validating helper.

```python
def read_notes_bad(profile: str) -> str:
    return (root / "profiles" / profile / "notes.md").read_text()


def read_notes_good(profile: str) -> str:
    return (get_profile_dir(profile) / "notes.md").read_text()
```

## References

* OWASP: [Path Traversal](https://owasp.org/www-community/attacks/Path_Traversal).
* Common Weakness Enumeration: [CWE-22](https://cwe.mitre.org/data/definitions/22.html).
