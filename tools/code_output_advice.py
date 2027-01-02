"""Paging instructions for saved execute_code output."""
from tools.results import get_max_line_length


def saved_output_advice(path: str, text: str | None = None) -> str:
    """Keep the usual advice unless line-based paging loses part of the output."""
    advice = f'page it with read_file(path="{path}", offset=...) instead of re-running.'
    width = get_max_line_length()
    if text is None:
        try:
            with open(path, encoding="utf-8-sig", errors="replace") as fh:
                while line := fh.readline(width + 1):
                    if len(line.removesuffix("\n")) > width:
                        break
                else:
                    return advice
        except OSError:
            return advice
    else:
        start = 0
        while (end := text.find("\n", start)) >= 0:
            if end - start > width:
                break
            start = end + 1
        else:
            if len(text) - start <= width:
                return advice
    source = f"__import__('os').path.expanduser({path!r})" if path.startswith("~") else repr(path)
    return (f"it has lines over {width:,} characters, which read_file cuts and offset cannot reach. Instead of "
            f're-running, use execute_code: print(open({source}, encoding="utf-8-sig", newline="").read()[0:12000]) '
            "and advance the range.")
