"""Shell-path page probes for ``read_file``: fenced page, cut newline, and a short-page check."""

from typing import Optional

from tools.builtin.files.models import ReadResult, _strip_terminal_fence_leaks


def newline_flag(reply: str) -> Optional[bool]:
    """``tail -c 1 | wc -l``: whether the last byte is a newline, None when the reply is unusable."""
    return {"0": False, "1": True}.get(_strip_terminal_fence_leaks(reply).strip())


def line_count(newlines: int, file_size: Optional[int], ends_with_newline: Optional[bool],
               page: str = "") -> int:
    """Lines in a file with ``newlines`` newline characters: a last line without one adds a line (#3907).
    "The last byte is not a newline" is also what ``tail | wc -l`` says about no bytes at all, so that
    line needs proof that the file has content."""
    has_content = bool(newlines or file_size or page)
    return newlines + (1 if has_content and ends_with_newline is False else 0)


def page_is_short(page: str, offset: int, end_line: int, known_lines: int,
                  file_ends_with_newline: Optional[bool] = None,
                  cut_adds_newline: Optional[bool] = True) -> bool:
    """Whether a raw ``sed | cut`` page lacks lines the file is known to have. GNU ``cut`` ends every
    line with a newline, the file's unterminated last one included, so a page that ends mid-line was
    torn unless BSD ``cut`` omitted that last newline."""
    expected = min(known_lines, end_line) - offset + 1
    newlines = page.count("\n")
    tail = _strip_terminal_fence_leaks(page[page.rfind("\n") + 1:])
    if (tail and cut_adds_newline is False and file_ends_with_newline is False
            and known_lines <= end_line and newlines == expected - 1):
        return False
    return bool(tail) or newlines < expected


def incomplete_read_error(what: str) -> ReadResult:
    """The backend answered only part of the read. Never reported as an empty or shorter file."""
    return ReadResult(error=(f"Failed to read file: {what} in the backend's reply. "
                             "This does not mean the file is empty. Retry the read."))


def read_fenced_page(ops, page_cmd: str) -> tuple[str, Optional[ReadResult]]:
    segments, read_rc, result = ops._fenced_read(page_cmd)
    if segments is None:  # backend that does not echo the fence: keep the raw page
        return (result.stdout, None) if result.exit_code == 0 else (
            "", ReadResult(error=f"Failed to read file: {result.stdout}"))
    if read_rc != 0:
        return "", ReadResult(error=f"Failed to read file: {segments[0] or result.stdout}")
    return segments[0], None


def cut_adds_newline(ops, page: str) -> Optional[bool]:
    if not page or page.endswith("\n"):
        return True
    return newline_flag(ops._exec("printf x | cut -b1-1 | wc -l").stdout)


def sequential_page(ops, escaped_path: str, offset: int, end_line: int,
                    line_clamp_bytes: int, file_size: Optional[int]
                    ) -> tuple[str, int, Optional[bool], Optional[ReadResult]]:
    """One sequential ``sed | cut`` page, its line count, and whether the file ends with a newline."""
    page_cmd = f"sed -n '{offset},{end_line}p' {escaped_path} | cut -b1-{line_clamp_bytes}"
    read_output, failed = read_fenced_page(ops, page_cmd)
    if failed is not None:
        return "", 0, None, failed

    wc_result = ops._exec(f"wc -l < {escaped_path}")
    try:
        total_lines = int(_strip_terminal_fence_leaks(wc_result.stdout).strip())
    except ValueError:
        return "", 0, None, incomplete_read_error("the line count was lost")

    # Only the page reaching the file's final line can carry the ``cut`` newline
    # artifact (see _assemble_read_result); probe the last byte just for that case. It also tells
    # whether an empty or torn page lacks an unterminated last line. An empty file has no last byte.
    file_ends_with_newline: Optional[bool] = None
    if total_lines <= end_line and (file_size or total_lines or read_output):
        tail_result = ops._exec(f"tail -c 1 {escaped_path} | wc -l")
        file_ends_with_newline = newline_flag(tail_result.stdout)
        if tail_result.exit_code != 0 or file_ends_with_newline is None:
            return "", 0, None, incomplete_read_error("the end of the file was lost")
    known_lines = line_count(total_lines, file_size, file_ends_with_newline)
    adds_nl = cut_adds_newline(ops, read_output)
    if page_is_short(read_output, offset, end_line, known_lines,
                     file_ends_with_newline, adds_nl):
        # Lost lines, or a file that grew after the page was read: a second page is newer than the count.
        read_output, failed = read_fenced_page(ops, page_cmd)
        if failed is not None:
            return "", 0, None, failed
        if page_is_short(read_output, offset, end_line, known_lines,
                         file_ends_with_newline, cut_adds_newline(ops, read_output)):
            return "", 0, None, incomplete_read_error("some of the requested lines were lost")
    return read_output, total_lines, file_ends_with_newline, None
