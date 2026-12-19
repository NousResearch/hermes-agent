"""History retention must remain practical with many candidate images."""
import json
import sqlite3

from persistence.sqlite.authority._admission_media import _history_mentions


def test_many_candidates_do_not_multiply_the_history_scan():
    references = [{'path': f'/media/{i:064x}/pic.png', 'sha256': f'{i:064x}'} for i in range(1010)]
    with sqlite3.connect(':memory:') as conn:
        conn.execute('CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT)')
        conn.executemany('INSERT INTO messages(content) VALUES (?)', [('ordinary conversation ' * 100,)] * 200)
        conn.execute('INSERT INTO messages(content) VALUES (?)', (references[-1]['path'],))
        # Bound SQLite work, independent of machine speed: the old correlated scan takes
        # over a million VM instructions for this small history, before checking any paths.
        conn.set_progress_handler(lambda: 1, 100_000)
        assert _history_mentions(conn, references) == {references[-1]['path']}


def test_history_tails_keep_raw_escaped_and_binary_mentions():
    digest = 'a' * 64
    names = ['pic.png', 'snow☃.png', 'quote".png']
    references = [{'path': f'/media/{digest}/{name}', 'sha256': digest} for name in names]
    with sqlite3.connect(':memory:') as conn:
        conn.execute('CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT)')
        for index, name in enumerate(names):
            text = digest + ('/' if index == 0 else '\\') + name
            content = text if index == 0 else json.dumps(text).encode()
            conn.execute('INSERT INTO messages(content) VALUES (?)', (content,))
        assert _history_mentions(conn, references) == {r['path'] for r in references}
        assert _history_mentions(conn, references, after_id=2) == {references[-1]['path']}
