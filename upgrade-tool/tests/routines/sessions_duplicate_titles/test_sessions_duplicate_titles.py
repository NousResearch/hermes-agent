"""Writable-open contract: sessions-duplicate-titles."""

from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.sessions_duplicate_titles import since_0_21_6 as duplicates
from hermes_upgrade.routines.state_title_unique import since_0_21_6 as titles


def test_sessions_duplicate_titles(db: Connection, state: State) -> None:
    db.executescript("""create table sessions(title,title_source,started_at);
    insert into sessions values('a%',null,0),('a%','user',1),('a%','llm',2),('ab #8','user',0);""")
    assert duplicates.pending(db, state)
    titles.run_attempt(db, state)
    duplicates.run(db, state)
    titles.run_retry(db, state)
    assert not duplicates.pending(db, state)
    assert not titles.pending(db, state)
    assert list(db.execute("select title from sessions order by rowid")) == [
        ("a%",),
        ("a% #2",),
        (None,),
        ("ab #8",),
    ]
