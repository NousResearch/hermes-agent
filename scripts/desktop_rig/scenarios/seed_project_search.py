"""Seed one rig profile for ``sidebar_search_projects.py``: projects, old chats, newer filler.

Run by the scenario as a child process with this leg's tree interpreter and the profile's own
``HERMES_HOME`` (never the caller's). Projects come from ``hermes_cli.projects_db``
(``create_project``, then ``archive_project`` for the archived one). Chats are written through
the persistence store; their project membership is filed afterwards by the scenario through the
Desktop's own ``PATCH /api/sessions/<id>`` ``project_membership`` write. Prints JSON ids.

    python seed_project_search.py <agent label> <token> <filler count>
    python seed_project_search.py --archive <project id>
"""

import json
import sys
import time

from hermes_cli import projects_db
from hermes_constants import get_hermes_home
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope


def main(agent: str, tok: str, filler: int) -> dict:
    home = get_hermes_home()
    with projects_db.connect_closing(home / "projects.db") as conn:
        live = projects_db.create_project(conn, name=f"{agent} orbit live")
        old = projects_db.create_project(conn, name=f"{agent} orbit old")
    chats = {kind: f"orbit-{tok}-{agent.lower()}-{kind}" for kind in ("filed", "archived", "unfiled")}
    with open_persistence(profile_scope(home=home)) as store:
        for kind, sid in chats.items():
            store.sessions.create(NewSession(session_id=sid, source="desktop", model="fake-model"))
            store.sessions.set_title(sid, f"Orbit{tok} {agent} {kind} plan")
            store.messages.append(sid, NewMessage.from_live({"role": "user", "content": f"orbit notes ({kind})"}))
            store.messages.append(sid, NewMessage.from_live({"role": "assistant", "content": "noted"}))
        time.sleep(1.1)  # filler is strictly newer, so the old chats fall past the loaded page
        for n in range(filler):
            sid = f"filler-{tok}-{agent.lower()}-{n:03d}"
            store.sessions.create(NewSession(session_id=sid, source="desktop", model="fake-model"))
            store.sessions.set_title(sid, f"Filler {agent} {n:03d}")
            store.messages.append(sid, NewMessage.from_live({"role": "user", "content": "filler"}))
    return {"projects": {"live": live, "old": old}, "chats": chats}


def archive(project_id: str) -> dict:
    with projects_db.connect_closing(get_hermes_home() / "projects.db") as conn:
        return {"archived": projects_db.archive_project(conn, project_id)}


if __name__ == "__main__":
    print(json.dumps(archive(sys.argv[2]) if sys.argv[1] == "--archive" else main(sys.argv[1], sys.argv[2], int(sys.argv[3]))))
