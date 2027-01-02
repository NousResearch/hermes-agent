"""The session row insert run inside a write transaction."""


import json
import time
from persistence.conversation.sessions import path_text
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.conversation._store.list_journal import journal_difference, row_state
from persistence.sqlite.conversation._store.prompt_refs import drop_prompts_if_unreferenced
from persistence.sqlite.conversation._store.sessions import _inherit_parent_session_metadata, _own_profile_name


def insert_session_row_in_transaction(
        holder, conn, session_id, source, model=None, model_config=None,
        system_prompt=None, user_id=None, session_key=None, chat_id=None,
        chat_type=None, thread_id=None, parent_session_id=None, cwd=None,
        profile_name=None, git_repo_root=None, origin_json=None, display_name=None,
        transport_profile=None):
    """Connection-taking body of the keep-existing constructor upsert.

    The ordinary constructor should delegate here too. Worker identity is
    validated before entry; this helper never opens or commits a DB.
    """
    from persistence.sqlite.conversation._store.sessions import _UPSERT_KEEP_EXISTING_SQL
    from persistence.sqlite.conversation._store.retirement import RETIRED_PREFIX
    # A delayed constructor/accounting backfill must not recreate a deleted session
    # beside its durable tombstone (the exact delete retry would then report a stale
    # success while a fresh delete collides with the existing marker).
    prior = conn.execute('SELECT parent_session_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    if prior is None and conn.execute('SELECT 1 FROM state_meta WHERE key=?', (RETIRED_PREFIX + session_id,)).fetchone():
        raise AuthorityRefusal('not_found')
    if not (profile_name or "").strip():
        profile_name = _own_profile_name(holder)
    # A newly inserted /new continuation must be visible immediately; schema-open repair
    # only heals rows already on disk (#109073).
    if (session_key and isinstance(model_config, dict)
            and model_config.get("_reset_from") is not None
            and model_config.get("_delegate_from") is not None):
        model_config = {key: value for key, value in model_config.items() if key != "_delegate_from"}
    if prior is None and parent_session_id and isinstance(model_config, dict) \
            and model_config.get("_branched_from") == parent_session_id:
        from persistence.sqlite.conversation._store.compression import branch_model_config
        parent = conn.execute('SELECT model_config FROM sessions WHERE id=?', (parent_session_id,)).fetchone()
        model_config = branch_model_config(parent[0] if parent else None, model_config)
    system_prompt_hash = holder._store_system_prompt(conn, system_prompt)
    before = row_state(conn, session_id)
    conn.execute(
        """INSERT INTO sessions (
           id, source, created_source, user_id, session_key, chat_id, chat_type, thread_id,
           model, model_config, system_prompt, system_prompt_hash,
           parent_session_id, cwd, profile_name, transport_profile, git_repo_root,
           origin_json, display_name, started_at
        )
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
               source = CASE
                   WHEN sessions.source = 'unknown'
                   THEN COALESCE(excluded.source, 'unknown')
                   ELSE sessions.source
               END,
               model = COALESCE(sessions.model, excluded.model),
               model_config = CASE
                   WHEN excluded.model_config IS NOT NULL
                        AND json_type(
                            sessions.model_config, '$._reset_from'
                        ) IS NOT NULL
                        AND json_remove(
                            sessions.model_config, '$._reset_from'
                        ) = '{}'
                   THEN json_set(
                       -- a reset row is the chat itself: a delegate marker riding the incoming
                       -- config would hide it from every list while it keeps the route (#109073)
                       json_remove(excluded.model_config, '$._delegate_from'),
                       '$._reset_from',
                       json_extract(
                           sessions.model_config, '$._reset_from'
                       )
                   )
                   ELSE COALESCE(
                       sessions.model_config, excluded.model_config
                   )
               END,
               system_prompt_hash = COALESCE(
                   sessions.system_prompt_hash,
                   excluded.system_prompt_hash
               ),
               system_prompt = CASE
                   WHEN sessions.system_prompt_hash IS NULL
                        AND excluded.system_prompt_hash IS NOT NULL
                   THEN NULL
                   ELSE sessions.system_prompt
               END,
""" + _UPSERT_KEEP_EXISTING_SQL,
        (
            session_id, source, source, user_id, session_key, chat_id, chat_type, thread_id, model,
            json.dumps(model_config) if model_config else None, system_prompt_hash,
            parent_session_id, path_text(cwd), profile_name, transport_profile, git_repo_root, origin_json,
            display_name, time.time(),
        ),
    )
    journal_difference(conn, session_id, row_state, before)
    # An existing row keeps the prompt it had: the text stored above then belongs to nobody.
    drop_prompts_if_unreferenced(conn, system_prompt_hash)
    if parent_session_id:
        # The upsert keeps an existing parent edge, so a row that already had one is a re-upsert
        # (the legacy server repeats it on every submit): its NULL membership is then the user's auto.
        _inherit_parent_session_metadata(conn, session_id, inherit_project=prior is None or prior[0] is None)
    # The upsert may have just filled a compression tip's created_source (update_token_counts).
    from persistence.sqlite.conversation._store.compression import stamp_compression_ancestors
    stamp_compression_ancestors(conn, session_id)
