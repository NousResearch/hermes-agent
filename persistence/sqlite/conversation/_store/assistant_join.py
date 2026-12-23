"""Recognize a repaired assistant turn without treating arbitrary UID edits as copies."""

import json
from collections import defaultdict


def _decode(raw, default):
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _parts(row):
    if not row['active'] or 'absorbed_message_uids' not in row.keys() or row['role'] != 'assistant':
        return []
    absorbed = _decode(row['absorbed_message_uids'], [])
    if not isinstance(absorbed, list) or not absorbed:
        return []
    uids = [row['message_uid'], *absorbed]
    if not all(isinstance(uid, str) and uid.strip() for uid in uids) or len(set(uids)) != len(uids):
        return []
    return uids


def _calls(row):
    calls = _decode(row['tool_calls'], [])
    if not isinstance(calls, list):
        return None
    mapping = _decode(row['tool_call_uids'], {}) if 'tool_call_uids' in row.keys() else {}
    if not isinstance(mapping, dict) or len(mapping) != len(calls):
        return None
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get('id'), str) or not call['id'].strip():
            return None
        uid = mapping.get(call['id'])
        if not isinstance(uid, str) or not uid.strip() or not isinstance(call.get('function'), dict):
            return None
    return calls, mapping


def _proven(uids, originals, live, visible):
    """Both runs start at their head. Require intact contiguous sources and paired answers."""
    parts = originals[:len(uids)]
    if [r['message_uid'] for r in parts] != uids or parts[-1]['id'] >= live[0]['id']:
        return False
    calls, mapping, texts = [], {}, []
    for row in parts:
        if (row['role'] != 'assistant' or row['active'] or not visible(row)
                or not isinstance(row['content'], str) or _decode(row['absorbed_message_uids'], []) != []):
            return False
        texts.append(row['content'].strip())
        evidence = _calls(row)
        if evidence is None:
            return False
        calls.extend(evidence[0])
        mapping.update(evidence[1])
    if live[0]['content'] != '\n'.join(filter(None, texts)) or _calls(live[0]) != (calls, mapping):
        return False
    if len(mapping) != len(calls) or len(set(mapping.values())) != len(calls):
        return False
    for index in range(len(calls)):
        if len(originals) <= len(parts) + index or len(live) <= index + 1:
            return False
        old, new = originals[len(parts) + index], live[index + 1]
        key = old['tool_call_id']
        if (old['role'] != 'tool' or old['active'] or not new['active'] or not visible(old) or not visible(new)
                or key not in mapping or old['tool_call_uid'] != mapping.pop(key)
                or any(old[k] != new[k] for k in ('role', 'message_uid', 'tool_call_id', 'tool_call_uid',
                                                  'tool_name', 'content'))):
            return False
    return True


def prefer_originals(rows, groups, key, visible):
    """In-memory display: leave membership intact, but choose the archive for a proven join."""
    candidates = [(row, parts) for row in rows if (parts := _parts(row))]
    if not candidates:
        return
    sessions = defaultdict(list)
    positions = {}
    for row in rows:
        run = sessions[key(row)[0]]
        positions[row['id']] = len(run)
        run.append(row)
    for row, parts in candidates:
        group = groups.get(key(row))
        if group is None or group.live_ids != {row['id']}:
            continue
        run = sessions[key(row)[0]]
        start, end = positions[group.first_id], positions[row['id']]
        calls = _decode(row['tool_calls'], [])
        if not isinstance(calls, list):
            continue
        originals = run[start:min(end, start + len(parts) + len(calls))]
        if _proven(parts, originals, run[end:end + 1 + len(calls)], visible):
            group.live_ids.clear()


def page_originals(conn, session_id, groups, rows, visible):
    """Batch only the missing evidence for this page. Adjacent session IDs may have gaps."""
    candidates = []
    lengths = {}
    for row in rows:
        parts = _parts(row)
        if not parts:
            continue
        group = groups.get(parts[0])
        if not group or group.live_ids != {row['id']} or group.first_id == row['id']:
            continue
        calls = _decode(row['tool_calls'], [])
        if not isinstance(calls, list):
            continue
        candidates.append((group.first_id, row, parts))
        lengths[group.first_id] = len(parts) + len(calls)
        if calls:
            lengths[row['id']] = 1 + len(calls)
    if not lengths:
        return {}

    # Step through the session index only as far as each witness requires.
    runs = defaultdict(list)
    for item in conn.execute('''
        WITH RECURSIVE evidence(head, pos, remaining) AS (
            SELECT CAST(key AS INTEGER), CAST(key AS INTEGER), value FROM json_each(?)
            UNION ALL
            SELECT head, (SELECT id FROM messages WHERE session_id = ? AND id > pos
                          ORDER BY id LIMIT 1), remaining - 1
            FROM evidence WHERE remaining > 1 AND pos IS NOT NULL
        )
        SELECT e.head AS run_head, m.* FROM evidence e CROSS JOIN messages m
        WHERE m.id = e.pos ORDER BY e.head, e.pos
    ''', (json.dumps(lengths), session_id)):
        runs[item['run_head']].append(item)
    return {row['id']: runs[start][0] for start, row, parts in candidates
            if _proven(parts, runs[start], runs.get(row['id'], [row]), visible)}
