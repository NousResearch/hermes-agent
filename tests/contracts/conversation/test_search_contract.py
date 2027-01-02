"""Contract suite for the ``SessionSearch`` capability.

Rows are planted through the reference fixture seam (``seed_session`` / ``seed_message``) or the public sessions and messages verbs, and observed through the four ``persistence.conversation.search.SessionSearch`` verbs. Every expectation is the store's answer for the same corpus and query. Relevance order is the backend's, so a query without ``NEWEST`` / ``OLDEST`` is compared as a set; ties of equal timestamps are compared as sets except on the ``tool`` role route, which orders them by id.
"""

from __future__ import annotations

import pytest

from persistence import RowVisibility
from persistence.conversation.search import SearchHit, SearchIndexRebuildStatus, SearchSort
from tests.contracts._scopes import profile_scope

T0 = 1_790_000_000.0
NEWEST, OLDEST = SearchSort.NEWEST, SearchSort.OLDEST

LEXICON = [
    ("user", "the quick brown fox"),
    ("assistant", "deploy chat-send now via my-app.config.ts"),
    ("user", "unrelated haystack needle"),
    ("tool", "toolbody quick result", "web_search"),
    ("user", "brown the fox quick"),
    ("user", "concatenate the corpus"),
    ("assistant", "TODO fix the quick parser"),
    ("user", "quick_brown underscore"),
    ("user", "Café crème brûlée"),
    ("tool", "independent result body", "hammer"),
    ("tool", "deployment logs attached", "hammer"),
    ("user", "修改youer服务端"),
    ("user", "Sarah prefers the standup meeting scheduled on Thursday"),
    ("user", "P2.2 release plan"),
    ("user", "QUICK uppercase Fox"),
]


def seed_rows(backend, scope, session_id, rows, *, source="cli", start=1.0, started_at=T0, model="m"):
    """One session holding ``rows`` ((role, content[, tool_name]) at T0 + start + i); returns their ids in order."""
    store = backend.open(scope)
    store.search.seed_session(session_id, source=source, model=model, started_at=started_at)
    return [store.search.seed_message(session_id, row[0], row[1], timestamp=T0 + start + i, tool_name=row[2] if len(row) > 2 else None)
            for i, row in enumerate(rows)]


def ids(backend, scope, query, **kwargs):
    store = backend.open(scope)
    return [hit.message_id for hit in store.search.search_messages(query, **kwargs)]


def named(id_list, wanted):
    return {id_list[i] for i in wanted}


# ── search_messages: the word route ───────────────────────────────────────────


def test_words_match_whole_words_of_content_tool_name_and_tool_calls(backend, scope_a):
    store_a = backend.open(scope_a)
    lex = seed_rows(backend, scope_a, "lex", LEXICON)
    calls = store_a.search.seed_message("lex", "assistant", "hello", timestamp=T0 + 50, tool_calls=(
        {"id": "c1", "type": "function", "function": {"name": "callneedle", "arguments": "{}"}},))
    # CONTRACT: a word matches whole words in any role, case-insensitively; ``_`` splits words.
    assert set(ids(backend, scope_a, "quick")) == named(lex, [0, 3, 4, 6, 7, 14])
    # CONTRACT: the tool name and the tool-call JSON are searchable.
    assert ids(backend, scope_a, "web_search") == [lex[3]]
    assert ids(backend, scope_a, "callneedle") == [calls]
    # CONTRACT: Latin diacritics fold both ways.
    for query in ("cafe", "crème", "creme"):
        assert ids(backend, scope_a, query) == [lex[8]]


def test_query_syntax_phrases_prefixes_and_operators(backend, scope_a):
    lex = seed_rows(backend, scope_a, "lex", LEXICON)
    cases = {
        '"quick brown fox"': [0], '"quick brown"': [0, 7], "dep*": [1, 10], "qui*": [0, 3, 4, 6, 7, 14], "hay*": [2],
        "quick AND fox": [0, 4, 14], "needle OR deploy": [1, 2], "quick NOT fox": [3, 6, 7],
        # CONTRACT: adjacent words bind tighter than NOT, NOT tighter than AND, AND tighter than OR.
        "quick NOT brown fox": [3, 6, 7, 14], "quick NOT parser AND fox": [0, 4, 14], "quick fox OR needle": [0, 2, 4, 14],
        "fox OR needle NOT haystack": [0, 4, 14],
        # CONTRACT: punctuated words are phrases, sanitized characters are spaces.
        "chat-send": [1], "my-app.config.ts": [1], "P2.2": [13], "quick_brown": [0, 7], "TODO: fix": [6], "fox+brown": [0, 4],
        '"quick bro"*': [0, 7], "quick*fox*": [0, 4, 14],
        # CONTRACT: one leading and one trailing operator word of any case is dropped; lowercase operators are words.
        "NOT quick": [0, 3, 4, 6, 7, 14], "quick OR": [0, 3, 4, 6, 7, 14], "quick%": [0, 3, 4, 6, 7, 14],
    }
    for query, expected in cases.items():
        assert set(ids(backend, scope_a, query)) == named(lex, expected), query


def test_a_full_stop_or_backtick_never_changes_what_a_query_finds(backend, scope_a):
    lex = seed_rows(backend, scope_a, "lex", LEXICON)
    # CONTRACT: full stops ending the query and backticks around a word are no part of it; a dotted word stays a phrase.
    for query, expected in {"quick fox.": [0, 4, 14], "quick fox..\n": [0, 4, 14], "`quick` fox": [0, 4, 14],
                            "my-app.config.ts.": [1], "P2.2.": [13], '"quick brown fox".': [0]}.items():
        assert set(ids(backend, scope_a, query)) == named(lex, expected), query


@pytest.mark.parametrize("query", ["", "   ", ":::", "OR", "AND NOT", '""', "(^~)", "((((", "a OR NOT b", "-quick", "quick. fox", "fox -brown",
                                   "\x00quick", "\x000\x00", "quick AND AND fox", "and"])
def test_text_with_nothing_searchable_or_rejected_syntax_matches_nothing(backend, scope_a, query):
    store_a = backend.open(scope_a)
    seed_rows(backend, scope_a, "lex", LEXICON + [("user", "or not and")])
    # CONTRACT: blank text, text that sanitizes to nothing and text the syntax still rejects return () without a retry.
    assert store_a.search.search_messages(query) == ()


def test_a_miss_retries_substrings_then_any_word(backend, scope_a):
    store_a = backend.open(scope_a)
    lex = seed_rows(backend, scope_a, "lex", LEXICON)
    skipped = seed_rows(backend, scope_a, "cron", [("user", "concatenated cron digest")], source="cron", start=40)
    tool = store_a.search.seed_message("lex", "tool", "toolconcatenation", timestamp=T0 + 60)
    # CONTRACT: a word that matches no whole word is retried as a substring of non-tool rows outside cron / subagent sessions.
    assert ids(backend, scope_a, "cat") == [lex[5]]
    assert skipped[0] not in ids(backend, scope_a, "cat") and tool not in ids(backend, scope_a, "cat")
    assert ids(backend, scope_a, "youer") == [lex[11]]
    # CONTRACT: the substring retry needs every word to have three or more characters.
    assert ids(backend, scope_a, "ca") == []
    # CONTRACT: a phrase whose words all appear, out of order, is found by the substring retry.
    store_a.search.seed_session("decoy", source="cli", started_at=T0)
    decoy = store_a.search.seed_message("decoy", "user", "brown the fox quick zebra", timestamp=T0 + 70)
    assert decoy in ids(backend, scope_a, '"quick zebra"')
    # CONTRACT: an implicit-AND miss is then retried with its words ORed; explicit OR / NOT is never relaxed.
    assert ids(backend, scope_a, "sarah standup weekly") == [lex[12]]
    assert ids(backend, scope_a, "sarah AND weekly") == [lex[12]]
    assert ids(backend, scope_a, "zebrafish OR weekly") == []
    assert ids(backend, scope_a, "sarah zebrafish NOT weekly") == []


# ── search_messages: the tool role and CJK routes ─────────────────────────────

TOOLS = [
    ("user", "the quick brown fox"),
    ("tool", "toolbody quick result", "web_search"),
    ("tool", "independent result body", "hammer"),
    ("tool", "deployment logs attached", "hammer"),
    ("user", "QUICK uppercase"),
    ("tool", "tool body " + "y" * 9000 + " deepneedle", "shell"),
    ("user", {"text": "hello"}),
    ("user", "hello plain"),
]


def test_tool_role_filter_reads_stored_text_by_substring(backend, scope_a):
    store_a = backend.open(scope_a)
    rows = seed_rows(backend, scope_a, "tools", TOOLS)
    tool, both = ["tool"], ["tool", "user"]
    # CONTRACT: words match as ASCII-case-insensitive substrings of content, tool name or tool-call JSON, newest first.
    assert ids(backend, scope_a, "dep", role_filter=tool) == [rows[3], rows[2]]
    assert ids(backend, scope_a, "dep*", role_filter=tool) == [rows[3], rows[2]]
    assert ids(backend, scope_a, "hammer", role_filter=tool) == [rows[3], rows[2]]
    assert ids(backend, scope_a, "Quick", role_filter=both) == [rows[4], rows[1], rows[0]]
    assert ids(backend, scope_a, "Quick", role_filter=both, sort=OLDEST) == [rows[0], rows[1], rows[4]]
    # CONTRACT: NOT excludes the next word and OR separates groups.
    assert ids(backend, scope_a, "quick NOT toolbody", role_filter=both) == [rows[4], rows[0]]
    assert ids(backend, scope_a, "fox OR body", role_filter=both) == [rows[5], rows[2], rows[1], rows[0]]
    # CONTRACT: the whole tool body is read here, while the word route covers only its prefix.
    assert ids(backend, scope_a, "deepneedle") == []
    (hit,) = store_a.search.search_messages("deepneedle", role_filter=tool)
    content = TOOLS[5][1]
    start = content.index("deepneedle") - 40
    # CONTRACT: the snippet is 120 characters of content from 40 before the first word, unmarked.
    assert hit.message_id == rows[5] and hit.snippet == content[start : start + 120]
    assert store_a.search.search_messages("dep", role_filter=tool)[0].snippet == "deployment logs attached"
    # CONTRACT: structured content never matches here; the word route finds it.
    assert ids(backend, scope_a, "hello", role_filter=both) == [rows[7]]
    assert set(ids(backend, scope_a, "hello")) == {rows[6], rows[7]}
    tied = [store_a.search.seed_message("tools", "tool", f"tiedtool {i}", timestamp=T0 + 99) for i in range(3)]
    # CONTRACT: equal timestamps order by id in the sort direction.
    assert ids(backend, scope_a, "tiedtool", role_filter=tool) == tied[::-1]
    assert ids(backend, scope_a, "tiedtool", role_filter=tool, sort=OLDEST) == tied


CJK = [
    ("user", "广西漓江的风景"), ("user", "hello english only"), ("user", "桂林山水甲天下"), ("user", "漓字和江字和水字分开出现"),
    ("user", "今天漓江水很清"), ("tool", "工具输出也包含漓江水字样", "terminal"), ("user", "桂林ABC"), ("user", "桂林abc"),
    ("user", "前𠀀𠀁后"), ("user", "上海的夏天"),
]


def test_short_cjk_text_matches_any_word_as_a_substring_newest_first(backend, scope_a):
    store_a = backend.open(scope_a)
    rows = seed_rows(backend, scope_a, "cjk", CJK)
    cases = {"西": [0], "桂林": [7, 6, 2], "广西 桂林": [7, 6, 2, 0], "广西 OR 桂林": [7, 6, 2, 0], "桂林*": [7, 6, 2],
             "漓江水 NOT 今天": [5, 4], "桂林abc": [7, 6], "𠀀": [8], "夏天 OR 风景": [9, 0]}
    for query, expected in cases.items():
        # CONTRACT: any one word, operators ignored, tool rows included; newest first whatever the sort.
        for sort in (SearchSort.RELEVANCE, OLDEST):
            assert ids(backend, scope_a, query, sort=sort) == [rows[i] for i in expected], query
    (hit,) = store_a.search.search_messages("西")
    # CONTRACT: the snippet is unmarked content.
    assert hit.snippet == "广西漓江的风景"


def test_long_cjk_text_matches_substrings_of_indexed_rows(backend, scope_a):
    store_a = backend.open(scope_a)
    rows = seed_rows(backend, scope_a, "cjk", CJK)
    # CONTRACT: three or more CJK characters per word match contiguous substrings of non-tool rows, marked.
    (hit,) = store_a.search.search_messages("漓江水")
    assert hit.message_id == rows[4] and hit.snippet == "今天>>>漓江水<<<很清"
    assert ids(backend, scope_a, '"漓江水"', sort=OLDEST) == [rows[4]]
    # CONTRACT: a tool role filter reaches the tool row by substring.
    assert ids(backend, scope_a, "漓江水", role_filter=["tool"]) == [rows[5]]
    assert ids(backend, scope_a, "漓", role_filter=["tool"]) == [rows[5]]
    seeded = {source: seed_rows(backend, scope_a, f"s-{source}", [("user", "sourced 桂林山水 row")], source=source, start=20)[0]
              for source in ("cron", "subagent", "telegram")}
    store_a.search.seed_session("s-child", source="cli", started_at=T0, delegate_child=True)
    child = store_a.search.seed_message("s-child", "user", "sourced 桂林山水 row", timestamp=T0 + 30)
    # CONTRACT: cron, subagent and delegate-child rows are outside the substring index; short text still reaches them.
    assert set(ids(backend, scope_a, "桂林山水")) == {rows[2], seeded["telegram"]}
    assert ids(backend, scope_a, "桂林山水", exclude_sources=["telegram"]) == [rows[2]]
    assert ids(backend, scope_a, "桂林山水", source_filter=["cron"]) == [seeded["cron"]]
    assert set(ids(backend, scope_a, "桂林")) == {rows[2], rows[6], rows[7], child, *seeded.values()}


def test_cjk_search_prefers_rows_with_every_word_and_finds_words_that_are_apart(backend, scope_a):
    rows = seed_rows(backend, scope_a, "cjk-words", [
        ("user", "我们讨论了项目的预算问题"), ("user", "项目今天开会"), ("user", "这个项目延期"), ("user", "数据库的迁移方案"),
        ("user", "数据整理"), ("user", "新しいＡＰＩキー"), ("tool", "数据库的迁移日志", "terminal"),
    ])
    found = lambda query, **kwargs: [rows.index(i) for i in ids(backend, scope_a, query, **kwargs)]
    # CONTRACT: several short words rank rows by how many they hold, once per word; a date sort stays newest first.
    assert found("项目 预算") == found("项目 项目 预算") == [0, 2, 1]
    assert found("项目 NOT 预算") == [2, 1, 0]
    assert found("项目 预算", limit=1) == [0] and found("项目 预算", sort=SearchSort.NEWEST, limit=1) == [2]
    # CONTRACT: text that matches nothing as written is retried by its character pairs over indexed rows; quoted text is not.
    assert found("数据库迁移") == [3] and found("项目预算", sort=OLDEST) == [0]
    assert found('"数据库迁移"') == found("数据库迁移 OR 会议记录") == found("数据分析") == found("数据库迁移v2") == []
    # CONTRACT: full-width letters match in either case.
    assert found("ａｐｉキー") == found("ＡＰＩキー") == [5]


def test_cjk_retry_and_rank_treat_punctuation_as_a_boundary_and_need_every_word(backend, scope_a):
    rows = seed_rows(backend, scope_a, "cjk-marks", [
        ("user", "明日の天気は晴れです"), ("user", "数据库的迁移 config.yaml"), ("user", "数据库迁移方案已完成"), ("user", "ＡＰＩ数据库的部署"),
        ("user", "项目的预算"), ("user", "项目？！"),
    ])
    found = lambda query, **kwargs: [rows.index(i) for i in ids(backend, scope_a, query, **kwargs)]
    # CONTRACT: punctuation is never a required word, part of a pair or a ranked word.
    assert found("明日の天気は？") == [0] and found("「数据库迁移」") == found("数据库迁移！") == [2, 1]
    assert found("项目 预算 ？ ！", limit=1) == [4]
    # CONTRACT: every word counts by itself, whatever separates them, and in either full-width case.
    assert found("数据库迁移方案 预算表") == found("数据库迁移方案、预算表") == []
    assert found("ａｐｉ数据库部署") == [3]
    # CONTRACT: a filename is a word like any other; quoted CJK text and quoted phrases stay exact.
    assert found("数据库迁移 config.yaml") == [1]
    assert found('"数据库迁移" config.yaml') == found('数据库迁移 "yaml config"') == []


def test_exclusions_cannot_turn_an_exact_cjk_page_into_a_character_pair_retry(backend, scope_a):
    older, newer = seed_rows(backend, scope_a, "keep", [("user", "数据库的迁移")] * 2)
    seed_rows(backend, scope_a, "skip", [("user", "数据库迁移")], start=10)
    page = dict(sort=NEWEST, limit=1, exclude_session_ids=["skip"])
    assert ids(backend, scope_a, "数据库迁移", **page) == []
    # Only a page that was empty even without the exclusion may use the looser match.
    assert ids(backend, scope_a, "数据库迁移", offset=1, **page) == [older]
    assert ids(backend, scope_a, "数据库迁移", session_ids=["keep"], **page) == [newer]
    assert ids(backend, scope_a, '"数据库迁移"', session_ids=["keep"], **page) == []


# ── search_messages: filters, order and paging ────────────────────────────────


@pytest.mark.parametrize("query,role", [("cedar", "user"), ("cedar", "tool"), ("桂林", "user"), ("桂林山水", "user")])
def test_excluded_sessions_leave_room_on_the_page(backend, scope_a, query, role):
    rows = [(role, "cedar 桂林山水")] * 2
    older, newer = seed_rows(backend, scope_a, "keep", rows)
    _, latest = seed_rows(backend, scope_a, "skip", rows, start=10)
    filters = dict(role_filter=[role], sort=NEWEST, limit=1)
    assert ids(backend, scope_a, query, **filters, exclude_session_ids=[]) == [latest]
    assert ids(backend, scope_a, query, **filters, exclude_session_ids=["skip"]) == [newer]
    assert ids(backend, scope_a, query, **filters, exclude_session_ids=["skip"], offset=1) == [older]
    assert ids(backend, scope_a, query, **filters, exclude_session_ids=["skip"], session_ids=["skip"]) == []


def test_excluding_a_page_does_not_change_what_matched(backend, scope_a):
    seed_rows(backend, scope_a, "keep", [("user", "concatenate cedar")])
    seed_rows(backend, scope_a, "skip", [("user", "cat cedar memo")])
    # A word match must not turn into a substring, or an implicit AND into OR.
    for query in ("cat", "cedar memo"):
        assert ids(backend, scope_a, query, exclude_session_ids=["skip"]) == []


def test_visibility_hides_rewound_and_hidden_rows(backend, scope_a):
    store_a = backend.open(scope_a)
    seed = backend.open(scope_a).search.seed_message
    store_a.search.seed_session("vis", source="cli", started_at=T0)
    live = seed("vis", "user", "visterm alpha live", timestamp=T0 + 1)
    rewound = seed("vis", "assistant", "visterm trailing rewound", timestamp=T0 + 2, visibility=RowVisibility.REWOUND)
    seed("vis", "user", "visterm hidden scaffold", timestamp=T0 + 3, display_kind="hidden")
    notice = seed("vis", "user", "visterm notice shown", timestamp=T0 + 4, display_kind="async_delegation_complete")
    archived = seed("vis", "user", "visterm echo original", timestamp=T0 + 5, visibility=RowVisibility.COMPACTION_ARCHIVED)
    # CONTRACT: active and compaction-archived rows match by default; rewound rows only with include_inactive.
    assert set(ids(backend, scope_a, "visterm")) == {live, notice, archived}
    assert set(ids(backend, scope_a, "visterm", include_inactive=True)) == {live, rewound, notice, archived}
    assert ids(backend, scope_a, "trailing") == [] and ids(backend, scope_a, "trailing", include_inactive=True) == [rewound]
    # CONTRACT: display_kind "hidden" rows never match.
    assert ids(backend, scope_a, "hidden", include_inactive=True) == []
    assert ids(backend, scope_a, "hidden", include_inactive=True, role_filter=["tool", "user"]) == []


def test_session_scope_and_rows_that_left_one_session(backend, scope_a):
    store_a = backend.open(scope_a)
    seed = store_a.search.seed_message
    for sid in ("own", "near"):
        store_a.search.seed_session(sid, source="cli", started_at=T0)
    archived = seed("own", "user", "scopeterm archived", timestamp=T0 + 1, visibility=RowVisibility.COMPACTION_ARCHIVED)
    seed("own", "assistant", "scopeterm undone", timestamp=T0 + 2, visibility=RowVisibility.REWOUND)
    original = seed("own", "tool", "scopeterm full body", timestamp=T0 + 3, tool_name="terminal",
                    visibility=RowVisibility.REWOUND, message_uid="u-tail")
    seed("own", "tool", "scopeterm demoted stub", timestamp=T0 + 4, tool_name="terminal", message_uid="u-tail")
    seed("own", "user", "scopeterm verbatim", timestamp=T0 + 5, visibility=RowVisibility.REWOUND, message_uid="u-same")
    live = seed("own", "user", "scopeterm verbatim", timestamp=T0 + 6, message_uid="u-same")
    near = seed("near", "user", "scopeterm elsewhere", timestamp=T0 + 7)
    # CONTRACT: session_ids keeps rows of those sessions (an empty sequence keeps none).
    assert ids(backend, scope_a, "scopeterm", session_ids=["near"]) == [near]
    assert ids(backend, scope_a, "scopeterm", session_ids=[]) == []
    # CONTRACT: compacted_in_session keeps that session's archived rows and a rewound original whose active
    # copy (same message_uid) holds different content; rewound rows otherwise, live rows and other sessions never.
    rows = {"user": [archived], "tool": [original]}
    for roles, expected in ((["user", "assistant"], rows["user"]), (["tool"], rows["tool"])):
        assert set(ids(backend, scope_a, "scopeterm", role_filter=roles, compacted_in_session="own")) == set(expected)
    assert live not in ids(backend, scope_a, "scopeterm", role_filter=["user"], compacted_in_session="own")
    # CONTRACT: it matches text as written; the retry by character pairs is for the ordinary search.
    apart = seed("own", "user", "数据库的迁移", timestamp=T0 + 1, visibility=RowVisibility.COMPACTION_ARCHIVED)
    assert ids(backend, scope_a, "数据库迁移") == ids(backend, scope_a, "数据库的迁移", compacted_in_session="own") == [apart]
    assert ids(backend, scope_a, "数据库迁移", compacted_in_session="own") == []
    # CONTRACT: the original stays reachable once its rewritten copy is itself compaction-archived.
    seed("own", "tool", "scopeterm second body", timestamp=T0 + 8, tool_name="terminal",
         visibility=RowVisibility.REWOUND, message_uid="u-gone")
    second = ids(backend, scope_a, "scopeterm second", role_filter=["tool"], include_inactive=True)
    seed("own", "tool", "scopeterm archived stub", timestamp=T0 + 9, tool_name="terminal",
         visibility=RowVisibility.COMPACTION_ARCHIVED, message_uid="u-gone")
    assert set(second) <= set(ids(backend, scope_a, "scopeterm", role_filter=["tool"], compacted_in_session="own"))
    # CONTRACT: message_storage_state marks exactly the superseded originals.
    states = {i: store_a.messages.message_storage_state(i) for i in (original, live, archived, *second)}
    assert {i for i, s in states.items() if s.superseded} == {original, *second}


def test_unchanged_copies_that_left_one_session_count_once(backend, scope_a):
    store_a = backend.open(scope_a)
    for sid in ("own", "near"):
        store_a.search.seed_session(sid, source="cli", started_at=T0)
    hidden, archived, live = RowVisibility.REWOUND, RowVisibility.COMPACTION_ARCHIVED, RowVisibility.ACTIVE

    def put(uid, *copies, sid="own", role="tool"):
        return [store_a.search.seed_message(sid, role, text, timestamp=T0 + 1, visibility=vis, message_uid=uid, tool_calls=calls)
                for vis, text, calls in ((*copy, ())[:3] for copy in copies)]

    whole, stub = "copyterm whole", "copyterm stub"
    # CONTRACT: compacted_in_session returns the earliest archived copy of equal rows, else the earliest rewound one.
    demoted = put("demoted", (hidden, whole), (hidden, whole), (live, stub))
    head = put("head", (archived, whole), (archived, whole))
    mixed = put("mixed", (hidden, whole), (archived, whole), (archived, stub))
    # CONTRACT: equal text under another uid or in another session is another message; an undone row stays out.
    other, near = put("other", (archived, whole)), put("mixed", (archived, whole), sid="near")
    put("undone", (hidden, whole), (hidden, whole))
    carried = put("carried", (hidden, whole), (archived, whole))
    want = [demoted[0], head[0], *mixed[1:], *other, carried[1]]
    assert sorted(ids(backend, scope_a, "copyterm", role_filter=["tool"], compacted_in_session="own")) == sorted(want)
    assert ids(backend, scope_a, "copyterm", role_filter=["tool"], compacted_in_session="near") == near
    assert len(ids(backend, scope_a, "copyterm", role_filter=["tool"], session_ids=["own"], include_inactive=True)) == 13
    # CONTRACT: copies whose tool calls differ are different rows.
    calls = [({"id": "c", "type": "function", "function": {"name": "terminal", "arguments": arg}},) for arg in ("{}", '{"a": 1}')]
    pair = put("calls", *((archived, "callterm", c) for c in calls), role="assistant")
    assert sorted(ids(backend, scope_a, "callterm", role_filter=["assistant"], compacted_in_session="own")) == pair


def test_source_role_and_session_start_filters(backend, scope_a):
    found = {source: seed_rows(backend, scope_a, f"s-{source}", [("user", "sourced needle row")], source=source, start=i,
                               started_at=T0 + 100 * (i + 2))[0] for i, source in enumerate(("cron", "subagent", "telegram"))}
    early = seed_rows(backend, scope_a, "s-early", [("user", "sourced needle row")], start=9)[0]
    every = {*found.values(), early}
    assert set(ids(backend, scope_a, "sourced")) == every
    # CONTRACT: source_filter keeps those sources (an empty one keeps none); exclude_sources drops them (an empty one drops none).
    assert ids(backend, scope_a, "sourced", source_filter=["cron"]) == [found["cron"]]
    assert ids(backend, scope_a, "sourced", source_filter=[]) == []
    assert set(ids(backend, scope_a, "sourced", exclude_sources=["cron"])) == every - {found["cron"]}
    assert set(ids(backend, scope_a, "sourced", exclude_sources=[])) == every
    # CONTRACT: an empty role_filter is no filter.
    assert set(ids(backend, scope_a, "sourced", role_filter=[])) == every
    assert ids(backend, scope_a, "sourced", role_filter=["assistant"]) == []
    # CONTRACT: after_ts is inclusive and before_ts exclusive on the owning session's start.
    start = int(T0)
    assert set(ids(backend, scope_a, "sourced", after_ts=start + 200)) == set(found.values())
    assert set(ids(backend, scope_a, "sourced", after_ts=start + 201)) == {found["subagent"], found["telegram"]}
    assert set(ids(backend, scope_a, "sourced", before_ts=start + 300)) == {early, found["cron"]}
    assert set(ids(backend, scope_a, "sourced", after_ts=start + 200, before_ts=start + 400)) == {found["cron"], found["subagent"]}
    assert ids(backend, scope_a, "sourced", after_ts=start + 300, role_filter=["tool", "user"]) == [found["telegram"], found["subagent"]]


def test_sort_limit_and_offset(backend, scope_a):
    store_a = backend.open(scope_a)
    rows = seed_rows(backend, scope_a, "order", [("user", f"pagetoken item {i}") for i in range(7)])
    # CONTRACT: NEWEST and OLDEST order by timestamp.
    assert ids(backend, scope_a, "pagetoken", sort=NEWEST) == rows[::-1]
    assert ids(backend, scope_a, "pagetoken", sort=OLDEST) == rows
    # CONTRACT: limit and offset slice the ordered hits; limit 0 is empty, a negative limit unbounded, a negative offset zero.
    assert ids(backend, scope_a, "pagetoken", sort=OLDEST, limit=3, offset=2) == rows[2:5]
    assert ids(backend, scope_a, "pagetoken", sort=OLDEST, limit=0) == []
    assert ids(backend, scope_a, "pagetoken", sort=OLDEST, limit=-1) == rows
    assert ids(backend, scope_a, "pagetoken", sort=OLDEST, limit=2, offset=-3) == rows[:2]
    assert ids(backend, scope_a, "pagetoken", sort=OLDEST, offset=7) == []
    assert len(ids(backend, scope_a, "pagetoken")) == 7 and len(ids(backend, scope_a, "pagetoken", limit=5)) == 5
    tied = [store_a.search.seed_message("order", "user", f"tiedterm {i}", timestamp=T0 + 50) for i in range(4)]
    # CONTRACT: equal timestamps keep every hit exactly once across offsets.
    pages = [ids(backend, scope_a, "tiedterm", sort=OLDEST, limit=3, offset=offset) for offset in (0, 3)]
    assert sorted(pages[0] + pages[1]) == sorted(tied) and [len(page) for page in pages] == [3, 1]


def test_an_offset_past_a_smaller_result_reaches_the_next_retry(backend, scope_a):
    rows = seed_rows(backend, scope_a, "edge", [("user", t) for t in [
        "the quick brown fox", "quick bridge", "brown quick", "quick needle", "QUICK", "unrelated words"]])
    # CONTRACT: each retry runs with the caller's offset, so paging past the two exact hits returns any-word hits.
    assert ids(backend, scope_a, "quick brown", sort=OLDEST) == [rows[0], rows[2]]
    assert ids(backend, scope_a, "quick brown", sort=OLDEST, offset=2) == [rows[2], rows[3], rows[4]]


# ── search_messages: the hit ──────────────────────────────────────────────────


def test_hit_carries_row_and_session_fields_and_a_marked_snippet(backend, scope_a):
    store_a = backend.open(scope_a)
    rows = seed_rows(backend, scope_a, "lex", LEXICON, model="lex-model", started_at=T0 - 5)
    (hit,) = store_a.search.search_messages("toolbody")
    # CONTRACT: id, session, role, timestamp and tool name of the row; source, model and start of its session (epoch floats).
    assert (hit.message_id, hit.session_id, hit.role, hit.timestamp, hit.tool_name) == (rows[3], "lex", "tool", T0 + 4, "web_search")
    assert (hit.source, hit.model, hit.session_started) == ("cli", "lex-model", T0 - 5)
    # CONTRACT: a word route snippet marks each match.
    assert hit.snippet == ">>>toolbody<<< quick result"
    assert store_a.search.search_messages("web_search")[0].snippet == ">>>web_search<<<"
    assert {h.snippet for h in store_a.search.search_messages("quick fox")} == {"the >>>quick<<< brown >>>fox<<<", "brown the >>>fox<<< >>>quick<<<", ">>>QUICK<<< uppercase >>>Fox<<<"}
    long_body = "prefix " * 300 + "zanzibar " + "suffix " * 300
    store_a.search.seed_message("lex", "assistant", long_body, timestamp=T0 + 60)
    (long_hit,) = store_a.search.search_messages("zanzibar")
    # CONTRACT: long text is cut around the match and the cuts are marked with "...".
    assert long_hit.snippet.startswith("...prefix") and long_hit.snippet.endswith("suffix...") and ">>>zanzibar<<<" in long_hit.snippet
    assert len(long_hit.snippet) < 400


def test_hit_context_is_the_neighbouring_rows_whatever_their_visibility(backend, scope_a):
    store_a = backend.open(scope_a)
    seed = backend.open(scope_a).search.seed_message
    store_a.search.seed_session("ctx", source="cli", started_at=T0)
    seed("ctx", "user", "ctxterm alpha lead", timestamp=T0 + 1)
    seed("ctx", "assistant", "rewound reply " + "x" * 300, timestamp=T0 + 2, visibility=RowVisibility.REWOUND)
    seed("ctx", "user", [{"type": "text", "text": "ctxterm multimodal part"}, {"type": "image_url", "image_url": {"url": "u"}}], timestamp=T0 + 3)
    seed("ctx", "user", [{"type": "image_url", "image_url": {"url": "u"}}], timestamp=T0 + 4)
    seed("ctx", "user", {"text": "dictvalue"}, timestamp=T0 + 5)
    seed("ctx", "user", "short ctxterm tail", timestamp=T0 + 6, display_kind="hidden")
    seed("ctx", "user", "closing ctxterm", timestamp=T0 + 7)
    hits = {h.snippet: h.context for h in store_a.search.search_messages("ctxterm", sort=OLDEST)}
    rewound = "rewound reply " + "x" * 186
    # CONTRACT: previous row, the row, next row by (timestamp, id); text cut to 200; parts flattened, a parts list without text is a placeholder, a mapping is empty.
    assert [(c.role, c.content) for c in hits[">>>ctxterm<<< alpha lead"]] == [("user", "ctxterm alpha lead"), ("assistant", rewound)]
    assert [c.content for c in hits[">>>ctxterm<<< multimodal part\"}, {\"type\": \"image_url\", \"image_url\": {\"url\": \"u\"}}]"]] == [rewound, "ctxterm multimodal part", "[multimodal content]"]
    assert [c.content for c in hits["closing >>>ctxterm<<<"]] == ["short ctxterm tail", "closing ctxterm"]
    assert [c.content for c in store_a.search.search_messages("dictvalue")[0].context] == ["[multimodal content]", "", "short ctxterm tail"]


def test_fields_projects_the_hit(backend, scope_a):
    store_a = backend.open(scope_a)
    rows = seed_rows(backend, scope_a, "lex", LEXICON)
    # CONTRACT: unnamed fields are None (context ()); the projection keeps the hits.
    hits = store_a.search.search_messages("toolbody", fields=["id", "role"])
    assert hits == (SearchHit(message_id=rows[3], role="tool"),)
    (bare,) = store_a.search.search_messages("toolbody", fields=[])
    assert bare.message_id is None and bare.snippet is None and bare.context == ()
    (full,) = store_a.search.search_messages("toolbody", fields=("context", "snippet"))
    assert full.context and full.snippet and full.message_id is None
    # CONTRACT: a string or an unknown name is refused before the query is read.
    with pytest.raises(TypeError):
        store_a.search.search_messages("toolbody", fields="id")
    for query in ("toolbody", ""):
        with pytest.raises(ValueError):
            store_a.search.search_messages(query, fields=["id", "bogus"])


def test_public_transcript_writes_are_searchable(backend, scope_a):
    store_a = backend.open(scope_a)
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession

    store_a.sessions.create(NewSession("public", "cli", model="pm"))
    row = store_a.messages.append("public", NewMessage("user", "publicneedle body", T0))
    (hit,) = store_a.search.search_messages("publicneedle")
    # CONTRACT: rows written through the messages verbs are found with their session's fields.
    assert (hit.message_id, hit.session_id, hit.source, hit.model) == (row, "public", "cli", "pm")
    assert isinstance(hit.session_started, float)


def test_two_scopes_are_search_isolated_through_one_provider(backend, scope_a, scope_b):
    store_a = backend.open(scope_a)
    store_b = backend.open(scope_b)
    for scope, sentinel in ((scope_a, "sentinelalpha"), (scope_b, "sentinelbeta")):
        seed_rows(backend, scope, "shared", [("user", f"isoterm {sentinel}")])
    # CONTRACT: each scope finds only its own rows, even under include_inactive.
    assert [h.snippet for h in store_a.search.search_messages("isoterm")] == [">>>isoterm<<< sentinelalpha"]
    assert [h.snippet for h in store_b.search.search_messages("isoterm")] == [">>>isoterm<<< sentinelbeta"]
    assert store_b.search.search_messages("sentinelalpha", include_inactive=True) == ()
    assert backend.open(profile_scope("profile-c")).search.search_messages("isoterm") == ()


# ── index recovery: rebuild_search_index, search_index_rebuild_status, retry_deferred_search_recovery ──


def test_rebuild_search_index_keeps_every_answer(backend, scope_a):
    store_a = backend.open(scope_a)
    rows = seed_rows(backend, scope_a, "lex", LEXICON)
    before = {query: set(ids(backend, scope_a, query)) for query in ("quick", "cat", "dep", "漓江水")}
    rebuilt = store_a.search.rebuild_search_index()
    # CONTRACT: the count of rebuilt indexes is a non-negative int, and search answers from the stored rows as before.
    assert isinstance(rebuilt, int) and rebuilt >= 0
    assert {query: set(ids(backend, scope_a, query)) for query in before} == before
    assert before["cat"] == {rows[5]}


def test_rebuild_search_index_leaves_a_pending_deferred_rebuild_pending(backend, scope_a):
    store_a = backend.open(scope_a)
    store_a.search.seed_deferred_rebuild(total=10, indexed=4)
    store_a.search.rebuild_search_index()
    # CONTRACT: the synchronous rebuild neither starts nor clears the deferred one.
    assert store_a.search.search_index_rebuild_status() == SearchIndexRebuildStatus(total=10, indexed=4)
    assert store_a.search.rebuild_search_index() >= 0
    assert store_a.search.search_index_rebuild_status() == SearchIndexRebuildStatus(total=10, indexed=4)


def test_search_index_rebuild_status_reads_the_stored_progress(backend, scope_a, scope_b):
    # CONTRACT: None while nothing is pending.
    store_a = backend.open(scope_a)
    store_b = backend.open(scope_b)
    assert store_a.search.search_index_rebuild_status() is None
    for total, indexed, percent in ((10, 4, 40), (10, 25, 100), (10, -5, -50), (3, 1, 33)):
        store_a.search.seed_deferred_rebuild(total=total, indexed=indexed)
        status = store_a.search.search_index_rebuild_status()
        # CONTRACT: total and indexed as stored (indexed not clamped); percent is min(100, int(100 * indexed / total)).
        assert (status.total, status.indexed, status.percent) == (total, indexed, percent)
    # CONTRACT: a non-positive total means nothing is pending.
    store_a.search.seed_deferred_rebuild(total=0, indexed=0)
    assert store_a.search.search_index_rebuild_status() is None
    assert store_b.search.search_index_rebuild_status() is None
    with pytest.raises(ValueError):
        SearchIndexRebuildStatus(total=0, indexed=0)


def test_retry_deferred_search_recovery_is_false_with_nothing_deferred(backend, scope_a):
    store_a = backend.open(scope_a)
    rows = seed_rows(backend, scope_a, "lex", LEXICON)
    # CONTRACT: False when this handle deferred no recovery; it never raises and search keeps answering.
    assert store_a.search.retry_deferred_search_recovery() is False
    assert store_a.search.retry_deferred_search_recovery() is False
    assert ids(backend, scope_a, "web_search") == [rows[3]]
