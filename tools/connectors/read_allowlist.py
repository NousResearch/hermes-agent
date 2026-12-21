"""The hosted connector tools a script may call through ``hermes connectors call`` / ``connector_call``.

Data, not policy code: connector slug -> the vendor tool slugs (as the Portal tools listing and
execute use them) a check script needs to read. Hosted tools carry no ``readOnlyHint``, and the
Portal's own ``facet`` classification is a heuristic (it marks some creating calls ``read``), so a
hosted tool runs only when it is listed here AND the Portal listing still marks it ``read``.
Anything else is refused. Add a row only for a tool that cannot change anything on the account.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

READ_ALLOWLIST: Mapping[str, frozenset[str]] = MappingProxyType({
    "gmail": frozenset({
        "GMAIL_FETCH_EMAILS", "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", "GMAIL_FETCH_MESSAGE_BY_THREAD_ID",
        "GMAIL_LIST_MESSAGES", "GMAIL_LIST_THREADS", "GMAIL_LIST_HISTORY", "GMAIL_LIST_LABELS",
        "GMAIL_GET_LABEL", "GMAIL_LIST_DRAFTS", "GMAIL_GET_DRAFT", "GMAIL_GET_PROFILE", "GMAIL_WHO_AM_I",
    }),
    "googlecalendar": frozenset({
        "GOOGLECALENDAR_EVENTS_LIST", "GOOGLECALENDAR_EVENTS_LIST_ALL_CALENDARS", "GOOGLECALENDAR_EVENTS_GET",
        "GOOGLECALENDAR_EVENTS_INSTANCES", "GOOGLECALENDAR_FIND_EVENT", "GOOGLECALENDAR_FIND_FREE_SLOTS",
        "GOOGLECALENDAR_FREE_BUSY_QUERY", "GOOGLECALENDAR_LIST_CALENDARS", "GOOGLECALENDAR_CALENDAR_LIST_GET",
        "GOOGLECALENDAR_GET_CALENDAR", "GOOGLECALENDAR_GET_CURRENT_DATE_TIME", "GOOGLECALENDAR_SYNC_EVENTS",
    }),
    "slack": frozenset({
        "SLACK_FETCH_CONVERSATION_HISTORY", "SLACK_FETCH_MESSAGE_THREAD_FROM_A_CONVERSATION",
        "SLACK_FIND_CHANNELS", "SLACK_FIND_USERS", "SLACK_FIND_USER_BY_EMAIL_ADDRESS",
        "SLACK_LIST_CONVERSATIONS", "SLACK_LIST_ALL_CHANNELS", "SLACK_LIST_UNREAD_CHANNEL_MESSAGES",
        "SLACK_RETRIEVE_CONVERSATION_INFORMATION", "SLACK_RETRIEVE_DETAILED_USER_INFORMATION",
        "SLACK_SEARCH_MESSAGES", "SLACK_SEARCH_ALL",
    }),
    "notion": frozenset({
        "NOTION_SEARCH_NOTION_PAGE", "NOTION_RETRIEVE_PAGE", "NOTION_FETCH_DATABASE", "NOTION_QUERY_DATABASE",
        "NOTION_QUERY_DATABASE_WITH_FILTER", "NOTION_GET_PAGE_MARKDOWN", "NOTION_FETCH_BLOCK_CONTENTS",
        "NOTION_FETCH_COMMENTS", "NOTION_GET_ABOUT_ME",
    }),
    "linear": frozenset({
        "LINEAR_LIST_LINEAR_ISSUES", "LINEAR_GET_LINEAR_ISSUE", "LINEAR_SEARCH_ISSUES",
        "LINEAR_LIST_ISSUES_BY_TEAM_ID", "LINEAR_LIST_LINEAR_PROJECTS", "LINEAR_GET_LINEAR_PROJECT",
        "LINEAR_LIST_COMMENTS", "LINEAR_GET_COMMENT", "LINEAR_GET_CURRENT_USER", "LINEAR_LIST_LINEAR_TEAMS",
    }),
})
