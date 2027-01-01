import type { SessionInfo, SessionSearchResult } from '@/hermes'

// The backend's FTS layer wraps matched terms in literal '>>>' / '<<<'
// highlight markers (sqlite snippet() delimiters — see persistence/sqlite/conversation/_store/search.py).
// The sidebar renders the snippet as plain text, so the markers must be
// stripped or a search for "foo" paints rows titled ">>>foo<<<".
// Exported for tests.
export function stripFtsMarkers(snippet: string): string {
  return snippet.replaceAll('>>>', '').replaceAll('<<<', '')
}

// The backend already ships the real session title on every search hit
// (web_routers/sessions.py add_lineage_result enriches each result via
// get_session_rich_row). Map it onto the synthesized row so the sidebar
// paints the actual name; the snippet stays as the preview. Untitled
// sessions keep today's snippet fallback via sessionTitle().
// Exported for tests.
export function searchResultToSession(result: SessionSearchResult): SessionInfo {
  const ts = result.session_started ?? Date.now() / 1000

  return {
    archived: result.archived ?? false,
    cwd: result.cwd ?? null,
    ended_at: null,
    id: result.session_id,
    _lineage_root_id: result.lineage_root ?? null,
    input_tokens: 0,
    is_active: false,
    last_active: result.last_active ?? ts,
    message_count: 0,
    model: result.model ?? null,
    output_tokens: 0,
    preview: stripFtsMarkers(result.snippet ?? '').trim() || null,
    // The profile that served the hit owns every action the synthesized row offers. Older
    // gateways omit it; the caller then keeps the requested scope (or the ambient owner).
    ...(result.profile?.trim() ? { profile: result.profile.trim() } : {}),
    source: result.source ?? null,
    created_source: result.created_source,
    started_at: ts,
    title: result.title?.trim() || null,
    tool_call_count: 0
  }
}
