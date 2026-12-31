/**
 * SessionSearchDialog — ⌘K search over every chat (FTS5 via
 * `/api/sessions/search`), rendered as a Claude-style command palette.
 *
 * Read-only navigation: a hit resumes that session in the embedded chat
 * (`/chat?resume=<id>`), the same contract the thread list uses. Failures stay
 * inside the dialog so the terminal pane keeps working.
 *
 * The parent mounts this component only while the palette is open, so every
 * open starts from empty state without an effect that resets it.
 */

import { Search, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router";

import { useI18n } from "@/i18n";
import { api, type SessionSearchResult } from "@/lib/api";
import { cn, timeAgo } from "@/lib/utils";

interface SessionSearchDialogProps {
  onClose: () => void;
  profile?: string;
}

const DEBOUNCE_MS = 220;
const MIN_QUERY = 2;

/** One settled search: the query it belongs to plus its outcome. Keeping the
 *  query alongside the rows lets the render derive "stale" instead of clearing
 *  state from inside an effect. */
interface SearchState {
  query: string;
  rows: SessionSearchResult[];
  busy: boolean;
  failed: boolean;
}

const EMPTY_STATE: SearchState = { query: "", rows: [], busy: false, failed: false };

export function SessionSearchDialog({ onClose, profile }: SessionSearchDialogProps) {
  const { t } = useI18n();
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [state, setState] = useState<SearchState>(EMPTY_STATE);
  const inputRef = useRef<HTMLInputElement>(null);
  const requestRef = useRef(0);

  const trimmed = query.trim();

  useEffect(() => {
    // Focus after paint so the dialog's mount settles first.
    const frame = requestAnimationFrame(() => inputRef.current?.focus());
    return () => cancelAnimationFrame(frame);
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    if (trimmed.length < MIN_QUERY) return;
    const ticket = ++requestRef.current;
    const timer = window.setTimeout(() => {
      setState({ query: trimmed, rows: [], busy: true, failed: false });
      api
        .searchSessions(trimmed, { profile, order: "recent" })
        .then((response) => {
          if (requestRef.current !== ticket) return;
          setState({ query: trimmed, rows: response.results ?? [], busy: false, failed: false });
        })
        .catch(() => {
          if (requestRef.current !== ticket) return;
          setState({ query: trimmed, rows: [], busy: false, failed: true });
        });
    }, DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [trimmed, profile]);

  // Only trust state that belongs to the query currently in the box.
  const settled = state.query === trimmed ? state : null;

  return (
    <div
      className="fixed inset-0 z-[70] flex items-start justify-center bg-black/60 px-4 pt-[12vh]"
      onClick={onClose}
      role="presentation"
    >
      <div
        aria-label={t.claudeNav.search}
        aria-modal="true"
        className={cn(
          "w-[min(42rem,calc(100vw-2rem))] overflow-hidden rounded-xl",
          "border border-current/15 bg-background-base shadow-2xl",
        )}
        onClick={(event) => event.stopPropagation()}
        role="dialog"
      >
        <div className="flex items-center gap-2 border-b border-current/10 px-4 py-3">
          <Search className="h-4 w-4 shrink-0 text-text-tertiary" />
          <input
            ref={inputRef}
            aria-label={t.claudeNav.search}
            className="min-w-0 flex-1 bg-transparent text-sm text-midground outline-none placeholder:text-text-tertiary"
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && settled && settled.rows.length > 0) {
                const first = settled.rows[0];
                const id = first.session_id || first.id;
                if (id) {
                  onClose();
                  navigate(`/chat?resume=${encodeURIComponent(id)}`);
                }
              }
            }}
            placeholder={t.claudeNav.searchPlaceholder}
            type="text"
            value={query}
          />
          <button
            aria-label={t.common.close}
            className="rounded-md p-1 text-text-tertiary hover:bg-current/10 hover:text-midground"
            onClick={onClose}
            type="button"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="max-h-[min(26rem,60vh)] overflow-y-auto py-1">
          {trimmed.length < MIN_QUERY ? null : !settled || (settled.busy && settled.rows.length === 0) ? (
            <p className="px-4 py-3 text-xs text-text-tertiary">{t.claudeNav.loading}</p>
          ) : settled.failed ? (
            <p className="px-4 py-3 text-xs text-destructive">{t.claudeNav.searchFailed}</p>
          ) : settled.rows.length === 0 ? (
            <p className="px-4 py-3 text-xs text-text-tertiary">{t.claudeNav.searchEmpty}</p>
          ) : (
            <ul className="flex flex-col">
              {settled.rows.slice(0, 40).map((result) => {
                const id = result.session_id || result.id;
                return (
                  <li key={`${id}-${result.started_at}`}>
                    <button
                      className="flex w-full flex-col gap-0.5 px-4 py-2 text-left hover:bg-current/10"
                      onClick={() => {
                        if (!id) return;
                        onClose();
                        navigate(`/chat?resume=${encodeURIComponent(id)}`);
                      }}
                      type="button"
                    >
                      <span className="flex w-full items-baseline gap-2">
                        <span className="min-w-0 flex-1 truncate text-sm text-midground">
                          {result.title?.trim() || t.claudeNav.untitled}
                        </span>
                        <span className="shrink-0 text-[0.6875rem] text-text-tertiary">
                          {timeAgo(result.last_active || result.session_started || 0)}
                        </span>
                      </span>
                      {result.snippet ? (
                        <span className="line-clamp-2 text-xs text-text-secondary">
                          {result.snippet}
                        </span>
                      ) : null}
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}
