import { useEffect, useRef, useState } from "react";
import { api, type SessionInfo, type SessionMessage } from "@/lib/api";
import { errorMessage } from "@/lib/api-error";
import { shouldRefreshExpandedTranscript } from "@/lib/session-refresh";

/** Keep the opened transcript current without discarding earlier pages the reader loaded. */
export function useTranscript(
  { id: sessionId, profile, message_count: messageCount, last_active: lastActive }:
    Pick<SessionInfo, "id" | "profile" | "message_count" | "last_active">,
  isExpanded: boolean,
) {
  const [messages, setMessages] = useState<SessionMessage[] | null>(null);
  const [earlierCursor, setEarlierCursor] = useState<string | null>(null);
  const [pageCount, setPageCount] = useState(1);
  // Here and not in the list: the request outlives a collapsed row.
  const [loadingEarlier, setLoadingEarlier] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const loaded = useRef<{ messageCount: number; lastActive: number } | null>(null);
  const reachedStart = pageCount > 1 && earlierCursor === null;

  useEffect(() => {
    if (!isExpanded || loadingEarlier) return;
    const previous = loaded.current;
    if (previous && !shouldRefreshExpandedTranscript(
      previous.messageCount, previous.lastActive, messageCount, lastActive,
    )) return;

    let cancelled = false;
    const refresh = async () => {
      try {
        // The server follows session continuations. Rebuild the opened pages
        // with fresh cursors so appends or compactions cannot leave gaps.
        const latest = await api.getSessionMessages(sessionId, profile);
        const pages = [latest.messages];
        let cursor = latest.pagination?.next_cursor ?? null;
        while (!cancelled && cursor && (reachedStart || pages.length < pageCount)) {
          const older = await api.getSessionMessages(sessionId, profile, cursor);
          pages.push(older.messages);
          cursor = older.pagination?.next_cursor ?? null;
        }
        if (cancelled) return;
        loaded.current = { messageCount, lastActive };
        setMessages(pages.reverse().flat());
        setEarlierCursor(cursor);
        setError(null);
      } catch (err) {
        if (!cancelled) setError(errorMessage(err));
      }
    };
    void refresh();
    return () => {
      cancelled = true;
    };
  }, [isExpanded, sessionId, profile, messageCount, lastActive, pageCount, reachedStart, loadingEarlier]);

  const showEarlier = async () => {
    if (!earlierCursor || loadingEarlier) return;
    setLoadingEarlier(true);
    setError(null);
    try {
      const older = await api.getSessionMessages(sessionId, profile, earlierCursor);
      setMessages((shown) => [...older.messages, ...(shown ?? [])]);
      setEarlierCursor(older.pagination?.next_cursor ?? null);
      setPageCount((count) => count + 1);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoadingEarlier(false);
    }
  };

  return { messages, error, loadingEarlier, onShowEarlier: earlierCursor ? showEarlier : undefined };
}
