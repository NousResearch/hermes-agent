import { useEffect, useState } from "react";
import { api, type SessionMessage } from "@/lib/api";
import { errorMessage } from "@/lib/api-error";

/** One session row's transcript: the latest page once expanded, then older pages on request. */
export function useTranscript(sessionId: string, profile: string | undefined, isExpanded: boolean) {
  const [messages, setMessages] = useState<SessionMessage[] | null>(null);
  const [earlierCursor, setEarlierCursor] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isExpanded || messages !== null) return;
    let cancelled = false;
    api
      .getSessionMessages(sessionId, profile)
      .then((resp) => {
        if (cancelled) return;
        setMessages(resp.messages);
        setEarlierCursor(resp.pagination?.next_cursor ?? null);
      })
      .catch((err) => {
        if (!cancelled) setError(errorMessage(err));
      });
    return () => {
      cancelled = true;
    };
  }, [isExpanded, sessionId, profile, messages]);

  const showEarlier = async () => {
    if (!earlierCursor) return;
    setError(null);
    try {
      const older = await api.getSessionMessages(sessionId, profile, earlierCursor);
      setMessages((shown) => [...older.messages, ...(shown ?? [])]);
      setEarlierCursor(older.pagination?.next_cursor ?? null);
    } catch (err) {
      setError(errorMessage(err));
    }
  };

  return { messages, error, onShowEarlier: earlierCursor ? showEarlier : undefined };
}
