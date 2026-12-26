import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, ListChecks, RefreshCw } from "lucide-react";

import { ConfirmDialog } from "@/components/ConfirmDialog";
import { api, type SessionMaintenanceEntry } from "@/lib/api";
import { errorMessage } from "@/lib/api-error";
import { Badge } from "@nous-research/ui/ui/components/badge";
import { Button } from "@nous-research/ui/ui/components/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@nous-research/ui/ui/components/card";
import { Spinner } from "@nous-research/ui/ui/components/spinner";

interface PendingClear {
  sessionId: string;
  admissionId: string;
  text: string;
}

/**
 * Turn-queue maintenance for busy or wedged sessions: how many messages wait
 * behind each active turn and which lost (unknown) admissions block them.
 * Clearing reuses the same fenced acknowledgement as `hermes sessions discard`.
 */
export function MaintenancePanel() {
  const [sessions, setSessions] = useState<SessionMaintenanceEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState<PendingClear | null>(null);
  const [clearing, setClearing] = useState(false);
  const [reloadToken, setReloadToken] = useState(0);

  const refresh = useCallback(() => {
    setLoading(true);
    setError(null);
    setReloadToken((token) => token + 1);
  }, []);

  useEffect(() => {
    let cancelled = false;
    api
      .getSessionMaintenance()
      .then((response) => {
        if (!cancelled) setSessions(response.sessions);
      })
      .catch((exc: unknown) => {
        if (!cancelled) setError(errorMessage(exc));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [reloadToken]);

  const clear = async () => {
    if (!pending) return;
    setClearing(true);
    try {
      await api.discardStuckTurn(pending.sessionId, pending.admissionId);
      setPending(null);
      refresh();
    } catch (exc) {
      setError(errorMessage(exc));
    } finally {
      setClearing(false);
    }
  };

  return (
    <Card className="min-w-0 max-w-full overflow-hidden">
      <CardHeader className="min-w-0">
        <div className="flex min-w-0 items-center gap-2">
          <ListChecks className="h-5 w-5 shrink-0 text-muted-foreground" />
          <CardTitle className="min-w-0 truncate text-base">Turn queue</CardTitle>
          <Button
            outlined
            onClick={refresh}
            disabled={loading}
            className="ml-auto gap-1.5"
            aria-label="Refresh turn queue"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </Button>
        </div>
        <p className="text-xs text-muted-foreground">
          Messages waiting behind a busy turn, and lost turns that block a session
          until they are acknowledged.
        </p>
      </CardHeader>

      <CardContent className="grid min-w-0 gap-3">
        {loading && sessions.length === 0 ? (
          <div className="flex items-center justify-center py-6">
            <Spinner className="text-2xl text-primary" />
          </div>
        ) : error ? (
          <div className="flex min-w-0 items-start gap-2 border border-destructive/40 bg-destructive/5 p-3 text-xs text-destructive">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span className="min-w-0 break-words">{error}</span>
          </div>
        ) : sessions.length === 0 ? (
          <p className="py-2 text-xs text-muted-foreground">
            No queued or stuck turns.
          </p>
        ) : (
          sessions.map((session) => (
            <div
              key={session.session_id}
              className="flex min-w-0 flex-col gap-2 border border-border p-3"
            >
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <span className="min-w-0 truncate font-mondwest normal-case text-sm font-medium">
                  {session.title || session.session_id}
                </span>
                <Badge tone="outline" className="shrink-0 text-xs">
                  {session.queued} queued
                </Badge>
                <Badge
                  tone={session.stuck > 0 ? "warning" : "outline"}
                  className="shrink-0 text-xs"
                >
                  {session.stuck} stuck
                </Badge>
                <span className="min-w-0 truncate font-mono-ui text-[11px] text-text-tertiary">
                  {session.session_id}
                </span>
              </div>

              {session.admissions.map((admission) => (
                <div
                  key={admission.admission_id}
                  className="flex min-w-0 flex-col gap-2 border border-warning/30 bg-warning/5 p-2 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="flex min-w-0 flex-1 flex-col gap-1">
                    <span className="min-w-0 break-words text-xs">
                      {admission.text || "(no text)"}
                    </span>
                    <span className="font-mono-ui text-[11px] text-text-tertiary">
                      seq {admission.seq} · {admission.short_id}
                    </span>
                  </div>
                  <Button
                    destructive
                    outlined
                    className="shrink-0 self-start text-xs sm:self-center"
                    onClick={() =>
                      setPending({
                        sessionId: session.session_id,
                        admissionId: admission.admission_id,
                        text: admission.text,
                      })
                    }
                  >
                    Clear stuck turn
                  </Button>
                </div>
              ))}
            </div>
          ))
        )}
      </CardContent>

      <ConfirmDialog
        open={pending !== null}
        title="Clear this stuck turn?"
        destructive
        loading={clearing}
        confirmLabel="Clear turn"
        onCancel={() => {
          if (!clearing) setPending(null);
        }}
        onConfirm={() => void clear()}
        description={
          "The lost turn is NOT replayed: its message stays in the transcript to resend. " +
          "Messages queued behind it will run in order once it is cleared." +
          (pending?.text ? `\n\nLost turn: ${pending.text}` : "")
        }
      />
    </Card>
  );
}
