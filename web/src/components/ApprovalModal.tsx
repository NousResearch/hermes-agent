import { Badge, Button } from "@madronis/react";
import { ShieldAlert, ShieldCheck, ShieldOff } from "lucide-react";
import type React from "react";
import { useEffect, useId, useRef } from "react";
import type { ApprovalChoice, PendingApproval } from "@/api/types";

export interface ApprovalModalProps {
  request: PendingApproval | null;
  pendingCount?: number;
  submitting?: boolean;
  onRespond: (callId: string, choice: ApprovalChoice) => void;
}

export function ApprovalModal({
  request,
  pendingCount = 1,
  submitting = false,
  onRespond,
}: ApprovalModalProps): React.JSX.Element | null {
  const titleId = useId();
  const descId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const denyButtonRef = useRef<HTMLButtonElement | null>(null);
  const onRespondRef = useRef(onRespond);
  const submittingRef = useRef(submitting);

  useEffect(() => {
    onRespondRef.current = onRespond;
    submittingRef.current = submitting;
  }, [onRespond, submitting]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!request || !dialog) {
      return;
    }
    const previousFocus =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;
    denyButtonRef.current?.focus();
    if (!dialog.contains(document.activeElement)) {
      dialog.focus();
    }

    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        if (!submittingRef.current) {
          onRespondRef.current(request.callId, "deny");
        }
        return;
      }
      if (event.key !== "Tab") {
        return;
      }
      const focusable = Array.from(
        dialog.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      );
      const first = focusable[0];
      const last = focusable.at(-1);
      if (!first || !last) {
        event.preventDefault();
        dialog.focus();
        return;
      }
      if (
        event.shiftKey &&
        (document.activeElement === first || !dialog.contains(document.activeElement))
      ) {
        event.preventDefault();
        last.focus();
      } else if (
        !event.shiftKey &&
        (document.activeElement === last || !dialog.contains(document.activeElement))
      ) {
        event.preventDefault();
        first.focus();
      }
    };

    window.addEventListener("keydown", handleKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleKeyDown, true);
      if (previousFocus?.isConnected) {
        previousFocus.focus();
      }
    };
  }, [request]);

  if (!request) {
    return null;
  }

  return (
    <div
      aria-describedby={descId}
      aria-labelledby={titleId}
      aria-modal="true"
      className="fixed inset-0 z-50 flex items-center justify-center bg-overlay-scrim p-4 backdrop-blur-xs"
      data-testid="approval-modal"
      role="alertdialog"
    >
      <button
        aria-label="Deny approval and close dialog"
        className="fixed inset-0 h-full w-full cursor-default border-0 bg-transparent p-0"
        disabled={submitting}
        onClick={() => onRespond(request.callId, "deny")}
        tabIndex={-1}
        type="button"
      />
      <div
        className="relative z-10 w-full max-w-lg rounded-xl border border-line-strong bg-surface p-6 shadow-overlay"
        ref={dialogRef}
        tabIndex={-1}
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <span className="inline-flex h-9 w-9 items-center justify-center rounded-lg bg-sev-high-bg text-sev-high-fg">
              <ShieldAlert aria-hidden="true" className="h-5 w-5" />
            </span>
            <div>
              <h2 className="m-0 text-base font-semibold text-content" id={titleId}>
                Tool Approval Required
              </h2>
              <p className="m-0 text-xs text-content-muted">
                Session:{" "}
                <code className="font-semibold text-content" data-testid="approval-session-id">
                  {request.sessionId || "active"}
                </code>{" "}
                · Tool: <code className="text-accent-text">{request.tool}</code> · Call{" "}
                <code>{request.callId}</code>
              </p>
            </div>
          </div>
          <div className="flex shrink-0 flex-col items-end gap-1">
            <Badge severity={request.risk}>{request.risk.toUpperCase()} RISK</Badge>
            {pendingCount > 1 ? (
              <span
                className="rounded border border-line-subtle bg-inset px-1.5 py-0.5 text-[11px] font-medium text-content-muted"
                data-testid="approval-queue-count"
              >
                1 of {pendingCount}
              </span>
            ) : null}
          </div>
        </div>

        <p className="mt-4 text-sm text-content-secondary" id={descId}>
          {request.reason || "This gated tool invocation requires explicit human confirmation."}
        </p>

        <div className="mt-3 rounded-lg border border-line-subtle bg-inset p-3">
          <div className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-content-muted">
            Redacted Command Preview
          </div>
          <pre className="m-0 max-h-40 overflow-auto whitespace-pre-wrap break-all text-xs text-content">
            <code>{request.commandPreview}</code>
          </pre>
        </div>

        <p className="mt-3 text-xs text-content-muted">
          Press <kbd className="rounded border border-line-subtle bg-inset px-1.5 py-0.5">Esc</kbd>{" "}
          at any time to fail closed and deny this invocation.
        </p>

        <div className="mt-5 flex flex-wrap items-center justify-end gap-2">
          <Button
            disabled={submitting}
            leftIcon={<ShieldOff aria-hidden="true" className="h-4 w-4" />}
            onClick={() => onRespond(request.callId, "deny")}
            ref={denyButtonRef}
            variant="danger"
          >
            Deny (Esc)
          </Button>
          <Button
            disabled={submitting}
            onClick={() => onRespond(request.callId, "approve_session")}
            variant="secondary"
          >
            Approve Session
          </Button>
          <Button
            disabled={submitting}
            leftIcon={<ShieldCheck aria-hidden="true" className="h-4 w-4" />}
            onClick={() => onRespond(request.callId, "approve_once")}
            variant="primary"
          >
            Approve Once
          </Button>
        </div>
      </div>
    </div>
  );
}
