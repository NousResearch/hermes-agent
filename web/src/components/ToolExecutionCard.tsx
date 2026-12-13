import { Badge } from "@madronis/react";
import { CheckCircle2, ChevronDown, ChevronRight, Loader2, Terminal, XCircle } from "lucide-react";
import type React from "react";
import { useState } from "react";
import type { LiveToolRun } from "@/api/types";

export interface ToolExecutionCardProps {
  tool: LiveToolRun;
}

export function ToolExecutionCard({ tool }: ToolExecutionCardProps): React.JSX.Element {
  const [expanded, setExpanded] = useState(tool.status === "failed");

  const statusTone =
    tool.status === "running" ? "accent" : tool.status === "succeeded" ? "ok" : "danger";
  const statusLabel =
    tool.status === "running" ? "Running" : tool.status === "succeeded" ? "Completed" : "Failed";

  return (
    <article
      aria-label={`Tool ${tool.name} ${statusLabel}`}
      className="rounded-lg border border-line-subtle bg-inset/80 p-3"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          {tool.status === "running" ? (
            <Loader2
              aria-hidden="true"
              className="h-4 w-4 shrink-0 animate-spin text-accent-text"
            />
          ) : tool.status === "succeeded" ? (
            <CheckCircle2 aria-hidden="true" className="h-4 w-4 shrink-0 text-status-ok-fg" />
          ) : (
            <XCircle aria-hidden="true" className="h-4 w-4 shrink-0 text-status-danger-fg" />
          )}
          <Terminal aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-content-muted" />
          <code className="truncate text-xs font-semibold text-content">{tool.name}</code>
          <span className="truncate text-xs text-content-muted">{tool.summary}</span>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {tool.durationMs !== undefined ? (
            <span className="tabular-nums text-[11px] text-content-muted">
              {tool.durationMs} ms
            </span>
          ) : null}
          <Badge tone={statusTone}>{statusLabel}</Badge>
          {tool.preview ? (
            <button
              aria-expanded={expanded}
              aria-label={expanded ? `Hide ${tool.name} output` : `Show ${tool.name} output`}
              className="inline-flex h-6 w-6 items-center justify-center rounded border border-line-subtle bg-surface text-content-secondary hover:border-accent hover:text-content"
              onClick={() => setExpanded((prev) => !prev)}
              type="button"
            >
              {expanded ? (
                <ChevronDown aria-hidden="true" className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight aria-hidden="true" className="h-3.5 w-3.5" />
              )}
            </button>
          ) : null}
        </div>
      </div>

      {expanded && tool.preview ? (
        <pre className="mt-2.5 max-h-48 overflow-auto whitespace-pre-wrap break-words rounded-md border border-line-subtle bg-canvas p-2.5 text-xs text-content-secondary">
          <code>{tool.preview}</code>
        </pre>
      ) : null}
    </article>
  );
}
