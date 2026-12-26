import { useEffect, useState } from "react";
import { Activity } from "lucide-react";
import { Card, CardContent } from "@nous-research/ui/ui/components/card";
import { api, type ContextBudgetResponse } from "@/lib/api";
import { errorMessage } from "@/lib/api-error";
import { formatBytes, formatTokenCount, windowShare } from "@/lib/context-budget";

/**
 * Read-only context-window budget card (System page).
 *
 * Shows what fills the model's window before a single message: system prompt, tool
 * schemas, memory and the skills index, each with its share of the window, plus the
 * skills directory's on-disk bloat. Data comes from `/api/ops/context-budget`
 * (`hermes_cli.prompt_size.compute_prompt_breakdown`, the same offline inspection
 * `hermes prompt-size` prints), so the card, the CLI and `hermes doctor` agree.
 *
 * Every token count is an ESTIMATE (the server has no tokenizer, it scales UTF-8
 * bytes): the card says so rather than presenting them as exact. A share is only
 * shown when the model window is known.
 */

export function ContextBudgetCard() {
  const [data, setData] = useState<ContextBudgetResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    api
      .getContextBudget()
      .then((d) => alive && setData(d))
      .catch((e: unknown) => alive && setError(errorMessage(e)));
    return () => {
      alive = false;
    };
  }, []);

  return (
    <Card data-testid="context-budget-card">
      <CardContent className="flex flex-col gap-4 py-4">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-muted-foreground" />
          <span className="text-sm font-medium">Context budget</span>
          <span className="text-xs text-muted-foreground">
            Token estimates for a fresh session: what the model carries before the conversation.
          </span>
        </div>

        {error && (
          <p className="text-sm text-destructive" role="alert">
            Could not read the context budget: {error}
          </p>
        )}
        {!error && !data && <p className="text-sm text-muted-foreground">Measuring…</p>}

        {data && (
          <>
            <div className="flex flex-col gap-1 font-mono text-xs">
              {data.context.categories.map((category) => (
                <div key={category.id} className="flex items-center gap-3" data-testid={`context-row-${category.id}`}>
                  <span className="w-32 shrink-0 text-muted-foreground">{category.label}</span>
                  <span className="w-20 shrink-0 text-right">{formatTokenCount(category.tokens)} tok</span>
                  <span className="w-28 shrink-0 text-muted-foreground">{windowShare(category.percent_of_window)}</span>
                </div>
              ))}
              <div className="mt-1 flex items-center gap-3 border-t border-border pt-2" data-testid="context-static-total">
                <span className="w-32 shrink-0 font-medium">Static overhead</span>
                <span className="w-20 shrink-0 text-right">{formatTokenCount(data.context.static_tokens)} tok</span>
                <span className="w-28 shrink-0 text-muted-foreground">
                  {windowShare(data.context.static_percent_of_window)}
                </span>
              </div>
            </div>
            {data.context.context_length === 0 && (
              <p className="text-xs text-muted-foreground">
                Context window unknown for {data.model || "this model"}: set model.context_length to see the share.
              </p>
            )}

            <div className="flex flex-col gap-1 text-xs" data-testid="skills-bloat">
              <p>
                <span className="font-medium">{data.skills.installed_count} skills installed</span>
                <span className="text-muted-foreground">
                  {" "}
                  · {data.skills.loaded_count} loaded in this session's index ·{" "}
                  {formatBytes(data.skills.total_skill_md_bytes)} of SKILL.md on disk ·{" "}
                  {formatBytes(data.skills.index_bytes)} in the always-on index
                </span>
              </p>
              {data.skills.installed_count > data.skills.loaded_count && (
                <p className="text-muted-foreground">
                  {data.skills.installed_count - data.skills.loaded_count} installed skill(s) are not in the
                  index (check posture/config); each is still disk bloat.
                </p>
              )}
              {data.skills.top.length > 0 && (
                <ul className="mt-1 flex flex-col gap-0.5 font-mono text-muted-foreground">
                  {data.skills.top.map((entry) => (
                    <li key={entry.name} className="flex gap-3">
                      <span className="w-48 shrink-0 truncate">{entry.name}</span>
                      <span className="w-20 shrink-0 text-right">
                        {entry.skill_md_bytes === null ? "n/a" : formatBytes(entry.skill_md_bytes)}
                      </span>
                      <span>{formatBytes(entry.index_line_bytes)} index</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
