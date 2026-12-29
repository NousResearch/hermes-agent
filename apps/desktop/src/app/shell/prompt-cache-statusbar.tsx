import type { PromptCacheMiss } from "@hermes/shared";
import { useMemo } from "react";

import type { StatusbarItem } from "@/app/shell/statusbar-controls";
import {
  DropdownMenuLabel,
  DropdownMenuSeparator,
} from "@/components/ui/dropdown-menu";
import { useI18n } from "@/i18n";
import type {
  PromptCacheCopy,
  PromptCacheMissCause,
  PromptCacheMissConfidence,
} from "@/i18n/types_prompt_cache";
import { Flame, Snowflake } from "@/lib/icons";
import { promptCacheUntilLabel, usePromptCacheState } from "@/lib/statusbar";

/** The prompt cache's live/cold pill. Two states, judged at the deadline: live (the next message reuses
 *  the cache), with the time left so you know whether you can step away, or cold (it re-processes the whole
 *  prompt). A keep-alive's `session.usage` frame moves the deadline on, so a covered pause stays live. Once a
 *  reply was observed it opens a read-only drilldown: the last miss with its probable cause and confidence,
 *  expected rebuilds counted apart from surprises, provider-reported writes apart from Hermes' estimate, and
 *  whose cache it is. A route with no known cache window shows a neutral pill only for that drilldown. */
export function usePromptCacheStatusbarItem(
  warmUntil: number | undefined,
  miss?: PromptCacheMiss,
  reportedRetention?: string,
  lastReadTokens?: number,
): StatusbarItem {
  const copy = useI18n().t.shell.statusbar.promptCache;
  const { live, timeLeft } = usePromptCacheState(warmUntil);

  return useMemo<StatusbarItem>(() => {
    const unknown = live === undefined;
    const state = unknown
      ? copy.unknownTitle
      : live
        ? copy.liveTitle(promptCacheUntilLabel(warmUntil ?? 0))
        : copy.coldTitle;
    const retention = reportedRetention
      ? unknown
        ? copy.retentionUnknown(reportedRetention, lastReadTokens)
        : copy.retentionKnown(reportedRetention, lastReadTokens)
      : undefined;

    return {
      className: unknown
        ? "text-(--ui-text-tertiary)"
        : live
          ? "text-ds-success"
          : "text-ds-warning",
      hidden: unknown && !miss && !retention,
      icon: unknown ? undefined : live ? (
        <Flame className="size-3" />
      ) : (
        <Snowflake className="size-3" />
      ),
      id: "prompt-cache",
      label: unknown
        ? copy.unknown
        : live
          ? `${copy.live} · ${timeLeft}`
          : copy.cold,
      title: retention ? (unknown ? retention : `${state}. ${retention}`) : state,
      toggleLabel: copy.toggle,
      ...(miss
        ? {
            menuAlign: "end" as const,
            menuClassName: "w-80 p-1",
            menuContent: (
              <PromptCacheMissPanel copy={copy} miss={miss} state={state} />
            ),
            variant: "menu" as const,
          }
        : { variant: "text" as const }),
    };
  }, [copy, lastReadTokens, live, miss, reportedRetention, timeLeft, warmUntil]);
}

// Headings use the menu's label style; the explanation lines are plain sentences, so they keep their case.
const LINE = "px-2 py-1 text-xs leading-snug whitespace-normal";
const MUTED = `${LINE} text-(--ui-text-tertiary)`;

interface PanelProps {
  copy: PromptCacheCopy;
  miss: PromptCacheMiss;
  state: string;
}

function PromptCacheMissPanel({ copy, miss, state }: PanelProps) {
  const last = miss.last;
  const cause = last
    ? (copy.missCause[last.cause as PromptCacheMissCause] ?? last.cause)
    : undefined;

  const confidence = last
    ? (copy.missConfidence[last.confidence as PromptCacheMissConfidence] ??
      last.confidence)
    : undefined;

  const unreported = miss.observed === "unreported";
  const counted = miss.expected + miss.surprises > 0;
  const written = miss.written_tokens ?? 0;
  const children = miss.children;

  return (
    <>
      <DropdownMenuLabel>{copy.toggle}</DropdownMenuLabel>
      <div className={MUTED}>{state}</div>
      <DropdownMenuSeparator />
      <DropdownMenuLabel>{copy.missHeading}</DropdownMenuLabel>
      {unreported && (
        <div className={MUTED}>
          {counted || last ? copy.missReplyUnreported : copy.missUnreported}
        </div>
      )}
      {last ? (
        <>
          <div
            className={`${LINE} text-foreground first-letter:uppercase`}
            data-testid="prompt-cache-miss-last"
          >
            {cause} · {confidence} · {promptCacheUntilLabel(last.at)}
          </div>
          <div className={MUTED}>
            {copy.missLastTokens(
              last.read_tokens.toLocaleString(),
              last.write_tokens == null
                ? copy.missWriteUnknown
                : last.write_tokens.toLocaleString(),
            )}
          </div>
        </>
      ) : (
        !unreported && <div className={MUTED}>{copy.missNone}</div>
      )}
      {(counted || !unreported) && (
        <div className={MUTED}>
          {copy.missCounts(miss.expected, miss.surprises)}
        </div>
      )}
      {written > 0 && (
        <div className={MUTED}>
          {copy.missWritten(written.toLocaleString())}
        </div>
      )}
      {miss.recached_tokens > 0 && (
        <div className={MUTED}>
          {copy.missRecached(miss.recached_tokens.toLocaleString())}
        </div>
      )}
      {children && (
        <div className={MUTED} data-testid="prompt-cache-miss-children">
          {copy.missChildren(children.expected, children.surprises)}
        </div>
      )}
      <DropdownMenuSeparator />
      <div className={MUTED} data-testid="prompt-cache-miss-scope">
        {miss.scope === "child" ? copy.scopeChild : copy.scopeMain}
      </div>
    </>
  );
}
