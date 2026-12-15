import { useStore } from "@nanostores/react";
import { useEffect, useState } from "react";

import { requestComposerSubmit } from "@/app/chat/composer/focus";
import { Button } from "@/components/ui/button";
import { Codicon } from "@/components/ui/codicon";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { Tip } from "@/components/ui/tooltip";
import type { HermesPrMergeMethod, HermesPrMergePolicy } from "@/global";
import { useI18n } from "@/i18n";
import type { PrAutomationTranslations } from "@/i18n/types_pr_automation";
import { repairPrompt, type WatchSuspendReason } from "@/lib/pr-feedback-watch";
import { cn } from "@/lib/utils";
import { notifyError } from "@/store/notifications";
import {
  $prMergeBusy,
  $prMergePolicy,
  $prWatches,
  armPrWatch,
  composerTargetForChat,
  disarmPrWatch,
  dismissRepairDraft,
  type PrWatchEntry,
  prWatchKey,
  refreshMergePolicy,
  requestAutoMerge,
  resumePrWatch,
  reviewChatId,
  revokeAutoMerge,
} from "@/store/pr-automation";
import {
  $reviewScopeTarget,
  $reviewShipInfo,
  reviewRepoCwd,
} from "@/store/review";
import { $selectedStoredSessionId } from "@/store/session";

const ICON = "0.8rem";
const ROW = "flex min-w-0 items-center gap-1.5 text-[0.66rem] leading-5";

const methodLabel = (
  p: PrAutomationTranslations,
  method: HermesPrMergeMethod,
) =>
  ({ MERGE: p.methodMerge, REBASE: p.methodRebase, SQUASH: p.methodSquash })[
    method
  ];

const suspendLabel = (
  p: PrAutomationTranslations,
  reason: null | WatchSuspendReason,
) =>
  reason === "base-changed"
    ? p.suspendedBaseChanged
    : reason === "closed"
      ? p.suspendedClosed
      : p.suspendedBudget;

/** Why "Merge when ready" is unavailable, or null when GitHub can queue it. */
export function mergeUnavailableReason(
  p: PrAutomationTranslations,
  policy: HermesPrMergePolicy,
): null | string {
  if (!policy.pr || !policy.repo) {
    return p.cannotQueue;
  }

  if (!policy.repo.autoMergeAllowed) {
    return p.notAllowed;
  }

  if (policy.pr.isDraft) {
    return p.isDraft;
  }

  return policy.pr.canEnable ? null : p.cannotQueue;
}

function WatchRow({
  chatId,
  entry,
  watchKey,
}: {
  chatId: null | string;
  entry: PrWatchEntry | undefined;
  watchKey: string;
}) {
  const { t } = useI18n();
  const p = t.statusStack.coding.prAutomation;
  const ship = useStore($reviewShipInfo);
  const [busy, setBusy] = useState(false);
  const pr = ship.pr;

  if (!pr) {
    return null;
  }

  const run = (work: () => Promise<unknown>) => {
    setBusy(true);
    void work()
      .catch((err) => notifyError(err, p.watchFailed))
      .finally(() => setBusy(false));
  };

  if (!entry) {
    return (
      <div className={ROW}>
        <Tip label={p.watchReviewsTip}>
          <Button
            className="h-6 px-2 text-[0.66rem]"
            disabled={busy}
            onClick={() =>
              run(() => armPrWatch(chatId, { number: pr.number, url: pr.url }))
            }
            size="sm"
            variant="outline"
          >
            <Codicon name="eye" size={ICON} />
            {p.watchReviews}
          </Button>
        </Tip>
      </div>
    );
  }

  const { watch } = entry;
  const watching = watch.status === "watching";

  return (
    <div className={ROW} data-slot="pr-watch-status">
      <Codicon
        className={
          watching ? "text-(--ui-text-secondary)" : "text-(--ui-text-tertiary)"
        }
        name={watching ? "eye" : "debug-pause"}
        size={ICON}
      />
      <span
        className="min-w-0 flex-1 truncate text-(--ui-text-secondary)"
        title={entry.error ?? undefined}
      >
        {watching
          ? p.watching(watch.used, watch.budget)
          : suspendLabel(p, watch.suspendedReason)}
        {entry.error && (
          <span className="text-(--ui-text-tertiary)"> · {p.watchFailed}</span>
        )}
      </span>
      {watch.suspendedReason === "base-changed" && (
        <Button
          className="h-6 px-1.5 text-[0.66rem]"
          disabled={busy}
          onClick={() => run(() => resumePrWatch(watchKey))}
          size="sm"
          variant="ghost"
        >
          {p.resume}
        </Button>
      )}
      <Button
        className="h-6 px-1.5 text-[0.66rem]"
        onClick={() => disarmPrWatch(watchKey)}
        size="sm"
        variant="ghost"
      >
        {p.stopWatching}
      </Button>
    </div>
  );
}

function DraftList({
  entry,
  watchKey,
}: {
  entry: PrWatchEntry;
  watchKey: string;
}) {
  const { t } = useI18n();
  const p = t.statusStack.coding.prAutomation;

  if (entry.drafts.length === 0) {
    return null;
  }

  return (
    <ul className="flex flex-col gap-1" data-slot="pr-repair-drafts">
      {entry.drafts.map((draft) => (
        <li
          className="flex min-w-0 items-center gap-1.5 rounded-md border border-(--ui-stroke-secondary) px-2 py-1 text-[0.66rem]"
          key={draft.reviewId}
        >
          <Codicon name="comment-discussion" size={ICON} />
          <span className="min-w-0 flex-1 leading-4 break-words">
            {p.draftFrom(draft.author)}
            <span className="text-(--ui-text-tertiary)">
              {" · "}
              {draft.state === "CHANGES_REQUESTED"
                ? p.draftChangesRequested
                : p.draftCommented}
            </span>
          </span>
          <Button
            className="h-6 px-1.5 text-[0.66rem]"
            onClick={() => {
              const prompt = repairPrompt(
                draft,
                { number: entry.number, url: entry.url },
                (pr) => p.repairInstruction(pr.number, pr.url),
              );

              if (
                requestComposerSubmit(prompt, {
                  target: composerTargetForChat(entry.chatId),
                })
              ) {
                dismissRepairDraft(watchKey, draft.reviewId);
              } else {
                notifyError(new Error(p.draftSendUnavailable), p.sendDraft);
              }
            }}
            size="sm"
            variant="outline"
          >
            {p.sendDraft}
          </Button>
          <Button
            className="h-6 px-1.5 text-[0.66rem]"
            onClick={() => dismissRepairDraft(watchKey, draft.reviewId)}
            size="sm"
            variant="ghost"
          >
            {p.dismissDraft}
          </Button>
        </li>
      ))}
    </ul>
  );
}

function MergeRow() {
  const { t } = useI18n();
  const p = t.statusStack.coding.prAutomation;
  const policy = useStore($prMergePolicy);
  const busy = useStore($prMergeBusy);
  const [confirming, setConfirming] = useState(false);
  const [method, setMethod] = useState<HermesPrMergeMethod | null>(null);
  const autoOn = Boolean(policy.pr?.autoMerge);

  // Once GitHub reports auto-merge on, the confirm step is over: the dialog
  // unmounts with the button, and must not reopen when auto-merge is later
  // cancelled.
  useEffect(() => {
    if (autoOn) {
      setConfirming(false);
    }
  }, [autoOn]);

  if (!policy.ghReady || !policy.pr || !policy.repo) {
    return null;
  }

  const auto = policy.pr.autoMerge;

  if (auto) {
    return (
      <div className={ROW} data-slot="pr-auto-merge-on">
        <Codicon
          className="text-(--ui-text-secondary)"
          name="git-merge"
          size={ICON}
        />
        <span className="min-w-0 flex-1 truncate text-(--ui-text-secondary)">
          {p.autoMergeOn(
            methodLabel(p, auto.method),
            policy.pr.headSha.slice(0, 7),
          )}
        </span>
        <Button
          className="h-6 px-1.5 text-[0.66rem]"
          disabled={busy || !policy.pr.canDisable}
          onClick={() =>
            void revokeAutoMerge().catch((err) =>
              notifyError(err, p.revokeFailed),
            )
          }
          size="sm"
          variant="ghost"
        >
          {p.revoke}
        </Button>
      </div>
    );
  }

  const unavailable = mergeUnavailableReason(p, policy);
  const methods = policy.repo.methods;
  const chosen = method && methods.includes(method) ? method : methods[0];
  const headSha = policy.pr.headSha;

  return (
    <>
      <div className={ROW}>
        <Tip label={unavailable ?? p.mergeWhenReadyTip}>
          <span>
            <Button
              className="h-6 px-2 text-[0.66rem]"
              disabled={busy || Boolean(unavailable) || !chosen}
              onClick={() => setConfirming(true)}
              size="sm"
              variant="outline"
            >
              <Codicon name="git-merge" size={ICON} />
              {p.mergeWhenReady}
            </Button>
          </span>
        </Tip>
        {unavailable && (
          <span
            className="min-w-0 flex-1 truncate text-(--ui-text-tertiary)"
            data-slot="pr-auto-merge-unavailable"
          >
            {unavailable}
          </span>
        )}
      </div>
      <ConfirmDialog
        busyLabel={p.requesting}
        confirmLabel={p.confirmRequest}
        description={p.confirmBody}
        onClose={() => setConfirming(false)}
        onConfirm={async () => {
          if (chosen) {
            // A refusal (say, the head moved after a push) re-reads GitHub so the
            // dialog shows the current target before the user tries again.
            await requestAutoMerge(chosen, headSha).catch(async (err) => {
              await refreshMergePolicy(policy.pr?.number);

              throw err;
            });
          }
        }}
        open={confirming}
        title={p.confirmTitle}
      >
        <dl
          className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs"
          data-slot="pr-auto-merge-policy"
        >
          <dt className="text-muted-foreground">{p.repository}</dt>
          <dd className="truncate font-mono">{policy.repo.nameWithOwner}</dd>
          <dt className="text-muted-foreground">{p.targetCommit}</dt>
          <dd className="font-mono">{headSha.slice(0, 12)}</dd>
          <dt className="text-muted-foreground">{p.method}</dt>
          <dd className="flex flex-wrap gap-1">
            {methods.map((option) => (
              <Button
                aria-pressed={option === chosen}
                className={cn(
                  "h-6 px-2 text-xs",
                  option === chosen && "border-(--ui-stroke-primary)",
                )}
                key={option}
                onClick={() => setMethod(option)}
                onKeyDown={(event) => {
                  // The dialog confirms on Enter/Space from any child; on a method
                  // button those keys only pick the method.
                  if (event.key === "Enter" || event.key === " ") {
                    event.stopPropagation();
                  }
                }}
                size="sm"
                variant={option === chosen ? "secondary" : "ghost"}
              >
                {methodLabel(p, option)}
              </Button>
            ))}
          </dd>
        </dl>
        {policy.repo.mergeQueue && (
          <p className="mt-2 text-xs text-muted-foreground">
            {p.mergeQueueNote}
          </p>
        )}
      </ConfirmDialog>
    </>
  );
}

// The open PR's automation: a per-chat review watch that queues draft fixes,
// and "merge when ready" through the repository's own auto-merge. Shown for an
// open PR whatever the working tree holds.
export function ReviewPrAutomation() {
  const { t } = useI18n();
  const ship = useStore($reviewShipInfo);
  const target = useStore($reviewScopeTarget);
  const watches = useStore($prWatches);
  useStore($selectedStoredSessionId);
  const pr = ship.pr;
  const open = ship.ghReady && pr?.state === "OPEN" && Boolean(pr.number);
  const number = open ? pr?.number : null;

  // Re-read on every pane refresh (a new ship-info read), and when the window
  // regains focus: pushes and changes made on GitHub move the head and state.
  useEffect(() => {
    void refreshMergePolicy(number);
  }, [number, pr?.url, ship]);

  useEffect(() => {
    if (!number) {
      return;
    }

    const onFocus = () => void refreshMergePolicy(number);

    window.addEventListener("focus", onFocus);

    return () => window.removeEventListener("focus", onFocus);
  }, [number]);

  if (!open || !pr) {
    return null;
  }

  const cwd = reviewRepoCwd() ?? "";
  const chatId = reviewChatId(target);
  const watchKey = chatId ? prWatchKey(chatId, cwd, pr.number) : "";
  const entry = watchKey ? watches[watchKey] : undefined;

  return (
    <section
      className="flex shrink-0 flex-col gap-1 border-t border-(--ui-stroke-secondary) px-2 py-1.5"
      data-slot="pr-automation"
      data-suppress-pane-reveal-side=""
    >
      <div className="text-[0.62rem] font-medium uppercase tracking-wide text-(--ui-text-tertiary)">
        {t.statusStack.coding.prAutomation.title(pr.number)}
      </div>
      <WatchRow chatId={chatId} entry={entry} watchKey={watchKey} />
      {entry && <DraftList entry={entry} watchKey={watchKey} />}
      <MergeRow />
    </section>
  );
}
