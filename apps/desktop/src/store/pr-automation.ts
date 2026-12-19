// PR automation in the review pane: the repository-governed "merge when ready"
// request and the per-chat review watch.
//
// Authority: GitHub owns auto-merge state, so every write is followed by a read
// back and the UI shows only what GitHub returned. The review watch is this
// window's own opt-in intent: it lives in memory, bound to the stored chat that
// armed it and to the machine and repository it was armed on, polls only while
// Desktop is open and stops itself on a base change, a closed PR or a spent
// budget. It never sends, pushes or posts; a draft waits for the user.
//
// Ownership fails closed: a read or write whose machine, checkout or repository
// no longer matches what the user armed or confirmed is refused, and a response
// that lands after its request was superseded is dropped.

import { atom } from "nanostores";

import type {
  HermesPrMergeMethod,
  HermesPrMergePolicy,
  HermesPrReviewFeedback,
} from "@/global";
import { desktopFsCacheKey } from "@/lib/desktop-fs";
import { desktopGit } from "@/lib/desktop-git";
import {
  armWatch,
  type PrFeedbackWatch,
  type PrRepairDraft,
  repairPrompt,
  resumeWatch,
  stepWatch,
  type TrustedAssociation,
} from "@/lib/pr-feedback-watch";

import { reviewRepoCwd } from "./review";
import { $selectedStoredSessionId } from "./session";

export const PR_WATCH_POLL_MS = 60_000;

export interface PrWatchEntry {
  /** Stored id of the chat that armed the watch; drafts go only to that chat. */
  chatId: string;
  cwd: string;
  drafts: PrRepairDraft[];
  error: null | string;
  /** Bumped by arm/resume; a read started under an older generation is dropped. */
  generation: number;
  lastCheckedAt: number;
  /** The connection the watch was armed on (desktopFsCacheKey). */
  machine: string;
  number: number;
  repo: string;
  url: string;
  watch: PrFeedbackWatch;
}

interface PolicyTarget {
  cwd: string;
  machine: string;
  number: number;
  repo: string;
}

const EMPTY_POLICY: HermesPrMergePolicy = {
  ghReady: false,
  pr: null,
  repo: null,
};

export const $prMergePolicy = atom<HermesPrMergePolicy>(EMPTY_POLICY);
export const $prMergeBusy = atom(false);
export const $prWatches = atom<Record<string, PrWatchEntry>>({});

let policySeq = 0;
let policyTarget: null | PolicyTarget = null;
let watchGeneration = 0;
let pollTimer: ReturnType<typeof setInterval> | null = null;

export const prWatchKey = (chatId: string, cwd: string, number: number) =>
  `${chatId}\u0000${cwd}\u0000${number}`;

/** The stored chat a review-pane composer target belongs to, or null for an unsaved draft. */
export function reviewChatId(target: string): null | string {
  if (target === "main") {
    return $selectedStoredSessionId.get() || null;
  }

  return target.startsWith("tile:")
    ? target.slice("tile:".length) || null
    : null;
}

/** Where that chat's composer is now: the main view when it is the selected chat, else its tile. */
export function composerTargetForChat(
  chatId: string,
): `tile:${string}` | "main" {
  return $selectedStoredSessionId.get() === chatId ? "main" : `tile:${chatId}`;
}

function reviewBridge() {
  return desktopGit()?.review ?? null;
}

function assertSameMachine(machine: string, what: string): void {
  if (desktopFsCacheKey() !== machine) {
    throw new Error(`${what}: Desktop is now connected to a different machine`);
  }
}

// ── Merge when ready ─────────────────────────────────────────────────────────

export async function refreshMergePolicy(
  number: null | number | undefined,
): Promise<void> {
  const seq = (policySeq += 1);
  const cwd = reviewRepoCwd();
  const review = reviewBridge();

  if (!cwd || !review?.mergePolicy || !number) {
    policyTarget = null;
    $prMergePolicy.set(EMPTY_POLICY);

    return;
  }

  const machine = desktopFsCacheKey();

  try {
    const policy = await review.mergePolicy(cwd, number);

    if (seq === policySeq) {
      policyTarget = policy.repo
        ? { cwd, machine, number, repo: policy.repo.nameWithOwner }
        : null;
      $prMergePolicy.set(policy);
    }
  } catch {
    if (seq === policySeq) {
      policyTarget = null;
      $prMergePolicy.set(EMPTY_POLICY);
    }
  }
}

/** Run one write against the PR the shown policy was read for, never the pane's current
 *  checkout. Its read-back is published only if no newer read or write superseded it. */
async function writeAutoMerge(
  write: (
    review: NonNullable<ReturnType<typeof reviewBridge>>,
    target: PolicyTarget,
  ) => Promise<HermesPrMergePolicy>,
): Promise<HermesPrMergePolicy> {
  const target = policyTarget;
  const review = reviewBridge();

  if (!target || !review) {
    throw new Error("No pull request to update");
  }

  assertSameMachine(target.machine, "Auto-merge not changed");
  const seq = (policySeq += 1);
  $prMergeBusy.set(true);

  try {
    const verified = await write(review, target);

    if (seq === policySeq) {
      $prMergePolicy.set(verified);
    }

    return verified;
  } finally {
    $prMergeBusy.set(false);
  }
}

/** Ask GitHub to merge at `headSha` with `method` once its rules pass. Resolves
 *  with the state GitHub reports afterwards; rejects with GitHub's reason. */
export async function requestAutoMerge(
  method: HermesPrMergeMethod,
  headSha: string,
): Promise<HermesPrMergePolicy> {
  const verified = await writeAutoMerge((review, { cwd, number, repo }) =>
    review.enableAutoMerge(cwd, { headSha, method, number, repo }),
  );

  if (!verified.pr?.autoMerge) {
    throw new Error("GitHub did not record the auto-merge request");
  }

  return verified;
}

export async function revokeAutoMerge(): Promise<HermesPrMergePolicy> {
  const verified = await writeAutoMerge((review, { cwd, number, repo }) =>
    review.disableAutoMerge(cwd, { number, repo }),
  );

  if (verified.pr?.autoMerge) {
    throw new Error("GitHub still reports auto-merge as on");
  }

  return verified;
}

// ── Review watch ─────────────────────────────────────────────────────────────

function patchWatch(
  key: string,
  patch: (entry: PrWatchEntry) => PrWatchEntry | null,
): void {
  const current = $prWatches.get();
  const entry = current[key];

  if (!entry) {
    return;
  }

  const next = { ...current };
  const updated = patch(entry);

  if (updated) {
    next[key] = updated;
  } else {
    delete next[key];
  }

  $prWatches.set(next);
  syncPollTimer();
}

/** Read the watched PR on the machine and repository the watch was armed on. A read that
 *  cannot answer is an error, never an idle "nothing new". */
async function readFeedback(
  owner: Pick<PrWatchEntry, "cwd" | "machine" | "number" | "repo">,
): Promise<HermesPrReviewFeedback> {
  assertSameMachine(owner.machine, "Review watch paused");
  const review = reviewBridge();

  if (!review?.feedback) {
    throw new Error("This backend cannot read pull request reviews");
  }

  const snapshot = await review.feedback(owner.cwd, owner.number);

  if (!snapshot.ghReady || !snapshot.pr) {
    throw new Error("GitHub did not answer for this pull request");
  }

  if (
    owner.repo &&
    snapshot.pr.repo?.toLowerCase() !== owner.repo.toLowerCase()
  ) {
    throw new Error("This checkout no longer points at the watched repository");
  }

  return snapshot;
}

/** Arm the watch for stored chat `chatId` on the PR open in the pane. Reviews
 *  already on the PR are treated as seen. */
export async function armPrWatch(
  chatId: null | string,
  pr: { number: number; url: string },
  options: { budget?: number; trusted?: TrustedAssociation[] } = {},
): Promise<string> {
  const cwd = reviewRepoCwd();

  if (!chatId) {
    throw new Error(
      "Send a message first: only a saved chat can watch reviews",
    );
  }

  if (!cwd) {
    throw new Error("No repository for this chat");
  }

  const machine = desktopFsCacheKey();
  const snapshot = await readFeedback({
    cwd,
    machine,
    number: pr.number,
    repo: "",
  });
  const watch = armWatch(snapshot, options);

  if (!watch || !snapshot.pr) {
    throw new Error("GitHub did not return an open pull request");
  }

  const key = prWatchKey(chatId, cwd, pr.number);

  $prWatches.set({
    ...$prWatches.get(),
    [key]: {
      chatId,
      cwd,
      drafts: [],
      error: null,
      generation: (watchGeneration += 1),
      lastCheckedAt: Date.now(),
      machine,
      number: pr.number,
      repo: snapshot.pr.repo,
      url: pr.url,
      watch,
    },
  });
  syncPollTimer();

  return key;
}

export function disarmPrWatch(key: string): void {
  patchWatch(key, () => null);
}

export function dismissRepairDraft(key: string, reviewId: string): void {
  patchWatch(key, (entry) => ({
    ...entry,
    drafts: entry.drafts.filter((d) => d.reviewId !== reviewId),
  }));
}

/** Check a queued draft against GitHub right before it is sent, and return the
 *  prompt plus the composer of the chat that armed the watch. Refuses (and
 *  records why) when the machine, repository, base or PR head no longer match
 *  what the draft was made against: a draft is never re-aimed. */
export async function prepareRepairDraft(
  key: string,
  reviewId: string,
  instruction: (pr: { number: number; url: string }) => string,
): Promise<{ prompt: string; target: `tile:${string}` | "main" }> {
  const entry = $prWatches.get()[key];
  const draft = entry?.drafts.find((d) => d.reviewId === reviewId);

  if (!entry || !draft) {
    throw new Error("This draft is no longer queued");
  }

  if (draft.stale) {
    throw new Error("The pull request head moved since this review was drafted");
  }

  const { generation } = entry;
  const snapshot = await readFeedback(entry);
  const live = $prWatches.get()[key];

  if (!live || live.generation !== generation || !snapshot.pr) {
    throw new Error("The review watch changed while checking this draft");
  }

  const pr = snapshot.pr;
  const pause = (reason: "base-changed" | "closed", message: string): never => {
    patchWatch(key, (e) => ({
      ...e,
      watch: { ...e.watch, status: "suspended", suspendedReason: reason },
    }));

    throw new Error(message);
  };

  if (pr.state !== "OPEN") {
    pause("closed", "The pull request is no longer open");
  }

  if (pr.baseRef !== live.watch.baseRef || pr.baseSha !== draft.baseSha) {
    pause("base-changed", "The base branch changed since this review was drafted");
  }

  if (pr.headSha !== draft.headSha) {
    patchWatch(key, (e) => ({
      ...e,
      drafts: e.drafts.map((d) =>
        d.reviewId === reviewId ? { ...d, stale: true } : d,
      ),
    }));

    throw new Error("The pull request head moved since this review was drafted");
  }

  return {
    prompt: repairPrompt(draft, { number: live.number, url: live.url }, instruction),
    target: composerTargetForChat(live.chatId),
  };
}

export async function resumePrWatch(key: string): Promise<void> {
  const entry = $prWatches.get()[key];

  if (!entry) {
    return;
  }

  const { generation } = entry;
  const snapshot = await readFeedback(entry);

  patchWatch(key, (current) =>
    current.generation === generation
      ? {
          ...current,
          error: null,
          generation: (watchGeneration += 1),
          watch: resumeWatch(current.watch, snapshot),
        }
      : current,
  );
}

/** One poll of one watch. Exported for the poll timer and for tests. */
export async function pollPrWatch(
  key: string,
  now = Date.now(),
): Promise<void> {
  const entry = $prWatches.get()[key];

  if (!entry || entry.watch.status !== "watching") {
    return;
  }

  const { generation } = entry;
  const current = (update: (e: PrWatchEntry) => PrWatchEntry) =>
    patchWatch(key, (e) => (e.generation === generation ? update(e) : e));

  try {
    const snapshot = await readFeedback(entry);

    current((e) => {
      const step = stepWatch(e.watch, snapshot, now);

      return {
        ...e,
        drafts: [...e.drafts, ...step.drafts],
        error: null,
        lastCheckedAt: now,
        watch: step.watch,
      };
    });
  } catch (err) {
    current((e) => ({
      ...e,
      error: err instanceof Error ? err.message : String(err),
      lastCheckedAt: now,
    }));
  }
}

export async function pollPrWatches(): Promise<void> {
  await Promise.all(
    Object.keys($prWatches.get()).map((key) => pollPrWatch(key)),
  );
}

function syncPollTimer(): void {
  const active = Object.values($prWatches.get()).some(
    (entry) => entry.watch.status === "watching",
  );

  if (active && !pollTimer) {
    pollTimer = setInterval(() => void pollPrWatches(), PR_WATCH_POLL_MS);
  } else if (!active && pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}
