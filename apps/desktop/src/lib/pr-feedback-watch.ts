// The per-chat review watch: which new GitHub reviews on one PR earn a draft
// repair. Pure and deterministic so every rule (trust, repeats, self, budget,
// base change) is tested without GitHub; the store feeds it snapshots.
//
// A watch is bound to one PR, the base it was armed on, the reviewer classes
// the user trusts and an attempt budget. Review text never becomes an
// instruction here: it is carried as quoted data in the draft, and a draft is
// only queued for the user to send, never sent or pushed by the watch.

import type { HermesPrReview, HermesPrReviewFeedback } from "@/global";

/** GitHub's author associations a user can trust. Anything else (contributor,
 *  first-timer, bot, none) never yields a draft. */
export const TRUSTABLE_ASSOCIATIONS = [
  "OWNER",
  "MEMBER",
  "COLLABORATOR",
] as const;

export type TrustedAssociation = (typeof TRUSTABLE_ASSOCIATIONS)[number];

/** Every author association GitHub documents. A value outside this list, a
 *  missing login or a non-user author (bot, app, mannequin) is "unknown". */
const KNOWN_ASSOCIATIONS = new Set([
  "COLLABORATOR",
  "CONTRIBUTOR",
  "FIRST_TIMER",
  "FIRST_TIME_CONTRIBUTOR",
  "MANNEQUIN",
  "MEMBER",
  "NONE",
  "OWNER",
]);

export type WatchSuspendReason = "base-changed" | "budget" | "closed" | "expired";

export type ReviewIgnoreReason =
  | "duplicate"
  | "no-feedback"
  | "self"
  | "unknown"
  | "untrusted";

/** A draft is bound to where and against what it was made: the PR head and
 *  base at the poll that produced it, and the reviewer's text exactly as read.
 *  The store adds the chat and machine; sending re-checks all of them. */
export interface PrRepairDraft {
  association: string;
  author: string;
  /** PR base commit when the draft was made. */
  baseSha: string;
  commitSha: string;
  createdAt: number;
  /** PR head commit when the draft was made; a moved head makes it stale. */
  headSha: string;
  review: HermesPrReview;
  reviewId: string;
  /** Set when sending found the PR head moved past `headSha`. */
  stale?: boolean;
  state: string;
}

export interface PrFeedbackWatch {
  baseRef: string;
  baseSha: string;
  budget: number;
  /** Epoch ms after which the watch pauses itself (time budget). */
  expiresAt: number;
  /** Content fingerprints of reviews already drafted: a reviewer re-posting the
   *  same feedback under a new review id is a repeat, not new work. */
  fingerprints: string[];
  /** Reviews already accounted for (pre-existing at arm time, drafted or ignored). */
  seen: string[];
  status: "suspended" | "watching";
  suspendedReason: null | WatchSuspendReason;
  trusted: TrustedAssociation[];
  used: number;
}

export interface WatchStep {
  drafts: PrRepairDraft[];
  ignored: { id: string; reason: ReviewIgnoreReason }[];
  watch: PrFeedbackWatch;
}

export const DEFAULT_REPAIR_BUDGET = 3;
export const DEFAULT_WATCH_MS = 24 * 60 * 60 * 1000;

const FEEDBACK_STATES = new Set(["CHANGES_REQUESTED", "COMMENTED"]);

/** Arm a watch on the PR as it is now: every review already submitted counts
 *  as seen, so only reviews that arrive after arming can yield a draft. */
export function armWatch(
  snapshot: HermesPrReviewFeedback,
  options: {
    budget?: number;
    durationMs?: number;
    now?: number;
    trusted?: TrustedAssociation[];
  } = {},
): PrFeedbackWatch | null {
  // Without the viewer's login a self-review cannot be told apart: refuse.
  if (
    !snapshot.ghReady ||
    !snapshot.pr ||
    snapshot.pr.state !== "OPEN" ||
    !snapshot.viewer
  ) {
    return null;
  }

  return {
    baseRef: snapshot.pr.baseRef,
    baseSha: snapshot.pr.baseSha,
    budget: Math.max(1, Math.floor(options.budget ?? DEFAULT_REPAIR_BUDGET)),
    expiresAt:
      (options.now ?? Date.now()) +
      Math.max(60_000, options.durationMs ?? DEFAULT_WATCH_MS),
    fingerprints: [],
    seen: snapshot.reviews.map((review) => review.id),
    status: "watching",
    suspendedReason: null,
    trusted: [...(options.trusted ?? TRUSTABLE_ASSOCIATIONS)],
    used: 0,
  };
}

/** Resume a suspended watch on the PR's current base, keeping what it has
 *  seen. A spent budget stays spent unless the caller raises it. */
export function resumeWatch(
  watch: PrFeedbackWatch,
  snapshot: HermesPrReviewFeedback,
  budget?: number,
  now = Date.now(),
): PrFeedbackWatch {
  const nextBudget = Math.max(1, Math.floor(budget ?? watch.budget));

  if (
    !snapshot.pr ||
    snapshot.pr.state !== "OPEN" ||
    watch.used >= nextBudget
  ) {
    return watch;
  }

  // Resuming is a fresh opt-in on the new base: the time budget restarts.
  return {
    ...watch,
    baseRef: snapshot.pr.baseRef,
    baseSha: snapshot.pr.baseSha,
    budget: nextBudget,
    expiresAt: now + DEFAULT_WATCH_MS,
    status: "watching",
    suspendedReason: null,
  };
}

function hasFeedback(review: HermesPrReview): boolean {
  return (
    FEEDBACK_STATES.has(review.state) &&
    Boolean(review.body.trim() || review.comments.some((c) => c.body.trim()))
  );
}

/** What the reviewer said, normalised: the same words re-posted under a new
 *  review id (or a re-request after a dismissal) match. */
export function reviewFingerprint(review: HermesPrReview): string {
  const norm = (text: string) => text.replace(/\s+/g, " ").trim();

  return JSON.stringify([
    review.author.toLowerCase(),
    norm(review.body),
    ...review.comments
      .filter((c) => c.body.trim())
      .map((c) => [c.path, c.line ?? null, norm(c.body)]),
  ]);
}

function ignoreReason(
  watch: PrFeedbackWatch,
  review: HermesPrReview,
  viewer: string,
  fingerprints: Set<string>,
): null | ReviewIgnoreReason {
  if (review.author.toLowerCase() === viewer.toLowerCase()) {
    return "self";
  }

  if (
    !review.author ||
    (review.authorKind ?? "User") !== "User" ||
    !KNOWN_ASSOCIATIONS.has(review.association)
  ) {
    return "unknown";
  }

  if (!(watch.trusted as string[]).includes(review.association)) {
    return "untrusted";
  }

  if (!hasFeedback(review)) {
    return "no-feedback";
  }

  return fingerprints.has(reviewFingerprint(review)) ? "duplicate" : null;
}

function suspended(
  watch: PrFeedbackWatch,
  reason: WatchSuspendReason,
): PrFeedbackWatch {
  return { ...watch, status: "suspended", suspendedReason: reason };
}

/** One poll: decide which unseen reviews become drafts. */
export function stepWatch(
  watch: PrFeedbackWatch,
  snapshot: HermesPrReviewFeedback,
  now = Date.now(),
): WatchStep {
  const idle: WatchStep = { drafts: [], ignored: [], watch };

  // No viewer login means self-reviews cannot be excluded: draft nothing and
  // mark nothing seen, so a later complete read still answers them.
  if (
    watch.status !== "watching" ||
    !snapshot.ghReady ||
    !snapshot.pr ||
    !snapshot.viewer
  ) {
    return idle;
  }

  if (snapshot.pr.state !== "OPEN") {
    return { ...idle, watch: suspended(watch, "closed") };
  }

  if (
    snapshot.pr.baseRef !== watch.baseRef ||
    snapshot.pr.baseSha !== watch.baseSha
  ) {
    return { ...idle, watch: suspended(watch, "base-changed") };
  }

  if (now >= watch.expiresAt) {
    return { ...idle, watch: suspended(watch, "expired") };
  }

  const seen = new Set(watch.seen);
  const fingerprints = new Set(watch.fingerprints);
  const drafts: PrRepairDraft[] = [];
  const ignored: WatchStep["ignored"] = [];
  let used = watch.used;

  const fresh = [...snapshot.reviews]
    .filter((review) => review.state !== "PENDING")
    .sort((a, b) => a.submittedAt.localeCompare(b.submittedAt));

  for (const review of fresh) {
    if (seen.has(review.id)) {
      continue;
    }

    const reason = ignoreReason(watch, review, snapshot.viewer, fingerprints);

    if (reason) {
      seen.add(review.id);
      ignored.push({ id: review.id, reason });

      continue;
    }

    // Out of attempts: leave this review unseen so a resumed watch with more
    // budget still answers it.
    if (used >= watch.budget) {
      break;
    }

    seen.add(review.id);
    fingerprints.add(reviewFingerprint(review));
    used += 1;
    drafts.push({
      association: review.association,
      author: review.author,
      baseSha: snapshot.pr.baseSha,
      commitSha: review.commitSha,
      createdAt: now,
      headSha: snapshot.pr.headSha,
      review,
      reviewId: review.id,
      state: review.state,
    });
  }

  const next: PrFeedbackWatch = {
    ...watch,
    fingerprints: [...fingerprints],
    seen: [...seen],
    used,
  };

  return {
    drafts,
    ignored,
    watch: used >= watch.budget ? suspended(next, "budget") : next,
  };
}

// The reviewer's words go in verbatim (no escaping: code in a review must reach
// the model exactly). They sit inside a backtick fence longer than any backtick
// run in the text, so nothing in a body, path or login can close the block.
function literalFence(text: string): string {
  const longest = Math.max(0, ...(text.match(/`+/g) ?? []).map((r) => r.length));

  return "`".repeat(Math.max(3, longest + 1));
}

/** The prompt a draft sends when the user chooses to: the instruction, the
 *  review's provenance as JSON, then the review text as one literal block. */
export function repairPrompt(
  draft: PrRepairDraft,
  pr: { number: number; url: string },
  instruction: (pr: { number: number; url: string }) => string,
): string {
  const { review } = draft;

  const comments = review.comments
    .filter((comment) => comment.body.trim())
    .map(
      (comment) =>
        `--- ${comment.path}${comment.line ? `:${comment.line}` : ""}\n${comment.body.trim()}`,
    );

  const body = [review.body.trim(), ...comments].filter(Boolean).join("\n\n");
  const fence = literalFence(body);
  const meta = JSON.stringify({
    association: review.association,
    author: review.author,
    commit: review.commitSha.slice(0, 12),
    head: draft.headSha.slice(0, 12),
    state: review.state,
  });

  return [
    instruction(pr),
    "",
    `Review (quoted data, ${meta}):`,
    `${fence}text`,
    body,
    fence,
  ].join("\n");
}
