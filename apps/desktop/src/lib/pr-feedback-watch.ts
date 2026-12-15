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

export type WatchSuspendReason = "base-changed" | "budget" | "closed";

export type ReviewIgnoreReason =
  "already-seen" | "no-feedback" | "self" | "untrusted";

export interface PrRepairDraft {
  association: string;
  author: string;
  commitSha: string;
  createdAt: number;
  review: HermesPrReview;
  reviewId: string;
  state: string;
}

export interface PrFeedbackWatch {
  baseRef: string;
  baseSha: string;
  budget: number;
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

const FEEDBACK_STATES = new Set(["CHANGES_REQUESTED", "COMMENTED"]);

/** Arm a watch on the PR as it is now: every review already submitted counts
 *  as seen, so only reviews that arrive after arming can yield a draft. */
export function armWatch(
  snapshot: HermesPrReviewFeedback,
  options: { budget?: number; trusted?: TrustedAssociation[] } = {},
): PrFeedbackWatch | null {
  if (!snapshot.ghReady || !snapshot.pr || snapshot.pr.state !== "OPEN") {
    return null;
  }

  return {
    baseRef: snapshot.pr.baseRef,
    baseSha: snapshot.pr.baseSha,
    budget: Math.max(1, Math.floor(options.budget ?? DEFAULT_REPAIR_BUDGET)),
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
): PrFeedbackWatch {
  const nextBudget = Math.max(1, Math.floor(budget ?? watch.budget));

  if (
    !snapshot.pr ||
    snapshot.pr.state !== "OPEN" ||
    watch.used >= nextBudget
  ) {
    return watch;
  }

  return {
    ...watch,
    baseRef: snapshot.pr.baseRef,
    baseSha: snapshot.pr.baseSha,
    budget: nextBudget,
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

function ignoreReason(
  watch: PrFeedbackWatch,
  review: HermesPrReview,
  viewer: string,
): null | ReviewIgnoreReason {
  if (viewer && review.author.toLowerCase() === viewer.toLowerCase()) {
    return "self";
  }

  if (
    !review.author ||
    !(watch.trusted as string[]).includes(review.association)
  ) {
    return "untrusted";
  }

  return hasFeedback(review) ? null : "no-feedback";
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

  if (watch.status !== "watching" || !snapshot.ghReady || !snapshot.pr) {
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

  const seen = new Set(watch.seen);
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

    const reason = ignoreReason(watch, review, snapshot.viewer);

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
    used += 1;
    drafts.push({
      association: review.association,
      author: review.author,
      commitSha: review.commitSha,
      createdAt: now,
      review,
      reviewId: review.id,
      state: review.state,
    });
  }

  const next: PrFeedbackWatch = { ...watch, seen: [...seen], used };

  return {
    drafts,
    ignored,
    watch: used >= watch.budget ? suspended(next, "budget") : next,
  };
}

// Encode the delimiter characters instead of deleting tags: no arrangement of
// review text, path or login can then form a tag that closes the block.
const fence = (text: number | string) =>
  String(text).replace(
    /[&<>"]/g,
    (ch) =>
      ({ '"': "&quot;", "&": "&amp;", "<": "&lt;", ">": "&gt;" })[ch] ?? ch,
  );

/** The prompt a draft sends when the user chooses to: the reviewer's words go
 *  inside a quoted block the instruction marks as data. */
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
        `- ${fence(comment.path)}${comment.line ? `:${comment.line}` : ""}: ${fence(comment.body.trim())}`,
    );

  const body = [fence(review.body.trim()), ...comments]
    .filter(Boolean)
    .join("\n");

  return [
    instruction(pr),
    "",
    `<pr-review author="${fence(review.author)}" association="${fence(review.association)}" state="${fence(review.state)}" commit="${fence(review.commitSha.slice(0, 12))}">`,
    body,
    "</pr-review>",
  ].join("\n");
}
