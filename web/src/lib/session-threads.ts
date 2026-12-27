/**
 * Pure helpers behind the Claude-style sidebar: which recency bucket a chat
 * belongs to ("Today", "Yesterday", …), how a chat is titled, and which
 * workspace it ran in.
 *
 * Deliberately free of React, `fetch` and i18n so the rules are unit-tested
 * directly (see `session-threads.test.ts`); the sidebar components are only
 * wiring around these functions.
 */

import type { SessionInfo } from "@/lib/api";

export type ThreadBucketKey =
  | "today"
  | "yesterday"
  | "previous7"
  | "previous30"
  | "older";

export interface ThreadBucket {
  key: ThreadBucketKey;
  sessions: SessionInfo[];
}

/** Bucket order as rendered top-to-bottom. */
export const THREAD_BUCKET_ORDER: ThreadBucketKey[] = [
  "today",
  "yesterday",
  "previous7",
  "previous30",
  "older",
];

const DAY_MS = 86_400_000;

/** Session timestamps are epoch SECONDS (SQLite REAL); callers work in ms. */
export function threadTimestamp(session: SessionInfo): number {
  const seconds = session.last_active || session.started_at || 0;
  return seconds * 1000;
}

/** Local midnight for a millisecond timestamp — calendar days, not 24 h windows. */
function startOfLocalDay(ms: number): number {
  const date = new Date(ms);
  date.setHours(0, 0, 0, 0);
  return date.getTime();
}

/**
 * Recency bucket for a chat. Future timestamps (clock skew) land in `today`
 * instead of producing a negative day delta.
 */
export function bucketKeyFor(
  timestampMs: number,
  nowMs: number = Date.now(),
): ThreadBucketKey {
  const dayDelta = Math.round(
    (startOfLocalDay(nowMs) - startOfLocalDay(timestampMs)) / DAY_MS,
  );
  if (dayDelta <= 0) return "today";
  if (dayDelta === 1) return "yesterday";
  if (dayDelta < 7) return "previous7";
  if (dayDelta < 30) return "previous30";
  return "older";
}

/**
 * Group chats into recency buckets, newest first inside each bucket. Empty
 * buckets are dropped so the sidebar never renders a header with no rows.
 */
export function groupThreadsByRecency(
  sessions: SessionInfo[],
  nowMs: number = Date.now(),
): ThreadBucket[] {
  const buckets = new Map<ThreadBucketKey, SessionInfo[]>();
  for (const session of sessions) {
    const key = bucketKeyFor(threadTimestamp(session), nowMs);
    const rows = buckets.get(key);
    if (rows) rows.push(session);
    else buckets.set(key, [session]);
  }
  return THREAD_BUCKET_ORDER.filter((key) => buckets.has(key)).map((key) => ({
    key,
    sessions: (buckets.get(key) ?? []).sort(
      (a, b) => threadTimestamp(b) - threadTimestamp(a),
    ),
  }));
}

/** Split out pinned chats (Claude's "Pinned") from the chronological rest. */
export function partitionPinned(sessions: SessionInfo[]): {
  pinned: SessionInfo[];
  rest: SessionInfo[];
} {
  const pinned: SessionInfo[] = [];
  const rest: SessionInfo[] = [];
  for (const session of sessions) {
    if (session.pinned) pinned.push(session);
    else rest.push(session);
  }
  return { pinned, rest };
}

/** Titleish label for a chat row: real title, else preview, else the fallback. */
export function threadTitle(session: SessionInfo, fallback: string): string {
  const title = session.title?.trim();
  if (title && title !== "Untitled") return title;
  const preview = session.preview?.trim().replace(/\s+/g, " ");
  if (preview) return preview.length > 90 ? `${preview.slice(0, 89)}…` : preview;
  return fallback;
}

/** Workspace a chat ran in: the git root when known, else its cwd. */
export function threadWorkspace(session: SessionInfo): string {
  const root = session.git_repo_root?.trim();
  if (root) return root;
  return session.cwd?.trim() ?? "";
}

/** Last path segment — the sidebar's project labels. */
export function projectName(path: string, fallback: string): string {
  const trimmed = path.replace(/[\\/]+$/, "");
  if (!trimmed) return fallback;
  const segments = trimmed.split(/[\\/]/);
  return segments[segments.length - 1] || fallback;
}

/** True when the chat ran inside `workspacePath` (equal or nested). */
export function isInWorkspace(session: SessionInfo, workspacePath: string): boolean {
  const cwd = session.cwd?.trim() ?? "";
  const root = session.git_repo_root?.trim() ?? "";
  const target = workspacePath.replace(/[\\/]+$/, "");
  if (!target) return false;
  for (const candidate of [cwd, root]) {
    if (!candidate) continue;
    const path = candidate.replace(/[\\/]+$/, "");
    if (path === target) return true;
    if (path.startsWith(`${target}/`) || path.startsWith(`${target}\\`)) return true;
  }
  return false;
}
