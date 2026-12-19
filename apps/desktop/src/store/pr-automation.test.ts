import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { HermesPrReview, HermesPrReviewFeedback } from "@/global";

const feedback = vi.fn();
let machine = "local";

vi.mock("@/lib/desktop-git", () => ({
  desktopGit: () => ({ review: { feedback } }),
}));
vi.mock("@/lib/desktop-fs", () => ({ desktopFsCacheKey: () => machine }));
vi.mock("./review", () => ({ reviewRepoCwd: () => "/repo" }));

const { $prWatches, armPrWatch, pollPrWatch, prepareRepairDraft } = await import(
  "./pr-automation"
);

const review = (id: string, body: string): HermesPrReview => ({
  association: "MEMBER",
  author: "alice",
  authorKind: "User",
  body,
  comments: [],
  commitSha: "abc",
  id,
  state: "CHANGES_REQUESTED",
  submittedAt: `2026-12-14T10:00:0${id}Z`,
});

const snap = (
  reviews: HermesPrReview[],
  pr: Partial<NonNullable<HermesPrReviewFeedback["pr"]>> = {},
): HermesPrReviewFeedback => ({
  ghReady: true,
  pr: {
    baseRef: "main",
    baseSha: "base1",
    headSha: "head1",
    number: 7,
    repo: "acme/widgets",
    state: "OPEN",
    url: "https://x/pr/7",
    ...pr,
  },
  reviews,
  viewer: "me",
});

const instruction = () => "FIX";

async function armedWithDraft() {
  feedback.mockResolvedValueOnce(snap([]));
  const key = await armPrWatch("chat-a", { number: 7, url: "https://x/pr/7" });
  feedback.mockResolvedValueOnce(snap([review("1", "rename foo")]));
  await pollPrWatch(key);
  expect($prWatches.get()[key].drafts).toHaveLength(1);

  return key;
}

describe("sending a queued repair draft", () => {
  beforeEach(() => {
    machine = "local";
    feedback.mockReset();
    $prWatches.set({});
  });

  afterEach(() => $prWatches.set({}));

  it("goes only to the chat that armed it, with the literal review", async () => {
    const key = await armedWithDraft();
    feedback.mockResolvedValueOnce(snap([review("1", "rename foo")]));

    const sent = await prepareRepairDraft(key, "1", instruction);

    expect(sent.target).toBe("tile:chat-a");
    expect(sent.prompt).toContain("\nrename foo\n");
  });

  it("refuses a moved head (marking the draft stale), a changed base (pausing the watch) and another machine", async () => {
    const key = await armedWithDraft();

    machine = "ssh:other";
    await expect(prepareRepairDraft(key, "1", instruction)).rejects.toThrow(
      /different machine/,
    );
    machine = "local";

    feedback.mockResolvedValueOnce(snap([], { baseSha: "base2" }));
    await expect(prepareRepairDraft(key, "1", instruction)).rejects.toThrow(/base branch/);
    expect($prWatches.get()[key].watch.suspendedReason).toBe("base-changed");

    feedback.mockResolvedValueOnce(snap([], { headSha: "head2" }));
    await expect(prepareRepairDraft(key, "1", instruction)).rejects.toThrow(/head moved/);
    expect($prWatches.get()[key].drafts[0].stale).toBe(true);
    // Stale stays refused without another read.
    await expect(prepareRepairDraft(key, "1", instruction)).rejects.toThrow(/head moved/);
    expect(feedback).toHaveBeenCalledTimes(4);
  });
});
