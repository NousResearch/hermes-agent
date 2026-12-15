import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { afterEach, test, vi } from "vitest";

import {
  prDisableAutoMerge,
  prEnableAutoMerge,
  prReviewFeedback,
} from "./pr-automation-ops";

// `gh` is driven through execFile; script its answers so the policy gate can be
// checked without GitHub, and record every argv it was asked to run.
vi.mock("node:child_process", async (importOriginal) => {
  const actual = await importOriginal<{ execFile: unknown }>();

  return { ...actual, execFile: vi.fn() };
});

type ExecFileCallback = (
  error: Error | null,
  stdout?: string,
  stderr?: string,
) => void;

const mockExecFile = vi.mocked(await import("node:child_process"))
  .execFile as unknown as {
  mockImplementation: (
    impl: (
      file: string,
      args: string[],
      options: object,
      cb: ExecFileCallback,
    ) => void,
  ) => unknown;
  mockReset: () => void;
};

const dirs: string[] = [];

afterEach(() => {
  mockExecFile.mockReset();

  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true });
  }
});

function repoDir() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pr-automation-"));

  dirs.push(dir);

  return dir;
}

function scriptGh(policy: {
  autoMergeAllowed: boolean;
  canEnable: boolean;
  headSha?: string;
  mutationError?: string;
  repo?: string;
}) {
  const calls: string[][] = [];
  const mutations: Record<string, string>[] = [];
  const repo = policy.repo ?? "acme/widgets";
  let auto: null | { enabledBy: { login: string }; mergeMethod: string } = null;

  mockExecFile.mockImplementation((_bin, args, _opts, cb) => {
    calls.push(args);
    const query = (args.find((arg) => arg.startsWith("query=")) ?? "").slice(
      "query=".length,
    );

    const fields = Object.fromEntries(
      args
        .filter((arg) => arg.includes("=") && !arg.startsWith("query="))
        .map((arg) => arg.split(/=(.*)/s).slice(0, 2)),
    );

    if (args[0] === "repo") {
      return cb(null, `${repo}\n`, "");
    }

    if (query.startsWith("mutation")) {
      mutations.push({
        kind: query.includes("enablePullRequestAutoMerge")
          ? "enable"
          : "disable",
        ...fields,
      });

      if (policy.mutationError) {
        return cb(
          null,
          JSON.stringify({
            data: null,
            errors: [{ message: policy.mutationError }],
          }),
          "",
        );
      }

      auto = query.includes("enablePullRequestAutoMerge")
        ? { enabledBy: { login: "you" }, mergeMethod: fields.method }
        : null;

      return cb(null, JSON.stringify({ data: {} }), "");
    }

    if (query.includes("mergeQueue")) {
      return cb(
        null,
        JSON.stringify({ data: { repository: { mergeQueue: null } } }),
        "",
      );
    }

    if (query.includes("autoMergeAllowed")) {
      return cb(
        null,
        JSON.stringify({
          data: {
            repository: {
              autoMergeAllowed: policy.autoMergeAllowed,
              mergeCommitAllowed: true,
              nameWithOwner: repo,
              pullRequest: {
                autoMergeRequest: auto,
                baseRefName: "main",
                headRefOid: policy.headSha ?? "head1",
                id: "PR_1",
                isDraft: false,
                mergeStateStatus: "BLOCKED",
                number: 7,
                state: "OPEN",
                url: `https://github.com/${repo}/pull/7`,
                viewerCanDisableAutoMerge: auto !== null,
                viewerCanEnableAutoMerge: policy.canEnable,
              },
              rebaseMergeAllowed: false,
              squashMergeAllowed: true,
            },
          },
        }),
        "",
      );
    }

    return cb(new Error("unexpected gh call"), "", "unexpected");
  });

  return Object.assign(calls, { mutations });
}

const wrote = (calls: string[][]) =>
  calls.some(
    (args) =>
      args.includes("merge") || args.some((arg) => arg.includes("mutation")),
  );

test("a repository that disallows auto-merge is refused before any GitHub write, never merged", async () => {
  const calls = scriptGh({ autoMergeAllowed: false, canEnable: false });

  await assert.rejects(
    prEnableAutoMerge(
      repoDir(),
      { headSha: "head1", method: "SQUASH", number: 7, repo: "acme/widgets" },
      "gh",
      "git",
    ),
    /does not allow auto-merge/,
  );
  assert.equal(wrote(calls), false);
});

test("a moved head or a PR GitHub will not queue is refused without a write", async () => {
  const moved = scriptGh({
    autoMergeAllowed: true,
    canEnable: true,
    headSha: "head2",
  });

  await assert.rejects(
    prEnableAutoMerge(
      repoDir(),
      { headSha: "head1", method: "SQUASH", number: 7, repo: "acme/widgets" },
      "gh",
      "git",
    ),
    /head moved/,
  );
  assert.equal(wrote(moved), false);

  const clean = scriptGh({ autoMergeAllowed: true, canEnable: false });

  await assert.rejects(
    prEnableAutoMerge(
      repoDir(),
      { headSha: "head1", method: "SQUASH", number: 7, repo: "acme/widgets" },
      "gh",
      "git",
    ),
    /will not queue/,
  );
  assert.equal(wrote(clean), false);
});

test("a checkout now pointing at another repository is refused before any write", async () => {
  const moved = scriptGh({
    autoMergeAllowed: true,
    canEnable: true,
    repo: "acme/other",
  });

  await assert.rejects(
    prEnableAutoMerge(
      repoDir(),
      { headSha: "head1", method: "SQUASH", number: 7, repo: "acme/widgets" },
      "gh",
      "git",
    ),
    /no longer points at the repository/,
  );
  await assert.rejects(
    prDisableAutoMerge(
      repoDir(),
      { number: 7, repo: "acme/widgets" },
      "gh",
      "git",
    ),
    /no longer points at the repository/,
  );
  assert.equal(wrote(moved), false);
});

test("enable then cancel writes the confirmed PR, method and head, and returns what GitHub reads back", async () => {
  const calls = scriptGh({ autoMergeAllowed: true, canEnable: true });

  const on = await prEnableAutoMerge(
    repoDir(),
    { headSha: "head1", method: "MERGE", number: 7, repo: "ACME/widgets" },
    "gh",
    "git",
  );

  assert.deepEqual(calls.mutations, [
    { head: "head1", id: "PR_1", kind: "enable", method: "MERGE" },
  ]);
  assert.deepEqual(on.pr?.autoMerge, { enabledBy: "you", method: "MERGE" });

  const off = await prDisableAutoMerge(
    repoDir(),
    { number: 7, repo: "acme/widgets" },
    "gh",
    "git",
  );

  assert.deepEqual(calls.mutations.at(-1), { id: "PR_1", kind: "disable" });
  assert.equal(off.pr?.autoMerge, null);
  assert.equal(
    calls.some((args) => args[0] === "pr" && args[1] === "merge"),
    false,
  );
});

test("a GitHub mutation error is surfaced, not reported as success", async () => {
  scriptGh({
    autoMergeAllowed: true,
    canEnable: true,
    mutationError: "Pull request is in clean status",
  });

  await assert.rejects(
    prEnableAutoMerge(
      repoDir(),
      { headSha: "head1", method: "SQUASH", number: 7, repo: "acme/widgets" },
      "gh",
      "git",
    ),
    /Auto-merge not requested: Pull request is in clean status/,
  );
});

test("review feedback is read-only and degrades when gh has no answer", async () => {
  const calls: string[][] = [];

  mockExecFile.mockImplementation((_bin, args, _opts, cb) => {
    calls.push(args);
    cb(new Error("not logged in"), "", "gh auth login");
  });

  assert.deepEqual(await prReviewFeedback(repoDir(), 7, "gh", "git"), {
    ghReady: false,
    pr: null,
    reviews: [],
    viewer: "",
  });
  assert.equal(wrote(calls), false);
});
