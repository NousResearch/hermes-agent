// PR automation for the review pane: read the repository's merge policy, ask
// GitHub to merge a PR once its own rules pass (platform auto-merge), revoke
// that request, and read a PR's submitted reviews for the per-chat feedback
// watch. Every call goes through the user's logged-in `gh`.
//
// Remote writes are limited to the two auto-merge mutations. Neither ever
// merges immediately: when the repository disallows auto-merge, the method is
// off, the head moved, or GitHub will not queue the PR, the call refuses with
// a reason instead of falling back to `gh pr merge`.

import { runGh } from "./git-review-ops";
import { resolveRequestedPathForIpc } from "./hardening";

export type PrMergeMethod = "MERGE" | "REBASE" | "SQUASH";

export interface PrMergePolicy {
  ghReady: boolean;
  pr: null | {
    autoMerge: null | { enabledBy: string; method: PrMergeMethod };
    baseRef: string;
    canDisable: boolean;
    canEnable: boolean;
    headSha: string;
    isDraft: boolean;
    mergeState: string;
    number: number;
    state: string;
    url: string;
  };
  repo: null | {
    autoMergeAllowed: boolean;
    mergeQueue: boolean;
    methods: PrMergeMethod[];
    nameWithOwner: string;
  };
}

export interface PrReviewComment {
  body: string;
  line: null | number;
  path: string;
}

export interface PrReview {
  association: string;
  author: string;
  authorKind: string;
  body: string;
  comments: PrReviewComment[];
  commitSha: string;
  id: string;
  state: string;
  submittedAt: string;
}

export interface PrReviewFeedback {
  ghReady: boolean;
  pr: null | {
    baseRef: string;
    baseSha: string;
    headSha: string;
    number: number;
    repo: string;
    state: string;
    url: string;
  };
  reviews: PrReview[];
  viewer: string;
}

const REVIEW_BODY_MAX = 4_000;
const REVIEW_COMMENT_MAX = 2_000;
const REVIEW_COMMENTS_PER_REVIEW = 30;
const REVIEWS_READ = 50;

const NOT_READY_POLICY: PrMergePolicy = {
  ghReady: false,
  pr: null,
  repo: null,
};
const NOT_READY_FEEDBACK: PrReviewFeedback = {
  ghReady: false,
  pr: null,
  reviews: [],
  viewer: "",
};

const POLICY_QUERY = `query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    nameWithOwner autoMergeAllowed mergeCommitAllowed squashMergeAllowed rebaseMergeAllowed
    pullRequest(number: $number) {
      id number url state isDraft headRefOid baseRefName mergeStateStatus
      viewerCanEnableAutoMerge viewerCanDisableAutoMerge
      autoMergeRequest { mergeMethod enabledBy { login } }
    }
  }
}`;

const QUEUE_QUERY = `query($owner: String!, $name: String!, $branch: String!) {
  repository(owner: $owner, name: $name) { mergeQueue(branch: $branch) { id } }
}`;

const FEEDBACK_QUERY = `query($owner: String!, $name: String!, $number: Int!) {
  viewer { login }
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      number url state headRefOid baseRefOid baseRefName
      reviews(last: ${REVIEWS_READ}) {
        nodes {
          id state body submittedAt authorAssociation
          author { __typename login }
          commit { oid }
          comments(first: ${REVIEW_COMMENTS_PER_REVIEW}) { nodes { path line body } }
        }
      }
    }
  }
}`;

const ENABLE_MUTATION = `mutation($id: ID!, $method: PullRequestMergeMethod!, $head: GitObjectID!) {
  enablePullRequestAutoMerge(input: { pullRequestId: $id, mergeMethod: $method, expectedHeadOid: $head }) {
    clientMutationId
  }
}`;

const DISABLE_MUTATION = `mutation($id: ID!) {
  disablePullRequestAutoMerge(input: { pullRequestId: $id }) { clientMutationId }
}`;

const clip = (text: unknown, max: number): string => {
  const value = String(text ?? "");

  return value.length > max ? `${value.slice(0, max)}…` : value;
};

function cwdFor(repoPath: string, purpose: string): null | string {
  try {
    return resolveRequestedPathForIpc(repoPath, { purpose });
  } catch {
    return null;
  }
}

async function repoSlug(
  cwd: string,
  ghBin,
): Promise<null | { name: string; owner: string }> {
  const repo = await runGh(
    ["repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"],
    cwd,
    ghBin,
  );
  const [owner, name] = repo.stdout.trim().split("/");

  return repo.ok && owner && name ? { name, owner } : null;
}

async function graphql(
  cwd: string,
  ghBin,
  query: string,
  vars: Record<string, number | string>,
) {
  const args = ["api", "graphql", "-f", `query=${query}`];

  for (const [key, value] of Object.entries(vars)) {
    args.push(typeof value === "number" ? "-F" : "-f", `${key}=${value}`);
  }

  const res = await runGh(args, cwd, ghBin);
  let parsed: any = null;

  try {
    parsed = JSON.parse(res.stdout || "null");
  } catch {
    parsed = null;
  }

  const errors = Array.isArray(parsed?.errors)
    ? parsed.errors.map((e) => String(e?.message || "")).filter(Boolean)
    : [];

  return {
    data: parsed?.data ?? null,
    error: errors.join("; ") || (res.ok ? "" : res.stderr.trim()),
    ok: res.ok,
  };
}

function methodsOf(repo): PrMergeMethod[] {
  const methods: PrMergeMethod[] = [];

  if (repo.squashMergeAllowed) {
    methods.push("SQUASH");
  }

  if (repo.mergeCommitAllowed) {
    methods.push("MERGE");
  }

  if (repo.rebaseMergeAllowed) {
    methods.push("REBASE");
  }

  return methods;
}

async function readPolicy(cwd: string, number: number, ghBin) {
  const slug = await repoSlug(cwd, ghBin);

  if (!slug) {
    return { id: "", policy: NOT_READY_POLICY, slug: null };
  }

  const res = await graphql(cwd, ghBin, POLICY_QUERY, { ...slug, number });
  const repo = res.data?.repository;
  const pr = repo?.pullRequest;

  if (!repo || !pr) {
    return { id: "", policy: NOT_READY_POLICY, slug };
  }

  // A merge queue changes what "merge when ready" means (the queue may
  // rebuild and pick its own method), so the confirm step names it.
  const queue = await graphql(cwd, ghBin, QUEUE_QUERY, {
    ...slug,
    branch: String(pr.baseRefName || ""),
  });

  const policy: PrMergePolicy = {
    ghReady: true,
    pr: {
      autoMerge: pr.autoMergeRequest
        ? {
            enabledBy: String(pr.autoMergeRequest.enabledBy?.login || ""),
            method: pr.autoMergeRequest.mergeMethod as PrMergeMethod,
          }
        : null,
      baseRef: String(pr.baseRefName || ""),
      canDisable: Boolean(pr.viewerCanDisableAutoMerge),
      canEnable: Boolean(pr.viewerCanEnableAutoMerge),
      headSha: String(pr.headRefOid || ""),
      isDraft: Boolean(pr.isDraft),
      mergeState: String(pr.mergeStateStatus || ""),
      number: Number(pr.number) || number,
      state: String(pr.state || ""),
      url: String(pr.url || ""),
    },
    repo: {
      autoMergeAllowed: Boolean(repo.autoMergeAllowed),
      mergeQueue: Boolean(queue.data?.repository?.mergeQueue?.id),
      methods: methodsOf(repo),
      nameWithOwner: String(repo.nameWithOwner || `${slug.owner}/${slug.name}`),
    },
  };

  return { id: String(pr.id || ""), policy, slug };
}

/** Repository merge policy plus the PR's auto-merge state. Reads only. */
async function prMergePolicy(
  repoPath: string,
  number: number,
  ghBin,
  gitBin?: null | string,
): Promise<PrMergePolicy> {
  const cwd =
    gitBin === null || !Number(number)
      ? null
      : cwdFor(repoPath, "PR merge policy");

  return cwd
    ? (await readPolicy(cwd, Number(number), ghBin)).policy
    : NOT_READY_POLICY;
}

/** Why GitHub would refuse to queue this PR, checked before any write. */
const wrongRepo = (policy: PrMergePolicy, expected: string) =>
  !expected ||
  (policy.repo?.nameWithOwner ?? "").toLowerCase() !==
    String(expected).toLowerCase();

export function autoMergeRefusal(
  policy: PrMergePolicy,
  method: PrMergeMethod,
  headSha: string,
  expectedRepo: string,
): null | string {
  if (!policy.ghReady || !policy.pr || !policy.repo) {
    return "GitHub did not return this pull request";
  }

  if (wrongRepo(policy, expectedRepo)) {
    return "this checkout no longer points at the repository you confirmed";
  }

  if (!policy.repo.autoMergeAllowed) {
    return "this repository does not allow auto-merge";
  }

  if (policy.pr.state !== "OPEN") {
    return `the pull request is ${policy.pr.state.toLowerCase()}`;
  }

  if (policy.pr.headSha !== headSha) {
    return "the pull request head moved since you confirmed";
  }

  if (!policy.repo.methods.includes(method)) {
    return `this repository does not allow ${method.toLowerCase()} merges`;
  }

  if (!policy.pr.canEnable) {
    return "GitHub will not queue this pull request (it can already merge, or you lack permission)";
  }

  return null;
}

async function prEnableAutoMerge(
  repoPath: string,
  request: {
    headSha: string;
    method: PrMergeMethod;
    number: number;
    repo: string;
  },
  ghBin,
  gitBin?: null | string,
): Promise<PrMergePolicy> {
  if (gitBin === null) {
    throw new Error("git is not available");
  }

  const cwd = resolveRequestedPathForIpc(repoPath, {
    purpose: "PR enable auto-merge",
  });
  const { id, policy, slug } = await readPolicy(
    cwd,
    Number(request.number),
    ghBin,
  );
  const refusal = autoMergeRefusal(
    policy,
    request.method,
    String(request.headSha || ""),
    String(request.repo || ""),
  );

  if (refusal || !slug) {
    throw new Error(
      `Auto-merge not requested: ${refusal || "no GitHub repository"}`,
    );
  }

  const res = await graphql(cwd, ghBin, ENABLE_MUTATION, {
    head: request.headSha,
    id,
    method: request.method,
  });

  if (!res.ok || res.error) {
    throw new Error(
      `Auto-merge not requested: ${res.error || "GitHub refused the request"}`,
    );
  }

  return (await readPolicy(cwd, Number(request.number), ghBin)).policy;
}

async function prDisableAutoMerge(
  repoPath: string,
  request: { number: number; repo: string },
  ghBin,
  gitBin?: null | string,
): Promise<PrMergePolicy> {
  if (gitBin === null) {
    throw new Error("git is not available");
  }

  const cwd = resolveRequestedPathForIpc(repoPath, {
    purpose: "PR disable auto-merge",
  });
  const { id, policy } = await readPolicy(cwd, Number(request.number), ghBin);

  if (!policy.ghReady || wrongRepo(policy, String(request.repo || ""))) {
    throw new Error(
      "Auto-merge not cancelled: this checkout no longer points at the repository you confirmed",
    );
  }

  if (!policy.pr?.autoMerge) {
    return policy;
  }

  const res = await graphql(cwd, ghBin, DISABLE_MUTATION, { id });

  if (!res.ok || res.error) {
    throw new Error(
      `Auto-merge not cancelled: ${res.error || "GitHub refused the request"}`,
    );
  }

  return (await readPolicy(cwd, Number(request.number), ghBin)).policy;
}

function reviewOf(node): null | PrReview {
  if (!node?.id) {
    return null;
  }

  return {
    association: String(node.authorAssociation || "NONE"),
    author: String(node.author?.login || ""),
    authorKind: String(node.author?.__typename || ""),
    body: clip(node.body, REVIEW_BODY_MAX),
    comments: (node.comments?.nodes ?? []).filter(Boolean).map((c) => ({
      body: clip(c.body, REVIEW_COMMENT_MAX),
      line: typeof c.line === "number" ? c.line : null,
      path: String(c.path || ""),
    })),
    commitSha: String(node.commit?.oid || ""),
    id: String(node.id),
    state: String(node.state || ""),
    submittedAt: String(node.submittedAt || ""),
  };
}

/** The PR's submitted reviews with their inline comments, plus who is asking.
 *  Reads only; the text is returned as data for the renderer to quote. */
async function prReviewFeedback(
  repoPath: string,
  number: number,
  ghBin,
  gitBin?: null | string,
): Promise<PrReviewFeedback> {
  const cwd =
    gitBin === null || !Number(number)
      ? null
      : cwdFor(repoPath, "PR review feedback");
  const slug = cwd ? await repoSlug(cwd, ghBin) : null;

  if (!cwd || !slug) {
    return NOT_READY_FEEDBACK;
  }

  const res = await graphql(cwd, ghBin, FEEDBACK_QUERY, {
    ...slug,
    number: Number(number),
  });
  const pr = res.data?.repository?.pullRequest;

  if (!pr) {
    return NOT_READY_FEEDBACK;
  }

  return {
    ghReady: true,
    pr: {
      baseRef: String(pr.baseRefName || ""),
      baseSha: String(pr.baseRefOid || ""),
      headSha: String(pr.headRefOid || ""),
      number: Number(pr.number) || Number(number),
      repo: `${slug.owner}/${slug.name}`,
      state: String(pr.state || ""),
      url: String(pr.url || ""),
    },
    reviews: (pr.reviews?.nodes ?? [])
      .map(reviewOf)
      .filter((r): r is PrReview => Boolean(r)),
    viewer: String(res.data?.viewer?.login || ""),
  };
}

export {
  prDisableAutoMerge,
  prEnableAutoMerge,
  prMergePolicy,
  prReviewFeedback,
};
