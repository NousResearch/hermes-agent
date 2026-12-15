import { hermesApiAs } from "@/api/client";
import type {
  HermesGitBaseBranch,
  HermesGitBranch,
  HermesGitWorktree,
  HermesPrMergePolicy,
  HermesPrReviewFeedback,
  HermesRepoPullRequests,
  HermesRepoStatus,
  HermesReviewList,
  HermesReviewShipInfo,
} from "@/global";
import { hermesApi } from "@/hermes";
import { cleanPath, comparisonPath, isUnderPath } from "@/lib/path-compare";

import { desktopFsProfile, isDesktopFsRemoteMode } from "./desktop-fs";

// Remote-aware git facade. Locally the desktop runs git through Electron
// (window.hermesDesktop.git); on a remote gateway that's the wrong filesystem,
// so we mirror the same surface over the dashboard REST API (/api/git/*) — the
// coding rail, worktree lanes, review pane, and branch ops then act on the
// BACKEND repo where sessions actually run. Mirrors desktop-fs.ts.

type GitBridge = NonNullable<NonNullable<Window["hermesDesktop"]>["git"]>;

type GitApi = <T>(path: string, body?: Record<string, unknown>) => Promise<T>;

/** The gateway (connection, profile) a repo lives on when it is not the window's. */
export interface GitOwnerRoute {
  connectionId: string;
  profile: string;
}

const windowApi: GitApi = <T>(path: string, body?: Record<string, unknown>) => {
  if (!window.hermesDesktop) {
    throw new Error("Hermes Desktop bridge is unavailable");
  }

  return hermesApi<T>(
    body
      ? { body, method: "POST", path, profile: desktopFsProfile() }
      : { path, profile: desktopFsProfile() },
  );
};

const ownerApi =
  (owner: GitOwnerRoute): GitApi =>
  <T>(path: string, body?: Record<string, unknown>) =>
    hermesApiAs<T>(owner, body ? { body, method: "POST", path } : { path });

const CHAT_WORKSPACES_SCAN_PATH = "/api/chat/workspaces?scan=1";

interface ChatWorkspacesScanPayload {
  home?: unknown;
  repos?: unknown;
  scan_enabled?: unknown;
}

export interface RemoteWorkspaceScanResult {
  repos: { label: string; root: string }[];
  scanEnabled: boolean;
}

function expandRemoteScanPath(raw: string, home: string): string {
  const trimmed = raw.trim();

  if (!trimmed || !home) {
    return trimmed;
  }

  if (trimmed === "~") {
    return home;
  }

  if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
    return `${home.replace(/[/\\]+$/, "")}${trimmed.slice(1)}`;
  }

  return trimmed;
}

function repoLabelFromRoot(root: string): string {
  const segments = cleanPath(root)
    .split(/[/\\]+/)
    .filter(Boolean);

  return segments.at(-1) || root;
}

function normalizeRemoteScannedRepos(
  rawRepos: unknown[],
  home: string,
  excludePaths?: string[],
): { label: string; root: string }[] {
  const exclusions = (excludePaths || [])
    .map((entry) => expandRemoteScanPath(entry, home))
    .filter(Boolean);
  const seen = new Set<string>();
  const normalized: { label: string; root: string }[] = [];

  for (const entry of rawRepos) {
    if (!entry || typeof entry !== "object") {
      continue;
    }

    const record = entry as { label?: unknown; root?: unknown };
    const root = typeof record.root === "string" ? record.root.trim() : "";

    if (!root) {
      continue;
    }

    if (exclusions.some((excluded) => isUnderPath(excluded, root))) {
      continue;
    }

    const dedupeKey = comparisonPath(cleanPath(root));

    if (seen.has(dedupeKey)) {
      continue;
    }

    seen.add(dedupeKey);
    const rawLabel =
      typeof record.label === "string" ? record.label.trim() : "";
    normalized.push({ label: rawLabel || repoLabelFromRoot(root), root });
  }

  return normalized;
}

async function fetchRemoteWorkspaceRepos(
  api: GitApi,
  options?: { excludePaths?: string[] },
): Promise<RemoteWorkspaceScanResult> {
  const payload = await api<ChatWorkspacesScanPayload>(
    CHAT_WORKSPACES_SCAN_PATH,
  );

  if (
    !payload ||
    typeof payload !== "object" ||
    !Array.isArray(payload.repos)
  ) {
    throw new Error("/api/chat/workspaces returned no repo list");
  }

  const scanEnabled = payload.scan_enabled !== false;
  const home = typeof payload.home === "string" ? payload.home.trim() : "";

  return {
    repos: scanEnabled
      ? normalizeRemoteScannedRepos(payload.repos, home, options?.excludePaths)
      : [],
    scanEnabled,
  };
}

export function scanRemoteWorkspaceRepos(owner?: {
  connectionId?: null | string;
  profile?: string;
}): Promise<RemoteWorkspaceScanResult> {
  const api: GitApi = owner?.connectionId
    ? ownerApi({
        connectionId: owner.connectionId,
        profile: owner.profile || "default",
      })
    : <T>(path: string, body?: Record<string, unknown>) =>
        hermesApi<T>(
          body
            ? {
                body,
                method: "POST",
                path,
                ...(owner?.profile ? { profile: owner.profile } : {}),
              }
            : { path, ...(owner?.profile ? { profile: owner.profile } : {}) },
        );

  return fetchRemoteWorkspaceRepos(api);
}

function remoteGitVia(api: GitApi): GitBridge {
  const gitGet = <T>(
    route: string,
    params: Record<string, boolean | null | string | undefined>,
  ): Promise<T> => {
    const query = new URLSearchParams();

    for (const [key, value] of Object.entries(params)) {
      if (value !== null && value !== undefined) {
        query.set(key, String(value));
      }
    }

    return api<T>(`/api/git/${route}?${query.toString()}`);
  };

  const gitPost = <T>(
    route: string,
    body: Record<string, unknown>,
  ): Promise<T> => api<T>(`/api/git/${route}`, body);

  return {
    worktreeList: async (repoPath) =>
      (
        await gitGet<{ worktrees: HermesGitWorktree[] }>("worktrees", {
          path: repoPath,
        })
      ).worktrees,

    worktreeAdd: (repoPath, options) =>
      gitPost("worktree/add", { path: repoPath, ...options }),

    worktreeRemove: (repoPath, worktreePath, options) =>
      gitPost("worktree/remove", {
        force: options?.force ?? false,
        path: repoPath,
        worktreePath,
      }),

    branchSwitch: (repoPath, branch) =>
      gitPost("branch/switch", { branch, path: repoPath }),

    branchList: async (repoPath) =>
      (
        await gitGet<{ branches: HermesGitBranch[] }>("branches", {
          path: repoPath,
        })
      ).branches,

    baseBranchList: async (repoPath) =>
      (
        await gitGet<{ branches: HermesGitBaseBranch[] }>("base-branches", {
          path: repoPath,
        })
      ).branches,

    repoStatus: (repoPath) =>
      gitGet<HermesRepoStatus | null>("status", { path: repoPath }),

    fileDiff: async (repoPath, filePath) =>
      (
        await gitGet<{ diff: string }>("file-diff", {
          file: filePath,
          path: repoPath,
        })
      ).diff,

    review: {
      list: (repoPath, scope, baseRef) =>
        gitGet<HermesReviewList>("review/list", {
          base: baseRef,
          path: repoPath,
          scope,
        }),

      diff: async (repoPath, filePath, scope, baseRef, staged) =>
        (
          await gitGet<{ diff: string }>("review/diff", {
            base: baseRef,
            file: filePath,
            path: repoPath,
            scope,
            staged,
          })
        ).diff,

      stage: (repoPath, filePath) =>
        gitPost("review/stage", { file: filePath || null, path: repoPath }),

      unstage: (repoPath, filePath) =>
        gitPost("review/unstage", { file: filePath || null, path: repoPath }),

      revert: (repoPath, filePath) =>
        gitPost("review/revert", { file: filePath || null, path: repoPath }),

      revParse: async (repoPath, ref) =>
        (
          await gitGet<{ sha: null | string }>("review/rev-parse", {
            path: repoPath,
            ref,
          })
        ).sha,

      commit: (repoPath, message, push) =>
        gitPost("review/commit", { message, path: repoPath, push }),

      commitContext: (repoPath) =>
        gitGet("review/commit-context", { path: repoPath }),

      push: (repoPath) => gitPost("review/push", { path: repoPath }),

      shipInfo: (repoPath) =>
        gitGet<HermesReviewShipInfo>("review/ship-info", { path: repoPath }),

      prList: (repoPath, branches, numbers) =>
        gitPost<HermesRepoPullRequests>("review/pr-list", {
          branches,
          numbers: numbers ?? [],
          path: repoPath,
        }),

      createPr: (repoPath) => gitPost("review/create-pr", { path: repoPath }),

      mergePolicy: (repoPath, number) =>
        gitGet<HermesPrMergePolicy>("review/merge-policy", {
          number: String(number),
          path: repoPath,
        }),

      enableAutoMerge: (repoPath, request) =>
        gitPost<HermesPrMergePolicy>("review/auto-merge", {
          ...request,
          enable: true,
          path: repoPath,
        }),

      disableAutoMerge: (repoPath, request) =>
        gitPost<HermesPrMergePolicy>("review/auto-merge", {
          enable: false,
          number: request.number,
          path: repoPath,
          repo: request.repo,
        }),

      feedback: (repoPath, number) =>
        gitGet<HermesPrReviewFeedback>("review/feedback", {
          number: String(number),
          path: repoPath,
        }),
    },

    // Host owns `desktop.repo_scan_roots` and crawls its own disk via
    // `GET /api/chat/workspaces?scan=1`; honor client-side disable/exclusions
    // and degrade to `[]` on older gateways or when host scanning is disabled.
    scanRepos: async (_roots, options) => {
      if (options?.enabled === false) {
        return [];
      }

      try {
        const result = await fetchRemoteWorkspaceRepos(api, options);

        return result.scanEnabled ? result.repos : [];
      } catch {
        return [];
      }
    },
  };
}

const remoteGit = remoteGitVia(windowApi);

export function desktopGit(): GitBridge | undefined {
  if (typeof window === "undefined") {
    return undefined;
  }

  return isDesktopFsRemoteMode() ? remoteGit : window.hermesDesktop?.git;
}

/** Git for a repo another gateway owns: that gateway's /api/git, so worktrees and branch switches
 *  happen on the machine the repo is on. */
export function desktopGitFor(owner: GitOwnerRoute): GitBridge | undefined {
  return typeof window === "undefined"
    ? undefined
    : remoteGitVia(ownerApi(owner));
}
