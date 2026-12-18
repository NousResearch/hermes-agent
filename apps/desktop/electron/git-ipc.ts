// IPC surface for git-driven features: worktree management ("Start work"),
// the composer coding rail's repo status, the Codex-style review pane, and
// repo-first project discovery. Extracted from main.ts; the git/gh binary
// resolvers stay injected because main.ts also uses them for self-update and
// plugin installs.
import { ipcMain } from 'electron'

import type * as GitRepoScan from './git-repo-scan'
import type * as GitReviewOps from './git-review-ops'
import type * as GitWorktreeOps from './git-worktree-ops'

let gitReviewOpsPromise: Promise<typeof GitReviewOps> | undefined
let gitWorktreeOpsPromise: Promise<typeof GitWorktreeOps> | undefined
let gitRepoScanPromise: Promise<typeof GitRepoScan> | undefined

const loadReviewOps = () =>
  (gitReviewOpsPromise ??= import('./git-review-ops').catch(err => {
    gitReviewOpsPromise = undefined
    throw err
  }))
const loadWorktreeOps = () =>
  (gitWorktreeOpsPromise ??= import('./git-worktree-ops').catch(err => {
    gitWorktreeOpsPromise = undefined
    throw err
  }))
const loadRepoScan = () =>
  (gitRepoScanPromise ??= import('./git-repo-scan').catch(err => {
    gitRepoScanPromise = undefined
    throw err
  }))

export interface GitIpcDeps {
  resolveGitBinary: () => string | null
  resolveGhBinary: () => string | null

  // The profile a window serves (its route, else the primary) under the Hermes
  // root: that profile's config.yaml sets `worktree_min_free_gb`.
  root: string
  windowConnectionRoutes: { get: (webContentsId: number) => null | { profile?: null | string } }
  primaryProfileKey: () => string
}

export function registerGitIpc(deps: GitIpcDeps) {
  const { resolveGitBinary, resolveGhBinary } = deps

  // Git-driven worktree management ("Start work" flow). Errors surface to the
  // renderer as rejected promises so it can toast a friendly message.
  ipcMain.handle('hermes:git:worktreeList', async (_event, repoPath) =>
    (await loadWorktreeOps()).listWorktrees(repoPath, resolveGitBinary())
  )

  ipcMain.handle('hermes:git:worktreeAdd', async (event, repoPath, options) => {
    const profile = deps.windowConnectionRoutes.get(event.sender.id)?.profile ?? deps.primaryProfileKey()
    const [{ addWorktree }, { localSkinHome }, { readWorktreeMinFreeGb }] = await Promise.all([
      loadWorktreeOps(),
      import('./local-skin'),
      import('./worktree-disk-space')
    ])
    const floor = readWorktreeMinFreeGb(localSkinHome(deps.root, profile))
    return addWorktree(repoPath, options || {}, resolveGitBinary(), floor)
  })

  ipcMain.handle('hermes:git:worktreeRemove', async (_event, repoPath, worktreePath, options) =>
    (await loadWorktreeOps()).removeWorktree(repoPath, worktreePath, options || {}, resolveGitBinary())
  )

  ipcMain.handle('hermes:git:branchSwitch', async (_event, repoPath, branch) =>
    (await loadWorktreeOps()).switchBranch(repoPath, branch, resolveGitBinary())
  )

  ipcMain.handle('hermes:git:branchList', async (_event, repoPath) =>
    (await loadWorktreeOps()).listBranches(repoPath, resolveGitBinary())
  )

  ipcMain.handle('hermes:git:baseBranchList', async (_event, repoPath) =>
    (await loadWorktreeOps()).listBaseBranches(repoPath, resolveGitBinary())
  )

  // Compact repo status (branch, ahead/behind, change counts + files) for the
  // composer coding rail. Returns null on a non-repo / remote backend so the rail
  // hides cleanly rather than erroring.
  ipcMain.handle('hermes:git:repoStatus', async (_event, repoPath) =>
    (await loadReviewOps()).repoStatus(repoPath, resolveGitBinary())
  )

  // Codex-style review pane: list changed files for a scope, fetch one file's
  // unified diff, and stage / unstage / revert. Reads return empty on failure;
  // mutations reject so the renderer can toast.
  ipcMain.handle('hermes:git:review:list', async (_event, repoPath, scope, baseRef) =>
    (await loadReviewOps()).reviewList(repoPath, scope, baseRef, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:diff', async (_event, repoPath, filePath, scope, baseRef, staged) =>
    (await loadReviewOps()).reviewDiff(repoPath, filePath, scope, baseRef, staged, resolveGitBinary())
  )
  // Working-tree-vs-HEAD diff for one file (the preview's "show the diff" view).
  ipcMain.handle('hermes:git:fileDiff', async (_event, repoPath, filePath) =>
    (await loadReviewOps()).fileDiffVsHead(repoPath, filePath, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:stage', async (_event, repoPath, filePath) =>
    (await loadReviewOps()).reviewStage(repoPath, filePath ?? null, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:unstage', async (_event, repoPath, filePath) =>
    (await loadReviewOps()).reviewUnstage(repoPath, filePath ?? null, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:revert', async (_event, repoPath, filePath) =>
    (await loadReviewOps()).reviewRevert(repoPath, filePath ?? null, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:revParse', async (_event, repoPath, ref) =>
    (await loadReviewOps()).reviewRevParse(repoPath, ref, resolveGitBinary())
  )
  // Pinned comparisons: a past turn's two snapshots, or a chosen base resolved to an id.
  ipcMain.handle('hermes:git:review:snapshot', async (_event, repoPath) =>
    (await loadReviewOps()).reviewSnapshot(repoPath, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:resolveTarget', async (_event, repoPath, ref, mode) =>
    (await loadReviewOps()).reviewResolveTarget(repoPath, ref, mode, resolveGitBinary())
  )
  // Explicit "Ask the agent to review" only: where an agent on this machine reads a pinned range.
  ipcMain.handle('hermes:git:review:rangeAccess', async (_event, repoPath, spec) =>
    (await loadReviewOps()).reviewRangeAccess(repoPath, spec, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:commit', async (_event, repoPath, message, push) =>
    (await loadReviewOps()).reviewCommit(repoPath, message, Boolean(push), resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:commitContext', async (_event, repoPath) =>
    (await loadReviewOps()).reviewCommitContext(repoPath, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:push', async (_event, repoPath) =>
    (await loadReviewOps()).reviewPush(repoPath, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:shipInfo', async (_event, repoPath) =>
    (await loadReviewOps()).reviewShipInfo(repoPath, resolveGhBinary(), resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:prList', async (_event, repoPath, branches, numbers) =>
    (await loadReviewOps()).reviewPrList(repoPath, resolveGhBinary(), branches, numbers, resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:createPr', async (_event, repoPath) =>
    (await loadReviewOps()).reviewCreatePr(repoPath, resolveGitBinary(), resolveGhBinary())
  )

  // Repo-first project discovery: scan bounded roots for git repos (pure fs walk,
  // no native addon). Never throws to the renderer — failures yield an empty list.
  ipcMain.handle('hermes:git:scanRepos', async (_event, roots, options) => {
    try {
      return await (await loadRepoScan()).scanGitRepos(roots || [], options || {})
    } catch {
      return []
    }
  })
}
