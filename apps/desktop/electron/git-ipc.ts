// IPC surface for git-driven features: worktree management ("Start work"),
// the composer coding rail's repo status, the Codex-style review pane, and
// repo-first project discovery. Extracted from main.ts; the git/gh binary
// resolvers stay injected because main.ts also uses them for self-update and
// plugin installs.
import { ipcMain } from 'electron'

import type * as GitRepoScan from './git-repo-scan'
import type * as GitReviewHunk from './git-review-hunk'
import type * as GitReviewOps from './git-review-ops'
import type * as GitWorktreeOps from './git-worktree-ops'

let gitReviewHunkPromise: Promise<typeof GitReviewHunk> | undefined
let gitReviewOpsPromise: Promise<typeof GitReviewOps> | undefined
let gitWorktreeOpsPromise: Promise<typeof GitWorktreeOps> | undefined
let gitRepoScanPromise: Promise<typeof GitRepoScan> | undefined

const loadReviewHunk = () =>
  (gitReviewHunkPromise ??= import('./git-review-hunk').catch(err => {
    gitReviewHunkPromise = undefined
    throw err
  }))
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
  resolveGitBinary: () => Promise<string | null>
  resolveGhBinary: () => Promise<string | null>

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
    (await loadWorktreeOps()).listWorktrees(repoPath, await resolveGitBinary())
  )

  ipcMain.handle('hermes:git:worktreeAdd', async (event, repoPath, options) => {
    const profile = deps.windowConnectionRoutes.get(event.sender.id)?.profile ?? deps.primaryProfileKey()
    const [{ addWorktree }, { localSkinHome }, { readWorktreeMinFreeGb }] = await Promise.all([
      loadWorktreeOps(),
      import('./local-skin'),
      import('./worktree-disk-space')
    ])
    const floor = readWorktreeMinFreeGb(localSkinHome(deps.root, profile))
    return addWorktree(repoPath, options || {}, await resolveGitBinary(), floor)
  })

  ipcMain.handle('hermes:git:worktreeRemove', async (_event, repoPath, worktreePath, options) =>
    (await loadWorktreeOps()).removeWorktree(repoPath, worktreePath, options || {}, await resolveGitBinary())
  )

  ipcMain.handle('hermes:git:branchSwitch', async (_event, repoPath, branch) =>
    (await loadWorktreeOps()).switchBranch(repoPath, branch, await resolveGitBinary())
  )

  ipcMain.handle('hermes:git:branchList', async (_event, repoPath) =>
    (await loadWorktreeOps()).listBranches(repoPath, await resolveGitBinary())
  )

  ipcMain.handle('hermes:git:baseBranchList', async (_event, repoPath) =>
    (await loadWorktreeOps()).listBaseBranches(repoPath, await resolveGitBinary())
  )

  // Compact repo status (branch, ahead/behind, change counts + files) for the
  // composer coding rail. Returns null on a non-repo / remote backend so the rail
  // hides cleanly rather than erroring.
  ipcMain.handle('hermes:git:repoStatus', async (_event, repoPath) =>
    (await loadReviewOps()).repoStatus(repoPath, await resolveGitBinary())
  )

  // Codex-style review pane: list changed files for a scope, fetch one file's
  // unified diff, and stage / unstage / revert. Reads return empty on failure;
  // mutations reject so the renderer can toast.
  ipcMain.handle('hermes:git:review:list', async (_event, repoPath, scope, baseRef) =>
    (await loadReviewOps()).reviewList(repoPath, scope, baseRef, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:diff', async (_event, repoPath, filePath, scope, baseRef, staged) =>
    (await loadReviewOps()).reviewDiff(repoPath, filePath, scope, baseRef, staged, await resolveGitBinary())
  )
  // Working-tree-vs-HEAD diff for one file (the preview's "show the diff" view).
  ipcMain.handle('hermes:git:fileDiff', async (_event, repoPath, filePath) =>
    (await loadReviewOps()).fileDiffVsHead(repoPath, filePath, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:stage', async (_event, repoPath, filePath) =>
    (await loadReviewOps()).reviewStage(repoPath, filePath ?? null, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:unstage', async (_event, repoPath, filePath) =>
    (await loadReviewOps()).reviewUnstage(repoPath, filePath ?? null, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:revert', async (_event, repoPath, filePath) =>
    (await loadReviewOps()).reviewRevert(repoPath, filePath ?? null, await resolveGitBinary())
  )
  // One change (hunk) of a file: stage, unstage or revert just that block.
  ipcMain.handle('hermes:git:review:hunk', async (_event, repoPath, filePath, hunk, action) =>
    (await loadReviewHunk()).reviewHunk(repoPath, filePath, hunk, action, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:revParse', async (_event, repoPath, ref) =>
    (await loadReviewOps()).reviewRevParse(repoPath, ref, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:commit', async (_event, repoPath, message, push) =>
    (await loadReviewOps()).reviewCommit(repoPath, message, Boolean(push), await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:commitContext', async (_event, repoPath) =>
    (await loadReviewOps()).reviewCommitContext(repoPath, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:push', async (_event, repoPath) =>
    (await loadReviewOps()).reviewPush(repoPath, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:shipInfo', async (_event, repoPath) =>
    (await loadReviewOps()).reviewShipInfo(repoPath, await resolveGhBinary(), await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:prList', async (_event, repoPath, branches, numbers) =>
    (await loadReviewOps()).reviewPrList(repoPath, await resolveGhBinary(), branches, numbers, await resolveGitBinary())
  )
  ipcMain.handle('hermes:git:review:createPr', async (_event, repoPath) =>
    (await loadReviewOps()).reviewCreatePr(repoPath, await resolveGitBinary(), await resolveGhBinary())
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
