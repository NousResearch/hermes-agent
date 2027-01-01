/**
 * Renderer-bundle skew detection.
 *
 * The desktop UI (including bundled plugins like Bot Mode) is compiled into
 * the app binary at build time, while `hermes update` only moves the source
 * tree. A user who updates from the terminal — or whose in-app update failed
 * on the bundle-swap leg — ends up running a NEW runtime under an OLD
 * renderer: About proudly reports the new Hermes version while the sidebar
 * is missing the features that version shipped (the "no Bots tab after the
 * Bot Mode update" reports).
 *
 * Detection: the packaged build carries install-stamp.json with the commit
 * it was built from. If commits touching the RUNTIME paths of apps/desktop
 * exist in the source tree AFTER that stamp commit, the running renderer is
 * provably missing desktop changes the installed runtime has:
 *
 *   git merge-base --is-ancestor <stampCommit> HEAD
 *   git rev-list --count <stampCommit>..HEAD -- <RUNTIME_PATHS>
 *   git ls-tree <stampCommit> / HEAD -- <RUNTIME_PATHS>   (only when the count is positive)
 *
 * The count is evidence and the endpoint content is the verdict: a change and its revert
 * inside one update range leave the runtime byte-identical, which is exactly when
 * `hermes update` reuses the packaged app (hermes_cli/desktop_build_reuse.py).
 *
 * Ancestry has to come first, because `A..HEAD` only means "how far HEAD is
 * ahead of A" when A is an ancestor of HEAD. When it is not, the range
 * degenerates to HEAD's own history and the count stops describing skew at
 * all: an update that rewrote the tree into a synthetic root leaves a stamp
 * commit that still resolves but sits on a disconnected graph, so the count
 * is a permanent >= 1 even when apps/desktop is byte-identical (#92233).
 * Resolving the stamp is not enough — an unknown commit already exits
 * non-zero below, but a merely *unrelated* one exits 0 with a positive count.
 *
 * Scoping to runtime paths keeps this quiet for the common cases where the
 * repo advances without user-visible desktop changes: agent-only commits
 * elsewhere in the repo, and docs / e2e spec / dev-script churn under
 * apps/desktop that never reaches the shipped renderer or main process
 * (#99832).
 *
 * Fail-quiet by design: no stamp (dev runs), a fallback all-zero stamp
 * (non-git build), an unknown commit (stamp predates a shallow clone's
 * history), a stamp that is not an ancestor of HEAD, or any git failure all
 * report "not stale". This warning must never false-positive — it tells
 * users their install is torn.
 *
 * Pure + injectable so it is testable without booting Electron or git.
 */

import type { ArtifactKind, InstallStamp } from './install-stamp'

export interface BundleSkewStamp {
  commit: string | null
  /** write-build-stamp.mjs source tag — 'fallback' means the commit is fake. */
  source?: null | string
  /** Artifact runtime shape — only checkout-backed ('bootstrap') builds share a git tree. */
  payload?: ArtifactKind | null
  /** Update steward — only 'self' builds are rebuilt/swapped from a local git checkout. */
  updateMechanism?: InstallStamp['updateMechanism'] | null
}

export interface BundleSkewResult {
  /** Runtime-path commits between the build stamp and HEAD (null = unknowable). */
  desktopCommitsBehind: null | number
  /** True only on positive proof that the renderer predates desktop changes in the tree. */
  outOfSync: boolean
}

export type RunGit = (
  args: string[],
  options: { cwd: string; env?: NodeJS.ProcessEnv; timeoutMs?: number }
) => Promise<{ code: number | null; stderr: string; stdout: string }>

/**
 * The paths that actually reach the user: renderer sources, main-process
 * sources, the HTML entry, the public/ assets Vite copies into the bundle, app
 * icons, and the packaging config -- plus apps/shared, which both bundles
 * compile in (the renderer through the `@hermes/shared` alias, the main process
 * by relative import). Docs, e2e specs, scratch scripts, and dev tooling never
 * reach the shipped app, so a delta confined to them is not a torn install in
 * any way the user can see.
 */
export const RUNTIME_PATHS = [
  'apps/desktop/src',
  'apps/desktop/electron',
  'apps/desktop/index.html',
  'apps/desktop/public',
  'apps/desktop/assets',
  'apps/desktop/package.json',
  'apps/desktop/vite.config.ts',
  'apps/shared/src',
  'apps/shared/package.json'
] as const

const NOT_STALE: BundleSkewResult = { desktopCommitsBehind: null, outOfSync: false }

type GitOptions = Parameters<RunGit>[1]

/**
 * True only on proof that every runtime path holds the same object at the stamp and at HEAD
 * (equal object ids are equal content). An empty or failed listing proves nothing, so the
 * commit count keeps the verdict.
 */
async function runtimeContentMatches(runGit: RunGit, stampCommit: string, options: GitOptions): Promise<boolean> {
  const [built, head] = await Promise.all(
    [stampCommit, 'HEAD'].map(commit => runGit(['ls-tree', commit, '--', ...RUNTIME_PATHS], options))
  )

  return built.code === 0 && head.code === 0 && built.stdout.trim() !== '' && built.stdout === head.stdout
}

/**
 * True when this build is owned by a local git checkout whose commits can leave
 * the compiled renderer behind.
 *
 * Bundled builds (`payload: 'bundled'`) ship their own runtime inside the
 * artifact resources, light builds (`payload: 'light'`) carry no local runtime,
 * and builds steered by another updater (`updateMechanism` other than `'self'`)
 * are replaced as packaged artifacts rather than rebuilt from a coexisting
 * `~/.hermes/hermes-agent` checkout (#166398). Legacy or minimal stamps that
 * omit both fields keep checkout skew detection active.
 */
function isCheckoutManagedStamp(stamp: BundleSkewStamp | null): boolean {
  if (!stamp) {
    return false
  }

  if (stamp.payload && stamp.payload !== 'bootstrap') {
    return false
  }

  if (stamp.updateMechanism && stamp.updateMechanism !== 'self') {
    return false
  }

  return true
}

/**
 * About/version polls share one check per checkout, including failed checks.
 * `isUpdating` may answer asynchronously (the marker's owner liveness is an
 * async judgement); a sync answer keeps the check synchronous.
 */
export function createBundleSkewChecker(
  stamp: BundleSkewStamp | null,
  runGit: RunGit,
  { isUpdating, now = Date.now }: { isUpdating: () => boolean | Promise<boolean>; now?: () => number }
): (repoRoot: string) => Promise<BundleSkewResult> {
  if (!isCheckoutManagedStamp(stamp)) {
    return () => Promise.resolve(NOT_STALE)
  }

  const pending = new Map<string, Promise<BundleSkewResult>>()
  const cached = new Map<string, { result: BundleSkewResult; at: number }>()

  const checkUnlessUpdating = (repoRoot: string, updating: boolean): Promise<BundleSkewResult> => {
    if (updating) {
      cached.clear()

      return Promise.resolve(NOT_STALE)
    }

    const running = pending.get(repoRoot)

    if (running) {
      return running
    }

    const previous = cached.get(repoRoot)

    if (previous && now() - previous.at < 30_000) {
      return Promise.resolve(previous.result)
    }

    const check = detectBundleSkew(stamp, runGit, repoRoot)
      .then(async result => {
        if (await isUpdating()) {
          return NOT_STALE
        }

        cached.set(repoRoot, { result, at: now() })

        return result
      })
      .finally(() => pending.delete(repoRoot))

    pending.set(repoRoot, check)

    return check
  }

  return repoRoot => {
    const updating = isUpdating()

    return typeof updating === 'boolean'
      ? checkUnlessUpdating(repoRoot, updating)
      : updating.then(answer => checkUnlessUpdating(repoRoot, answer))
  }
}

/** Matches write-build-stamp.mjs's all-zero placeholder for non-git builds. */
export function isFallbackCommit(commit: string): boolean {
  return /^0{7,40}$/.test(commit)
}

export async function detectBundleSkew(
  stamp: BundleSkewStamp | null,
  runGit: RunGit,
  repoRoot: string
): Promise<BundleSkewResult> {
  if (
    !isCheckoutManagedStamp(stamp) ||
    !stamp?.commit ||
    stamp.source === 'fallback' ||
    isFallbackCommit(stamp.commit)
  ) {
    return NOT_STALE
  }

  try {
    // A path-filtered walk of a tree:0 clone can otherwise fetch its entire
    // missing history. Older Git ignores NO_LAZY_FETCH, so also bound and reap
    // the process tree in execGit, not just the promise waiting for it.
    const options = {
      cwd: repoRoot,
      env: { ...process.env, GIT_NO_LAZY_FETCH: '1', GIT_TERMINAL_PROMPT: '0', GCM_INTERACTIVE: 'Never' },
      timeoutMs: 5000
    }

    // Exit 0 = ancestor, 1 = unrelated or diverged, anything else = git could
    // not answer (unknown object, shallow clone, not a repo). Only the first
    // makes the checks below a statement about skew, and the other two are the
    // same "unknowable" the branches above already answer quietly. Ancestry is
    // also what gives a content comparison a direction: without it, differing
    // content could mean the checkout is OLDER than the build.
    const ancestry = await runGit(['merge-base', '--is-ancestor', stamp.commit, 'HEAD'], options)

    if (ancestry.code !== 0) {
      return NOT_STALE
    }

    const result = await runGit(['rev-list', '--count', `${stamp.commit}..HEAD`, '--', ...RUNTIME_PATHS], options)

    if (result.code !== 0) {
      // A treeless (tree:0) checkout holds trees only for commits it checked
      // out: the walk above needs every intermediate one and fails, but the
      // stamp and HEAD endpoints are usually local. With ancestry proven, a
      // differing endpoint diff means the renderer predates runtime changes.
      // Exit 1 = differ; anything else (a stamp tree that is missing too) is
      // still unknowable.
      const diff = await runGit(['diff', '--quiet', stamp.commit, 'HEAD', '--', ...RUNTIME_PATHS], options)

      return diff.code === 1 ? { desktopCommitsBehind: null, outOfSync: true } : NOT_STALE
    }

    const count = Number.parseInt(result.stdout.trim(), 10)

    if (!Number.isFinite(count) || count <= 0) {
      return { desktopCommitsBehind: Number.isFinite(count) ? count : null, outOfSync: false }
    }

    // Commits are evidence, content is the verdict: a change and its revert in one update range
    // count 2 but leave the runtime byte-identical, and `hermes update` then rightly reuses the
    // packaged app instead of rebuilding it. Warning there would never clear.
    return { desktopCommitsBehind: count, outOfSync: !(await runtimeContentMatches(runGit, stamp.commit, options)) }
  } catch {
    return NOT_STALE
  }
}
