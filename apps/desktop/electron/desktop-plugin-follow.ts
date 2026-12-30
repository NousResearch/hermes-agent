/**
 * Keep this app's copy of a plugin's page at the commit its agent runs on ANOTHER machine.
 *
 * On one computer the reconcile pass copies the page out of `plugins/<name>`. When Hermes runs elsewhere
 * that folder is out of reach, so the installer cloned the page here, and an update on the other machine
 * left it behind. The other machine only says which commit it has; everything else is decided here.
 */
import fsp from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { COMMIT_SHA } from './desktop-plugin-archive'
import {
  checkedDesktopFolderName,
  detectPluginComponents,
  GIT_TIMEOUT_MS,
  noninteractiveGitEnv,
  resolvePluginGitUrl,
  resolvePluginRoot,
  runGitOrThrow,
  sparseCheckoutPattern
} from './desktop-plugin-install'
import {
  type DesktopHalfMarker,
  isLink,
  packageVersion,
  publishDesktopTree,
  readMarker,
  rootLayoutFilter,
  withDesktopPluginsRoot,
  writeDesktopHalfMarker
} from './desktop-plugins-root'
import { execGit } from './no-console-git'

export interface FollowRequest {
  /** The package whose page this app already has. */
  package: string
  /** The repository and full commit the agent has installed (`installed_source`, `installed_sha`). */
  source: string
  sha: string
  /** Which agent on which machine is asking. A copy follows the first one that does. */
  follower: string
}

export interface FollowResult {
  /** `skipped`: this copy does not follow the caller, so nothing was touched. */
  status: 'current' | 'failed' | 'skipped' | 'updated'
  error?: string
}

/** One repository under its usual spellings (`.git`, trailing slash, letter case of a GitHub name). */
function repoKey(gitUrl: string): string {
  const plain = gitUrl.trim().replace(/\/+$/, '').replace(/\.git$/, '')

  return plain.toLowerCase().startsWith('https://github.com/') ? plain.toLowerCase() : plain
}

/** The marker of a page installed here from Git that may follow `request`, else null. Never one copied from
 *  a package on this computer, a linked checkout, a hand-made folder, another repository's, or a copy that
 *  follows somebody else. */
async function followedMarker(target: string, request: FollowRequest): Promise<DesktopHalfMarker | null> {
  const marker = (await isLink(target)) ? null : await readMarker(target)

  if (!marker?.repo || marker.linked) {
    return null
  }

  let markerSource: { gitUrl: string; subdir: null | string }
  let requestSource: { gitUrl: string; subdir: null | string }

  try {
    markerSource = resolvePluginGitUrl(marker.repo)
    requestSource = resolvePluginGitUrl(request.source)
  } catch {
    return null
  }

  return marker.package === request.package &&
    path.resolve(marker.source) === path.resolve(target) &&
    repoKey(markerSource.gitUrl) === repoKey(requestSource.gitUrl) &&
    (!markerSource.subdir || markerSource.subdir === requestSource.subdir) &&
    (marker.follows === undefined || marker.follows === request.follower)
    ? marker
    : null
}

/** Clone `gitUrl` at `sha`, only if one of its own branches or tags holds that commit. Nobody clicks here, and
 *  a Git host also serves commits from other people's forks under the original address. */
async function cloneOwnCommit(gitBin: string, gitUrl: string, subdir: null | string, sha: string): Promise<string> {
  const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'hermes-plugin-'))
  // A stored sign-in is used; asking for one would open a window nobody expects (Git Credential Manager).
  const env = { ...noninteractiveGitEnv(), GCM_INTERACTIVE: 'never' }

  try {
    await runGitOrThrow(gitBin, ['clone', '--filter=blob:none', '--no-checkout', gitUrl, root], undefined, env)

    const holders = await execGit(gitBin, ['for-each-ref', '--count=1', '--contains', sha, 'refs/remotes', 'refs/tags'], {
      cwd: root,
      // Without this Git would fetch a commit it lacks, from wherever the host finds it.
      env: { ...env, GIT_NO_LAZY_FETCH: '1' },
      timeoutMs: GIT_TIMEOUT_MS
    })

    if (holders.code !== 0 || !holders.stdout.trim()) {
      throw new Error(`Commit ${sha.slice(0, 12)} is not on any branch of ${gitUrl}.`)
    }

    if (subdir) {
      await runGitOrThrow(gitBin, ['config', 'core.sparseCheckout', 'true'], root, env)
      await fsp.mkdir(path.join(root, '.git', 'info'), { recursive: true })
      await fsp.writeFile(path.join(root, '.git', 'info', 'sparse-checkout'), sparseCheckoutPattern(subdir), 'utf8')
    }

    await runGitOrThrow(gitBin, ['checkout', '--detach', sha], root, env)

    return root
  } catch (error) {
    await fsp.rm(root, { recursive: true, force: true }).catch(() => undefined)
    throw error
  }
}

async function follow(gitBin: null | string, appRoot: string, request: FollowRequest): Promise<FollowResult> {
  const sha = request.sha.trim().toLowerCase()
  const target = path.join(appRoot, checkedDesktopFolderName(request.package))
  const before = COMMIT_SHA.test(sha) ? await followedMarker(target, request) : null

  if (!before) {
    return { status: 'skipped' }
  }

  if (before.sha?.toLowerCase() === sha) {
    if (before.follows === undefined) {
      await writeDesktopHalfMarker(target, { ...before, follows: request.follower })
    }

    return { status: 'current' }
  }

  if (!gitBin) {
    throw new Error('git is not available')
  }

  const { gitUrl, subdir } = resolvePluginGitUrl(request.source)
  const clone = await cloneOwnCommit(gitBin, gitUrl, subdir, sha)

  try {
    const packageDir = await resolvePluginRoot(clone, subdir)
    const { agentName, desktopSourceSubdir } = await detectPluginComponents(packageDir)

    if (!desktopSourceSubdir) {
      throw new Error('This version has no page for the app.')
    }

    if (agentName && agentName !== request.package) {
      throw new Error(`This version is named ${agentName}.`)
    }

    return await withDesktopPluginsRoot<FollowResult>(appRoot, async () => {
      // The download took a while: the page may have been removed or reinstalled meanwhile.
      const now = await followedMarker(target, request)

      if (!now || now.sha !== before.sha) {
        return { status: 'skipped' }
      }

      const { version: _old, ...kept } = now
      const version = await packageVersion(packageDir)

      await publishDesktopTree(
        { dir: path.join(packageDir, desktopSourceSubdir), plainWithin: clone },
        target,
        async staged =>
          writeDesktopHalfMarker(staged, {
            ...kept,
            ...version,
            sha,
            follows: request.follower,
            sourceMtimeMs: (await fsp.stat(path.join(staged, 'plugin.js'))).mtimeMs
          }),
        desktopSourceSubdir === '.' ? rootLayoutFilter : undefined
      )

      return { status: 'updated' }
    })
  } finally {
    await fsp.rm(clone, { recursive: true, force: true }).catch(() => undefined)
  }
}

/** The one line of a failure worth reading: Git's own reason, without its progress lines and temporary paths. */
function reason(error: unknown): string {
  const text = error instanceof Error ? error.message : String(error)

  return /^(?:fatal|error): (.+)$/m.exec(text)?.[1] ?? text
}

const running = new Map<string, Promise<FollowResult>>()

/** Move this app's copy of `request.package` to `request.sha` if it follows `request.follower`. Several windows
 *  ask at once: they share one download. */
export function followRemoteHalf(
  gitBin: null | string,
  appRoot: string,
  request: FollowRequest
): Promise<FollowResult> {
  const key = JSON.stringify([appRoot, request.package, request.sha, request.follower])

  const run =
    running.get(key) ??
    follow(gitBin, appRoot, request)
      .catch((error): FollowResult => ({
        status: 'failed',
        error: reason(error)
      }))
      .finally(() => running.delete(key))

  running.set(key, run)

  return run
}
