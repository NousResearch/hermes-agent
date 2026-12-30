// Background object download for git-checkout installs.
//
// Applying a checkout update has to run after the app quits (the running app,
// backend and venv lock the tree on Windows), and used to download the whole
// release inside that window. Git objects lock nothing: they are fetched here
// while the app runs, and the update then finds them in place.
//
// Writes only `.git` objects and PREFETCH_REF. Never HEAD, the index, the
// worktree, a tracking ref, the update marker or the update lock. Git is run
// directly, not through the install's Python: a Python child would hold the
// venv open against a `hermes update` started from a terminal.

import { spawn } from 'node:child_process'
import * as os from 'node:os'

import { killHandoffTree } from '../updater-process'
import { hiddenWindowsChildOptions } from '../windows-child-options'

import { sourceUpdateEnvironment } from './checkout-source'

import type { UpdaterStatusWire } from './index'

/** Keeps the prefetched commits reachable, so a later fetch negotiates from them and gc keeps them. */
export const PREFETCH_REF = 'refs/hermes/update-prefetch'

const PREFETCH_TIMEOUT_MS = 30 * 60 * 1000

export interface CheckoutPrefetchDeps {
  /** The user's background-update setting (`backgroundPrestage` in updates.json). */
  isEnabled: () => boolean
  resolveGitBinary: () => Promise<string | null>
  environment: (root: string) => Promise<NodeJS.ProcessEnv>
  log: (message: string) => void
}

type PrefetchChild = ReturnType<typeof spawn>

export class CheckoutPrefetch {
  private child: PrefetchChild | null = null
  private inFlight: Promise<void> | null = null
  private cancelled = false
  /** The last target tried, done or failed: one attempt per release, not one per check. */
  private attempted: string | null = null

  constructor(private readonly deps: CheckoutPrefetchDeps) {}

  /** Start downloading what `status` offers, unless it is already here, in flight or turned off. */
  observe(root: string, status: UpdaterStatusWire): void {
    const target = status.targetSha

    if (
      this.inFlight ||
      this.cancelled ||
      !status.updateAvailable ||
      status.error ||
      !target ||
      !/^[0-9a-f]{40}$/i.test(target) ||
      target === this.attempted ||
      !this.deps.isEnabled()
    ) {
      return
    }

    this.attempted = target
    this.inFlight = this.run(root, target)
      .catch((error: unknown) => {
        const message = error instanceof Error ? error.message : String(error)
        this.deps.log(`[updates] background download stopped (the update downloads the rest itself): ${message}`)
      })
      .finally(() => {
        this.inFlight = null
      })
  }

  /** Stop before an update takes over; resolves once no git of ours is running. */
  async cancel(): Promise<void> {
    this.cancelled = true

    if (this.child) {
      await killHandoffTree(this.child)
    }

    await this.inFlight
  }

  /** The update did not take over: later checks may download again. */
  resume(): void {
    this.cancelled = false
    this.attempted = null
  }

  /** Visible for tests. */
  waitForIdle(): Promise<void> {
    return this.inFlight ?? Promise.resolve()
  }

  private async run(root: string, target: string): Promise<void> {
    const git = await this.deps.resolveGitBinary()

    if (!git) {
      // Nothing was tried: a later check may find a git installed since.
      this.attempted = null

      return
    }

    const env = await this.deps.environment(root)
    this.deps.log(`[updates] downloading ${target.slice(0, 10)} in the background`)
    await this.git(git, root, env, [
      'fetch',
      '--quiet',
      '--no-tags',
      '--no-write-fetch-head',
      'origin',
      `+${target}:${PREFETCH_REF}`
    ])

    // The installer's blobless clone gets only commits and trees from that
    // fetch. A diff against the installed tree reads exactly the changed files,
    // and git downloads the missing ones together. In a full clone it is local.
    await this.git(git, root, env, ['diff', '--binary', '--no-ext-diff', '--no-textconv', 'HEAD', target])
    this.deps.log(`[updates] ${target.slice(0, 10)} is downloaded; updating installs it without downloading again`)
  }

  private git(git: string, root: string, env: NodeJS.ProcessEnv, args: string[]): Promise<void> {
    if (this.cancelled) {
      return Promise.reject(new Error('an update is starting'))
    }

    return new Promise((resolve, reject) => {
      const child = spawn(
        git,
        ['-c', 'gc.auto=0', '-c', 'maintenance.auto=false', ...args],
        hiddenWindowsChildOptions({
          cwd: root,
          env: { ...env, GCM_INTERACTIVE: 'never', GIT_OPTIONAL_LOCKS: '0', GIT_TERMINAL_PROMPT: '0' },
          // Its own process group on POSIX, so cancel() also ends git's transport helpers.
          detached: process.platform !== 'win32',
          stdio: 'ignore' as const
        })
      )

      const timer = setTimeout(() => void killHandoffTree(child), PREFETCH_TIMEOUT_MS)
      this.child = child

      if (child.pid) {
        try {
          os.setPriority(child.pid, os.constants.priority.PRIORITY_BELOW_NORMAL)
        } catch {
          // It already exited, or the OS refused: normal priority is fine.
        }
      }

      const settle = (error?: Error): void => {
        clearTimeout(timer)
        this.child = null
        error ? reject(error) : resolve()
      }

      child.once('error', settle)
      child.once('close', code =>
        settle(code === 0 ? undefined : new Error(this.cancelled ? 'an update is starting' : `git ${args[0]} exited ${code}`))
      )
    })
  }
}

let shared: CheckoutPrefetch | null = null

/** One per process: every check builds a new strategy, and apply() must stop a download an earlier one started. */
export function sharedCheckoutPrefetch(
  shell: Omit<CheckoutPrefetchDeps, 'environment'> & { hermesHome: string }
): CheckoutPrefetch {
  shared ??= new CheckoutPrefetch({
    ...shell,
    environment: root => sourceUpdateEnvironment(root, shell.hermesHome)
  })

  return shared
}
