import { spawn } from 'node:child_process'
import { once } from 'node:events'

import { gitWorker } from './no-console-git'

export interface RunnableBinaryOptions {
  /** Ordered candidate absolute paths, highest preference first. */
  candidates: string[]
  fileExists: (filePath: string) => boolean
  /** Probe: does this candidate actually execute (`<binary> --version`)? */
  binaryRuns: (filePath: string) => Promise<boolean>
}

/**
 * Pick the first candidate that both exists on disk and runs, falling back to
 * the first that merely exists, then to null.
 *
 * A file can exist and still be unlaunchable: on macOS an Intel-only binary
 * ahead on PATH (Homebrew under Rosetta gone after an OS update) fails at
 * spawn time with errno -86 (EBADARCH, "Bad CPU type in executable"), which
 * callers then misreport as a network/update-server problem because the
 * failure only surfaces when the child is spawned. Existence-only selection
 * (`candidates.find(fileExists)`, first PATH hit) commits to the broken
 * candidate by construction and never looks at the working one right after it.
 *
 * The existence-only fallback keeps behaviour unchanged where the probe itself
 * cannot run (locked-down execution policy, AV interposing on spawn) rather
 * than skipping a binary that would have worked.
 *
 * Resolution order (first match wins):
 *   1. a candidate that exists and runs
 *   2. a candidate that merely exists
 *   3. null — caller falls back to its own PATH/bare-name resolution
 */
export async function selectRunnableBinary(opts: RunnableBinaryOptions): Promise<string | null> {
  const existing = opts.candidates.filter(opts.fileExists)

  for (const candidate of existing) {
    if (await opts.binaryRuns(candidate)) {
      return candidate
    }
  }

  return existing[0] ?? null
}

// Keep the existing five-second budget without holding Electron's event loop.
export async function binaryRuns(candidate: string): Promise<boolean> {
  try {
    const background = gitWorker()
    if (background) {
      return await background.run('binaryRuns', candidate)
    }

    const child = spawn(candidate, ['--version'], { stdio: 'ignore', timeout: 5000, windowsHide: true })
    const [code] = await once(child, 'close')

    return code === 0 && !child.killed
  } catch {
    return false
  }
}

// Multiple windows can ask for the same binary while the first probe is
// pending: share that work. A found binary is kept while `stillThere` says so;
// a miss (or a bare-name fallback that names no file) is looked up again, so a
// Git installed or unpacked later is picked up.
export function cachedBinaryResolver(
  resolve: () => Promise<string | null>,
  stillThere: (binary: string) => boolean = () => true
): () => Promise<string | null> {
  let found: string | null = null
  let pending: Promise<string | null> | undefined

  return () => {
    if (found && stillThere(found)) {
      return Promise.resolve(found)
    }

    pending ??= resolve()
      .then(selected => (found = selected))
      .finally(() => {
        pending = undefined
      })

    return pending
  }
}
