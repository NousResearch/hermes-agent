// Caps vitest's worker pool by the machine-wide slot pool in scripts/worker_slots.py.
//
// Vitest sizes its pool to the whole machine (availableParallelism() - 1 in run mode). That is right
// for CI, where one run has the runner to itself, and wrong on a workstation where several sessions
// and worktrees start vitest at once: the sum of their workers exhausts RAM and drives the disk
// into swap. Every vitest config awaits workerSlotLimit() for `test.maxWorkers`, so each run takes
// slots from one pool shared by every checkout before its workers start.
//
// No pool, and vitest's own sizing unchanged, when:
//   * CI is set (any value but "", "0", "false"): CI keeps the whole runner and pays no extra process;
//   * VITEST_MAX_WORKERS or a --maxWorkers flag is set: the caller already chose, and vitest applies
//     both over the config;
//   * vitest is watching (an interactive `vitest` without `run`): it uses half the machine and would
//     hold its slots for the whole session;
//   * on Windows (no flock), or python3 cannot run the helper (one warning, then vitest's default).
import { spawn } from 'node:child_process'
import { availableParallelism } from 'node:os'
import { fileURLToPath } from 'node:url'

const HELPER = fileURLToPath(new URL('./worker_slots.py', import.meta.url))
const HINT = 'Run with VITEST_MAX_WORKERS=<n> to skip the pool.'

// Vite bundles and re-imports a config each time it loads one, so module state does not survive a
// second load in the same process; the process global does, and a run holds one set of slots.
const MEMO = Symbol.for('hermes.vitestWorkerSlots')

const isSet = value => Boolean(value) && !['0', 'false'].includes(String(value).trim().toLowerCase())

// Vitest reads its subcommand from the first argument only; a later `run` or `watch` is a filter.
function watching(argv, interactive) {
  if (argv[0] === 'watch' || argv[0] === 'dev') return true
  if (argv.some(arg => arg === '--watch' || arg === '-w' || arg === '--watch=true')) return true
  if (argv[0] === 'run' || argv.some(arg => ['--run', '--watch=false', '--no-watch'].includes(arg))) return false
  return interactive
}

function skipReason({ env, platform, argv, interactive }) {
  if (isSet(env.CI)) return 'CI'
  if (env.VITEST_MAX_WORKERS) return 'VITEST_MAX_WORKERS'
  if (argv.some(arg => /^--max-?workers(=|$)/i.test(arg))) return '--maxWorkers'
  if (watching(argv, interactive)) return 'watch'
  if (platform === 'win32') return 'win32'
  return undefined
}

/**
 * Take this run's slots and return how many workers it may start, or undefined to keep vitest's
 * own sizing. The slots stay held until this process exits.
 *
 * @param {{env?: NodeJS.ProcessEnv, platform?: NodeJS.Platform, argv?: string[],
 *   interactive?: boolean, python?: string, args?: string[]}} [options]
 *   tests only: `args` are extra helper arguments (`--pool-dir`, `--size`)
 * @returns {Promise<number | undefined>}
 */
export function workerSlotLimit(options = {}) {
  const context = {
    env: options.env ?? process.env,
    platform: options.platform ?? process.platform,
    argv: options.argv ?? process.argv.slice(2),
    interactive: options.interactive ?? Boolean(process.stdin.isTTY)
  }
  if (skipReason(context)) return Promise.resolve(undefined)
  if (options.args) return holdSlots(options)
  globalThis[MEMO] ??= holdSlots(options)
  return globalThis[MEMO]
}

function holdSlots({ python = 'python3', args = [] }) {
  const max = String(Math.max(1, availableParallelism() - 1))
  return new Promise(resolve => {
    let child
    let settled = false
    const fallBack = reason => {
      if (settled) return
      settled = true
      console.warn(`vitest: worker-slot pool unavailable (${reason}); using vitest's default pool size`)
      child?.kill()
      resolve(undefined)
    }
    try {
      // -I: an activated environment's PYTHONPATH/PYTHONHOME must not reach the system python3.
      const argv = ['-I', HELPER, 'hold', '--max', max, '--label', process.cwd(), '--hint', HINT, ...args]
      child = spawn(python, argv, { stdio: ['pipe', 'pipe', 'inherit'] }) // NOSONAR -- python3 from PATH by design; -I isolates the env (above)
    } catch (error) {
      fallBack(String(error))
      return
    }
    child.on('error', error => fallBack(error.message))
    child.on('exit', (code, signal) => fallBack(`helper exited with ${signal ?? code}`))
    let out = ''
    child.stdout.setEncoding('utf8')
    child.stdout.on('data', chunk => {
      out += chunk
      if (!out.includes('\n')) return
      const slots = Number.parseInt(out, 10)
      if (!(slots > 0)) {
        fallBack(`helper printed ${JSON.stringify(out.trim())}`)
        return
      }
      // Keep the slots for the life of this process without keeping it alive: the helper holds
      // them until its stdin closes, which the kernel does when this process exits.
      settled = true
      child.removeAllListeners('exit')
      child.stdout.destroy()
      child.stdin.unref()
      child.unref()
      resolve(slots)
    })
  })
}
