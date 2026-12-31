import { spawnSync } from 'node:child_process'
import { appendFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'

const CONTENTS = new Set(['lock', 'built'])

// Composite actions cannot register a post step. Called after actions/cache,
// this action's post runs first, pruning the cache just before it is saved.
export function run(env, execute = spawnSync) {
  if (!env.STATE_python) {
    const contents = env.INPUT_CONTENTS || 'lock'
    if (!CONTENTS.has(contents)) throw new Error(`invalid contents: ${contents}`)
    // The runner keeps hyphens when it maps an input to INPUT_<NAME>.
    for (const [key, value] of Object.entries({ python: env.INPUT_PYTHON, cache: env.INPUT_CACHE, lockSource: env['INPUT_LOCK-SOURCE'], contents })) {
      if (!value || /[\r\n\0]/.test(value)) throw new Error(`invalid ${key}`)
      appendFileSync(env.GITHUB_STATE, `${key}=${value}\n`, 'utf8')
    }
    return
  }
  // Exact-to-lock pruning keeps every wheel the project's uv.lock resolves —
  // including downloaded ones. `--ci` pruning discarded downloaded wheels so
  // the saved snapshot warmed almost nothing; bundling later ships this same
  // cache only after its own exact-lock gate, so exactness is the shared
  // contract, and sediment for superseded pins never accumulates.
  //
  // A `built` cache (its own key namespace, never bundled) wants what `--ci`
  // keeps: the wheels built from source. On Windows ARM64 restoring the
  // downloaded wheels took ~45 s, fetching them from PyPI ~5 s. The lock-exact
  // pass after it still drops built wheels of superseded pins.
  const commands = [['-m', 'pm.build_env', '--exact-lock', '--cache', env.STATE_cache, '--lock-source', env.STATE_lockSource]]
  if (env.STATE_contents === 'built') commands.unshift(['-m', 'pm.build_env', '--prune-cache', '--ci', '--cache', env.STATE_cache])
  for (const args of commands) {
    const result = execute(env.STATE_python, args, { env, stdio: 'inherit' })
    if (result.error) throw result.error
    if (result.status !== 0) throw new Error(`PM cache prune failed: ${result.status}`)
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  run(process.env)
}
