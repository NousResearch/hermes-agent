// A transient network or service fault: a fresh request usually succeeds where this one failed.
// The patterns live in transient-failures.json so tests/install/e2e-assets/leg_retry.py judges an
// install/update E2E leg by the same definition the desktop build uses to retry its downloads.
import fs from 'node:fs'

/** @type {{ patterns: string[] }} */
const definition = JSON.parse(fs.readFileSync(new URL('./transient-failures.json', import.meta.url), 'utf8'))
const PATTERNS = definition.patterns.map(pattern => new RegExp(pattern, 'i'))

/**
 * An object's message, stack and code, with those of its cause chain and an AggregateError's
 * members; each object is read once, so a chain that loops back cannot recurse forever.
 * @param {unknown} failure
 * @param {Set<unknown>} [seen]
 * @returns {string}
 */
function failureText(failure, seen = new Set()) {
  if (failure === null || typeof failure !== 'object') return String(failure)
  if (seen.has(failure)) return ''
  seen.add(failure)
  const error = /** @type {Error & { code?: unknown }} */ (failure)
  const parts = [error.message ?? '', error.stack ?? '', typeof error.code === 'string' ? error.code : '']
  const nested = failure instanceof AggregateError ? [...failure.errors] : []
  if (failure.cause !== undefined) nested.push(failure.cause)
  for (const inner of nested) parts.push(failureText(inner, seen))
  return parts.join('\n')
}

/**
 * The first line of a failure (an Error with its cause chain, or log text) that names a transient
 * fault, or null when nothing in it does.
 * @param {unknown} failure
 * @returns {string | null}
 */
export function transientSignature(failure) {
  for (const line of failureText(failure).split(/\r?\n/)) {
    if (PATTERNS.some(pattern => pattern.test(line))) return line.trim()
  }
  return null
}

/**
 * Run an idempotent network operation again after a transient failure; any other failure, or the
 * last attempt's, is thrown as it is.
 * @template T
 * @param {() => Promise<T>} operation
 * @param {{ label: string, attempts?: number, delaysMs?: number[], wait?: (ms: number) => Promise<void>, log?: (message: string) => void }} options
 * @returns {Promise<T>}
 */
export async function retryTransient(operation, {
  label,
  attempts = 3,
  delaysMs = [5_000, 15_000],
  wait = ms => new Promise(resolve => setTimeout(resolve, ms)),
  log = message => console.warn(message),
}) {
  for (let attempt = 1; ; attempt += 1) {
    try {
      return await operation()
    } catch (error) {
      const signature = transientSignature(error)
      if (signature === null || attempt >= attempts) throw error
      const delay = delaysMs[Math.min(attempt - 1, delaysMs.length - 1)] ?? 0
      log(`${label}: transient failure (${signature}); retrying in ${delay / 1000}s (attempt ${attempt + 1} of ${attempts})`)
      await wait(delay)
    }
  }
}
