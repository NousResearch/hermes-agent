import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { execFile } from 'node:child_process'
import { setTimeout } from 'node:timers/promises'
import { CANARY_TAG_RE } from '../../../scripts/msix-shared.mjs'

export function runCommand(command, args, options = {}) {
  return new Promise((resolve, reject) => {
    execFile(command, args, options, (error, stdout, stderr) => {
      if (error) {
        reject(
          Object.assign(new Error(
            `${command} ${args.join(' ')} failed: ${stderr?.trim() || stdout?.trim() || error.message}`,
            { cause: error }
          ), { code: error.code, stdout, stderr })
        )
        return
      }
      resolve({ stdout, stderr })
    })
  })
}

function inlineKeyLooksValid(value) {
  return value.includes('BEGIN PRIVATE KEY') && value.includes('END PRIVATE KEY')
}

// Only pre-connect failures are safe to retry on submit without risking duplicate uploads;
// mid-flight timeouts and dropped connections are retried only on wait/stapler once an id exists.
const SUBMIT_PRECONNECT_ERROR =
  /NSURLErrorDomain\s+Code=-(?:1003|1004|1006|1009)\b|\bHTTPClientError\.(?:connectTimeout|cannotConnectToHost|notConnectedToInternet|dnsLookupFailed|getConnectionFromPoolTimeout)\b/
const MIDFLIGHT_LOST_CONTACT =
  /NSURLErrorDomain\s+Code=-(?:1001|1005)\b|\bHTTPClientError\.(?:readTimeout|deadlineExceeded|remoteConnectionClosed|networkConnectionLost|timedOut)\b/
const SUBMIT_MAX_ATTEMPTS = 3
const CONTACT_DELAYS = [15000, 30000, 60000, 120000]
// Stapling starts after Apple has accepted the app. A runner that still cannot reach Apple's
// ticket service after this long is not worth holding for the rest of the notarization budget.
const STAPLE_CONTACT_WINDOW = 45 * 60 * 1000

function isSubmitPreconnectError(output) {
  return SUBMIT_PRECONNECT_ERROR.test(output)
}

function isLostContact(output) {
  return SUBMIT_PRECONNECT_ERROR.test(output) || MIDFLIGHT_LOST_CONTACT.test(output)
}

function contactDelay(attempt) {
  return CONTACT_DELAYS[Math.min(attempt, CONTACT_DELAYS.length - 1)]
}

function commandOutput(error) {
  return `${error.stdout ?? ''}\n${error.stderr ?? ''}\n${error.message}`
}

function resolveApiKeyPath(rawValue) {
  const value = String(rawValue || '').trim()
  if (!value) return { keyPath: '', cleanup: () => {} }

  if (fs.existsSync(value)) {
    return { keyPath: value, cleanup: () => {} }
  }

  if (!inlineKeyLooksValid(value)) {
    throw new Error('APPLE_API_KEY must be a file path or inline .p8 key content')
  }

  const tempPath = path.join(os.tmpdir(), `hermes-notary-${Date.now()}-${process.pid}.p8`)
  fs.writeFileSync(tempPath, value, 'utf8')
  return {
    keyPath: tempPath,
    cleanup: () => {
      try {
        fs.rmSync(tempPath, { force: true })
      } catch {
        // Best-effort cleanup.
      }
    }
  }
}

export function resolveNotaryAuth(env = process.env) {
  const profile = String(env.APPLE_NOTARY_PROFILE || '').trim()
  if (profile) {
    return { auth: ['--keychain-profile', profile], cleanup: () => {} }
  }
  const keyId = String(env.APPLE_API_KEY_ID || '').trim()
  const issuer = String(env.APPLE_API_ISSUER || '').trim()
  const rawApiKey = env.APPLE_API_KEY
  if (!rawApiKey || !keyId || !issuer) {
    return null
  }
  const key = resolveApiKeyPath(rawApiKey)
  return {
    auth: ['--key', key.keyPath, '--key-id', keyId, '--issuer', issuer],
    cleanup: key.cleanup
  }
}

export async function validateStapled(targetPath, {
  run = runCommand, sleep = setTimeout, log = console.log, now = () => performance.now(), deadline, label = 'notarize'
} = {}) {
  const validateDeadline = Math.min(deadline ?? now() + STAPLE_CONTACT_WINDOW, now() + STAPLE_CONTACT_WINDOW)
  let contactRetries = 0
  for (let attempt = 1; ; attempt++) {
    try {
      log(`[${label}] validating stapled ticket (attempt ${attempt})`)
      await run('xcrun', ['stapler', 'validate', targetPath], { timeout: 120000 })
      return
    } catch (error) {
      const output = commandOutput(error)
      if (!isLostContact(output)) throw error
      const delay = contactDelay(contactRetries++)
      if (now() + delay >= validateDeadline) throw error
      log(`[${label}] lost contact with Apple while validating ${targetPath}. Retrying in ${delay / 1000}s.`)
      await sleep(delay)
    }
  }
}

export const DEFAULT_WAIT_BUDGET_MS = 4 * 60 * 60 * 1000
// The CI Build and package step allows 330 minutes and starts electron-builder in its own process about two minutes
// in. performance.now() counts from that process's start, so packing and signing spend this budget too.
export const COMBINED_NOTARY_BUDGET_MS = 300 * 60 * 1000
export const DMG_VERIFY_RESERVE_MS = 15 * 60 * 1000

export function remainingNotaryBudgetMs({
  now = () => performance.now(),
  totalBudgetMs = COMBINED_NOTARY_BUDGET_MS,
  reserveMs = DMG_VERIFY_RESERVE_MS
} = {}) {
  return Math.max(0, totalBudgetMs - now() - reserveMs)
}

async function submitArchive(submitPath, auth, { run, sleep, log, now, deadline, label }) {
  log(`[${label}] submitting ${submitPath}.`)
  let submitResult
  let submitError
  for (let attempt = 0; ; attempt++) {
    const remaining = Math.ceil(deadline - now())
    if (remaining <= 0) {
      throw new Error(`Notarization ${submitPath} exceeded the wait budget`, { cause: submitError })
    }
    try {
      submitResult = await run(
        'xcrun',
        ['notarytool', 'submit', submitPath, ...auth, '--output-format', 'json'],
        { timeout: remaining }
      )
      submitError = undefined
      break
    } catch (error) {
      submitError = error
      const output = commandOutput(error)
      if (!isSubmitPreconnectError(output) || attempt + 1 >= SUBMIT_MAX_ATTEMPTS) {
        throw error
      }
      const delay = contactDelay(attempt)
      if (now() + delay >= deadline) {
        throw error
      }
      log(`[${label}] lost contact with Apple before upload (${submitPath}, attempt ${attempt + 1}/${SUBMIT_MAX_ATTEMPTS}). Retrying submit in ${delay / 1000}s.`)
      await sleep(delay)
    }
  }

  let submitted
  try {
    submitted = JSON.parse(submitResult.stdout)
  } catch {
    throw new Error(`Invalid notarytool submit response: ${submitResult.stdout}`)
  }
  const id = typeof submitted?.id === 'string' ? submitted.id.trim() : ''
  if (!id) {
    throw new Error(`Incomplete notarytool submit response: ${submitResult.stdout}`)
  }
  return id
}

async function waitForSubmission(submissionId, auth, { run, sleep, log, now, deadline, label }) {
  log(`[${label}] waiting for Apple's decision on submission ${submissionId}.`)
  let result
  let waitError
  for (let attempt = 0; ; attempt++) {
    const remaining = Math.ceil(deadline - now())
    if (remaining <= 0) {
      throw new Error(`Notarization ${submissionId} exceeded the wait budget`, { cause: waitError })
    }
    try {
      result = await run(
        'xcrun',
        ['notarytool', 'wait', submissionId, ...auth, '--timeout', `${Math.ceil(remaining / 1000)}s`, '--output-format', 'json'],
        { timeout: remaining + 60000 }
      )
      waitError = undefined
      break
    } catch (error) {
      // A rejected submission can still return a JSON result and a log ID.
      result = error
      waitError = error
      const output = commandOutput(error)
      if (!isLostContact(output)) break
      const delay = contactDelay(attempt)
      if (now() + delay >= deadline) break
      log(`[${label}] lost contact with Apple while waiting for ${submissionId}. Resuming wait in ${delay / 1000}s.`)
      await sleep(delay)
    }
  }

  let submission
  try {
    submission = JSON.parse(result.stdout)
  } catch {
    throw waitError ?? new Error(`Invalid notarytool response: ${result.stdout}`)
  }
  const { id, status } = submission ?? {}
  if (typeof id !== 'string' || !id || typeof status !== 'string') {
    throw waitError ?? new Error(`Incomplete notarytool response: ${result.stdout}`)
  }
  if (id !== submissionId) {
    throw new Error(`notarytool returned submission ${id} while waiting for ${submissionId}`)
  }
  log(`[${label}] submission ${id}: ${status}`)
  if (waitError || status !== 'Accepted') {
    let diagnostics
    try {
      const logResult = await run('xcrun', ['notarytool', 'log', id, ...auth], { timeout: 120000 })
      diagnostics = logResult.stdout
    } catch (error) {
      diagnostics = `Could not retrieve Apple's diagnostic log: ${error.message}`
    }
    throw new Error(`Notarization ${id}: ${status}\n${diagnostics}`, { cause: waitError })
  }
}

export async function stapleTicket(staplePath, submissionId, { run, sleep, log, now, deadline, label }) {
  // Accepted tickets can take time to reach Apple's CloudKit lookup service.
  const ticketRetryLimit = 5
  const stapleDeadline = Math.min(deadline, now() + STAPLE_CONTACT_WINDOW)
  let ticketRetries = 0
  let contactRetries = 0
  for (let attempt = 1; ; attempt++) {
    try {
      log(`[${label}] stapling attempt ${attempt}`)
      await run('xcrun', ['stapler', 'staple', '-v', staplePath], { timeout: 120000 })
      log(`[${label}] ticket stapled for submission ${submissionId}`)
      return
    } catch (error) {
      const output = commandOutput(error)
      if (error.code === 65 && /CloudKit query[^\n]*Record not found/i.test(output)) {
        if (ticketRetries === ticketRetryLimit) throw error
        const delay = contactDelay(ticketRetries++)
        log(`[${label}] accepted ticket not available. Retrying in ${delay / 1000}s.`)
        await sleep(delay)
        continue
      }
      if (!isLostContact(output)) throw error
      const delay = contactDelay(contactRetries++)
      if (now() + delay >= stapleDeadline) throw error
      log(`[${label}] lost contact with Apple while stapling ${submissionId}. Retrying in ${delay / 1000}s.`)
      await sleep(delay)
    }
  }
}

export async function submitAndStaple(submitPath, staplePath, auth, {
  run = runCommand,
  sleep = setTimeout,
  log = console.log,
  now = () => performance.now(),
  label = 'notarize',
  waitBudgetMs = DEFAULT_WAIT_BUDGET_MS
} = {}) {
  const deadline = now() + waitBudgetMs
  const id = await submitArchive(submitPath, auth, { run, sleep, log, now, deadline, label })
  await waitForSubmission(id, auth, { run, sleep, log, now, deadline, label })
  await stapleTicket(staplePath, id, { run, sleep, log, now, deadline, label })
  return { id, deadline }
}

const deferredAppNotarizations = new Map()

export function isSinglePassNotarize(env = process.env, targets = []) {
  const tag = String(env.HERMES_PAYLOAD_TAG || '').trim()
  if (!CANARY_TAG_RE.test(tag)) return false
  if (String(env._HERMES_CHANNEL_REQUEST_JSON || '').trim()) {
    return false
  }
  return Array.isArray(targets) && targets.some(target => target?.name === 'dmg')
}

export function registerDeferredAppNotarization(outDir, appPath, { cancellationToken, dmgTarget } = {}) {
  const key = path.resolve(outDir)
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  // Prevent unhandledRejection if DMG notarization fails before a zip target awaits the gate.
  promise.catch(() => {})
  const gate = { appPath, promise, resolve, reject, claimed: false, settled: false }
  const failGate = error => {
    if (gate.settled) return
    gate.settled = true
    gate.reject(error)
  }
  if (typeof cancellationToken?.onCancel === 'function') {
    cancellationToken.onCancel(() => {
      failGate(new Error(`Build cancelled before single-pass DMG notarization stapled ${appPath}`))
    })
  }
  // AsyncTaskManager.awaitTasks() waits for every queued task (including zip.finishBuild())
  // before checking errors and does not cancel cancellationToken on a task failure. Guard
  // dmgTarget.build() so a pre-artifactBuildCompleted error or early return settles the gate
  // immediately instead of deadlocking the waiting zip target.
  if (typeof dmgTarget?.build === 'function') {
    const originalBuild = dmgTarget.build
    dmgTarget.build = async function guardedDmgBuild(...args) {
      try {
        const result = await originalBuild.apply(this, args)
        if (!gate.settled) {
          const error = new Error(`DMG target finished without stapling ${appPath}`)
          failGate(error)
          throw error
        }
        return result
      } catch (error) {
        failGate(error)
        throw error
      } finally {
        if (dmgTarget.build === guardedDmgBuild) {
          dmgTarget.build = originalBuild
        }
      }
    }
  }
  deferredAppNotarizations.set(key, gate)
  return gate
}

export function waitForDeferredAppNotarization(outDir) {
  const gate = deferredAppNotarizations.get(path.resolve(outDir))
  return gate ? gate.promise : null
}

export function takeDeferredAppNotarization(outDir) {
  const key = path.resolve(outDir)
  const gate = deferredAppNotarizations.get(key)
  if (!gate || gate.claimed) return null
  gate.claimed = true
  return {
    appPath: gate.appPath,
    resolve() {
      if (gate.settled) return
      gate.settled = true
      deferredAppNotarizations.delete(key)
      gate.resolve()
    },
    reject(error) {
      if (gate.settled) return
      gate.settled = true
      gate.reject(error)
    }
  }
}

export function clearDeferredAppNotarizations() {
  deferredAppNotarizations.clear()
}

export default async function notarize(context, {
  run = runCommand, env = process.env, sleep = setTimeout, log = console.log, now = () => performance.now()
} = {}) {
  const { electronPlatformName, appOutDir, outDir, targets, packager } = context
  if (electronPlatformName !== 'darwin') return

  // Skip when code signing is disabled — stapler has nothing valid to staple
  // and will fail with CloudKit "Record not found" (error 65). This happens on
  // ad-hoc-signed local builds (CSC_IDENTITY_AUTO_DISCOVERY=false, no explicit
  // identity) where BWS still re-injects APPLE_* vars, so the creds-present
  // guard below is bypassed. Mirrors _force_adhoc_macos_signing in main.py.
  const autoDiscoveryOff =
    String(process.env.CSC_IDENTITY_AUTO_DISCOVERY || '').toLowerCase() === 'false'
  const hasExplicitIdentity = Boolean(
    process.env.CSC_LINK || process.env.CSC_NAME || process.env.APPLE_SIGNING_IDENTITY
  )
  if (autoDiscoveryOff && !hasExplicitIdentity) {
    console.log(
      'Skipping notarization: code signing disabled (CSC_IDENTITY_AUTO_DISCOVERY=false, no explicit identity)'
    )
    return
  }

  const appName = packager.appInfo.productFilename
  const appPath = path.join(appOutDir, `${appName}.app`)
  if (!fs.existsSync(appPath)) {
    throw new Error(`Cannot notarize missing app bundle: ${appPath}`)
  }

  const resolved = resolveNotaryAuth(env)
  if (!resolved) {
    log(
      'Skipping notarization: APPLE_API_KEY, APPLE_API_KEY_ID, and APPLE_API_ISSUER are not fully configured.'
    )
    return
  }
  const { auth, cleanup } = resolved

  if (isSinglePassNotarize(env, targets)) {
    try {
      const gateOutDir = outDir || path.dirname(appOutDir)
      const dmgTarget = targets.find(target => target?.name === 'dmg')
      registerDeferredAppNotarization(gateOutDir, appPath, {
        cancellationToken: packager?.info?.cancellationToken,
        dmgTarget
      })
      log(`[notarize] deferring app notarization for canary single-pass DMG submission: ${appPath}`)
    } finally {
      cleanup()
    }
    return
  }

  const zipPath = path.join(appOutDir, `${appName}.zip`)
  try {
    await run('ditto', ['-c', '-k', '--sequesterRsrc', '--keepParent', appPath, zipPath])
    await submitAndStaple(zipPath, appPath, auth, { run, sleep, log, now })
  } finally {
    try {
      fs.rmSync(zipPath, { force: true })
    } catch {
      // Best-effort cleanup.
    }
    cleanup()
  }
}
