// Windows packaged-app acceptance helpers. Release Python owns descriptor XML;
// msix-shared supplies the expected publisher and content types. --msix-shared
// selects the checkout whose release module and native facts are under test.
//
// CLI (space-separated flag pairs — `node script.mjs -- --flag value` also
// works; see the repo AGENTS note on Node eating `--` args):
//   node windows-bundled-helpers.mjs pin --manifest-url <url> --arch <x64|arm64> --out <file>
//   node windows-bundled-helpers.mjs pin-old --arch <x64|arm64> --out <file>   (row: $BUNDLE_BASELINE_ROW)
//   node windows-bundled-helpers.mjs await-manifest --manifest-url <url> --arch <x64|arm64>
//        --old <pinned old row> --check <job name> --deadline <unix s> --out <file>
//        (waits while that job is queued or running, until the deadline: the leg's job clock)
//   node windows-bundled-helpers.mjs download --manifest <pinned.json> --slot <old|new> --out <file>
//   node windows-bundled-helpers.mjs descriptor --feed <dir> --base-url <url>
//        --identity <name> --publisher <subject> --version <4-part>
//        (--bundle <feed filename> | --artifact-url <https url>)
//        [--descriptor-filename update.appinstaller] [--msix-shared <path>]
//   node windows-bundled-helpers.mjs serve --feed <dir> --port-file <path>

import fs from 'node:fs'
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import path from 'node:path'
import http from 'node:http'
import { pathToFileURL, fileURLToPath } from 'node:url'

import { artifactUrl, validateBundleInputs, validateSide } from './bundle-manifest.cjs'
import { describeError, downloadArtifact } from './bundle-inputs.mjs'

/**
 * Admit the pinned transition manifest without downloading either package. App Installer then
 * fetches only the architecture's package out of the remote bundle (as it does for users), and
 * Windows enforces the bundle signature at install; the leg checks installed identity afterwards.
 */
export function validatePinnedManifest(text, { arch, expectedPublisher, manifestSha256, expectedCommit }) {
  if (manifestSha256 && createHash('sha256').update(text).digest('hex') !== manifestSha256) {
    throw new Error('Transition manifest SHA-256 mismatch')
  }
  const manifest = validateBundleInputs(JSON.parse(text), 'windows', arch)
  for (const side of ['old', 'new']) {
    if (manifest[side].publisher !== expectedPublisher) {
      throw new Error(`${side}.publisher does not equal the production OUT_OF_STORE_PUBLISHER`)
    }
  }
  if (expectedCommit && manifest.new.commit !== expectedCommit) {
    throw new Error('Candidate commit must equal the tested workflow SHA')
  }
  return manifest
}

/**
 * Admit the published OLD row an early-started leg installs before its NEW exists. The row is the
 * baseline release's own candidate row (scripts/releases/stable.py windows-baseline).
 */
export function validateBaselineRow(text, { arch, expectedPublisher }) {
  const row = JSON.parse(text)
  validateSide(row, 'old', 'windows')
  if (row.platform !== 'windows' || row.arch !== arch) throw new Error('Baseline row platform or architecture mismatch')
  if (row.publisher !== expectedPublisher) throw new Error('old.publisher does not equal the production OUT_OF_STORE_PUBLISHER')
  return row
}

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical)
  if (!value || typeof value !== 'object') return value
  return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]))
}

/** The staged transition must upgrade from exactly the OLD this leg already installed. */
export function requireInstalledOld(manifest, installedOld) {
  if (JSON.stringify(canonical(manifest.old)) !== JSON.stringify(canonical(installedOld))) {
    throw new Error('Staged transition OLD differs from the OLD this leg installed')
  }
  return manifest
}

/**
 * Wait until the latest attempt of job `name` in this workflow run passed, reading its check run.
 * Polling the job (not the CDN URL it stages) keeps a cached 404 off a URL the job reads back.
 * A transient API error waits another poll; a concluded non-success fails at once (that job never
 * staged the manifest). While the job is queued, running or not started yet (the builds before it
 * still run), the wait goes on until `deadline` (epoch ms): the leg's own job clock less what the
 * leg needs after NEW, never a fixed guess at how long the builds take.
 */
export const NEW_NOT_READY = 'NEW packages not ready'

export async function awaitCheckRun({ name, repo, sha, runId, token, apiUrl = 'https://api.github.com',
  deadline, pollMs = 20_000, fetchImpl = fetch, now = Date.now,
  sleep = ms => new Promise(resolve => setTimeout(resolve, ms)) }) {
  if (!Number.isFinite(deadline)) throw new Error('awaitCheckRun needs a deadline')
  const url = `${apiUrl}/repos/${repo}/commits/${sha}/check-runs?check_name=${encodeURIComponent(name)}&filter=all&per_page=100`
  const mine = `/actions/runs/${runId}/`
  let state = 'not polled'
  for (let polls = 1; ; polls++) {
    try {
      const response = await fetchImpl(url, { signal: AbortSignal.timeout(30_000), headers: {
        Accept: 'application/vnd.github+json', Authorization: `Bearer ${token}`, 'X-GitHub-Api-Version': '2022-11-28' } })
      if (!response.ok) throw new Error(`check-runs returned HTTP ${response.status}`)
      const runs = ((await response.json()).check_runs || [])
        .filter(run => String(run.details_url || run.html_url || '').includes(mine))
      const latest = runs.sort((a, b) => b.id - a.id)[0]
      state = latest?.status || 'not started'
      if (latest?.status === 'completed') {
        if (latest.conclusion === 'success') return latest
        throw Object.assign(new Error(`${name} concluded ${latest.conclusion}; no NEW manifest will be staged`), { terminal: true })
      }
    } catch (error) {
      if (error.terminal) throw error
      console.error(`check-run poll ${polls} failed: ${error.message}; waiting`)
    }
    if (now() >= deadline) {
      // Not a test result: the leg never reached NEW. The annotation is what the
      // windows-packaged-wait job in stable-release.yml reads to block (as infra) instead of
      // letting the auto-waiver excuse this leg.
      const message = `${name} was still ${state} at this leg's deadline; NEW never reached the leg`
      console.log(`::error title=${NEW_NOT_READY}::${message}`)
      throw Object.assign(new Error(message), { notReady: true })
    }
    await sleep(pollMs)
  }
}

/** Fetch a small document with a short per-try timeout and bounded, backed-off retries. */
export async function fetchTextWithRetries(url, { tries = 5, timeoutMs = 30_000, delayMs = 2_000, fetchImpl = fetch } = {}) {
  const start = artifactUrl(url).href
  for (let attempt = 1; ; attempt++) {
    try {
      // Redirects are followed by hand so every hop passes artifactUrl's HTTPS check.
      let href = start
      let response
      for (let hop = 0; ; hop++) {
        response = await fetchImpl(href, { redirect: 'manual', signal: AbortSignal.timeout(timeoutMs) })
        const location = response.status >= 300 && response.status < 400 ? response.headers?.get('location') : null
        if (!location) break
        if (hop >= 5) throw Object.assign(new Error('Manifest download redirected too many times'), { terminal: true })
        try {
          href = artifactUrl(new URL(location, href).href).href
        } catch (error) {
          throw Object.assign(error, { terminal: true })
        }
      }
      if (response.ok) return await response.text()
      const retryable = response.status >= 500 || response.status === 429
      if (!retryable) throw Object.assign(new Error(`Manifest download returned HTTP ${response.status}`), { terminal: true })
      throw new Error(`Manifest download returned HTTP ${response.status}`)
    } catch (error) {
      if (error.terminal || attempt >= tries) throw error
      console.error(`manifest fetch attempt ${attempt} of ${tries} failed: ${error.message}; retrying`)
      await new Promise(resolve => setTimeout(resolve, delayMs * attempt))
    }
  }
}

/**
 * Resolve one `Range: bytes=` header against a file size. App Installer fetches packages through
 * Delivery Optimization, which refuses a server without byte ranges (0x80D05011,
 * DO_E_INSUFFICIENT_RANGE_SUPPORT). Returns null for "send the whole file" (no header, or a
 * multi-range list, which a server may ignore), `{ start, end }` for a slice, or `'unsatisfiable'`.
 */
export function byteRange(header, size) {
  const match = /^bytes=(\d*)-(\d*)$/.exec(String(header || '').trim())
  if (!match || (match[1] === '' && match[2] === '')) return header && !String(header).includes(',') ? 'unsatisfiable' : null
  let start, end
  if (match[1] === '') { start = Math.max(0, size - Number(match[2])); end = size - 1 }
  else { start = Number(match[1]); end = match[2] === '' ? size - 1 : Math.min(Number(match[2]), size - 1) }
  return start > end || start >= size ? 'unsatisfiable' : { start, end }
}

/** Load the production msix-shared module from an explicit path. */
export async function loadMsixShared(msixSharedPath) {
  const resolved = path.resolve(msixSharedPath)
  if (!fs.existsSync(resolved)) {
    throw new Error(`production msix-shared.mjs not found at ${resolved} — pass --msix-shared`)
  }
  return import(pathToFileURL(resolved).href)
}

// ── CLI ──────────────────────────────────────────────────────────────────────

function parseArgs(argv) {
  const out = {}
  for (let i = 0; i < argv.length; i += 2) {
    out[String(argv[i]).replace(/^--/, '')] = argv[i + 1]
  }
  return out
}

async function main() {
  const argv = process.argv[2] === '--' ? process.argv.slice(3) : process.argv.slice(2)
  const cmd = argv[0]
  const flags = parseArgs(argv.slice(1))
  const msixShared = flags['msix-shared'] ||
    path.resolve(fileURLToPath(new URL('../../../scripts/msix-shared.mjs', import.meta.url)))

  if (cmd === 'pin') {
    const shared = await loadMsixShared(msixShared)
    const text = await fetchTextWithRetries(flags['manifest-url'])
    if (text.length > 1024 * 1024) throw new Error('Bundle input manifest is too large')
    const manifest = validatePinnedManifest(text, {
      arch: flags.arch,
      expectedPublisher: shared.OUT_OF_STORE_PUBLISHER,
      manifestSha256: process.env.BUNDLE_MANIFEST_SHA256 || undefined,
      expectedCommit: process.env.GITHUB_ACTIONS === 'true' ? (process.env.HERMES_TESTED_COMMIT || process.env.GITHUB_SHA) : undefined,
    })
    fs.writeFileSync(flags.out, JSON.stringify(manifest, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' })
    console.log(JSON.stringify({ ok: true, path: flags.out }))
    return
  }

  if (cmd === 'pin-old') {
    const shared = await loadMsixShared(msixShared)
    const row = validateBaselineRow(process.env.BUNDLE_BASELINE_ROW || '', {
      arch: flags.arch, expectedPublisher: shared.OUT_OF_STORE_PUBLISHER })
    // OLD-only pin: `download --slot old` reads it for the local-feed fallback install.
    const pinned = { schema: 1, platform: 'windows', arch: flags.arch, old: row }
    fs.writeFileSync(flags.out, JSON.stringify(pinned, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' })
    console.log(JSON.stringify({ ok: true, path: flags.out }))
    return
  }

  if (cmd === 'await-manifest') {
    const shared = await loadMsixShared(msixShared)
    const env = process.env
    const started = Date.now()
    const deadline = Number(flags.deadline) * 1000
    if (!Number.isFinite(deadline) || deadline <= 0) throw new Error('--deadline must be a unix time in seconds')
    await awaitCheckRun({ name: flags.check, repo: env.GITHUB_REPOSITORY, sha: env.GITHUB_SHA, runId: env.GITHUB_RUN_ID,
      token: env.GH_TOKEN, apiUrl: env.GITHUB_API_URL || undefined, deadline })
    console.error(`${flags.check} passed after ${Math.round((Date.now() - started) / 1000)} s of waiting`)
    const text = await fetchTextWithRetries(flags['manifest-url'])
    if (text.length > 1024 * 1024) throw new Error('Bundle input manifest is too large')
    const manifest = validatePinnedManifest(text, {
      arch: flags.arch,
      expectedPublisher: shared.OUT_OF_STORE_PUBLISHER,
      expectedCommit: env.HERMES_TESTED_COMMIT || env.GITHUB_SHA,
    })
    requireInstalledOld(manifest, JSON.parse(fs.readFileSync(flags.old, 'utf8')).old)
    fs.writeFileSync(flags.out, JSON.stringify(manifest, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' })
    console.log(JSON.stringify({ ok: true, path: flags.out }))
    return
  }

  if (cmd === 'download') {
    // downloadArtifact verifies the pinned SHA-256 while streaming and retries transient cuts.
    const manifest = JSON.parse(fs.readFileSync(flags.manifest, 'utf8'))
    if (!['old', 'new'].includes(flags.slot)) throw new Error('--slot must be old or new')
    await downloadArtifact(manifest[flags.slot].artifact, path.resolve(flags.out))
    console.log(JSON.stringify({ ok: true, slot: flags.slot, path: path.resolve(flags.out) }))
    return
  }

  if (cmd === 'descriptor') {
    const feed = path.resolve(flags.feed)
    const outPath = flags.out || path.join(feed, 'update.appinstaller')
    const base = flags['base-url'].replace(/\/+$/, '')
    if (Boolean(flags.bundle) === Boolean(flags['artifact-url'])) throw new Error('pass exactly one of --bundle or --artifact-url')
    const artifact = flags['artifact-url'] ? artifactUrl(flags['artifact-url']).href : `${base}/${flags.bundle}`
    execFileSync(process.env.HERMES_PYTHON || 'python', [
      '-m', 'scripts.bundles.release_artifacts', 'appinstaller', '--root', feed, '--out', outPath,
      '--identity', flags.identity, '--publisher', flags.publisher, '--version', flags.version,
      '--self-uri', `${base}/${flags['descriptor-filename'] || 'update.appinstaller'}`,
      '--artifact-uri', artifact,
    ], { cwd: path.resolve(path.dirname(msixShared), '..'), stdio: 'inherit' })
    console.log(JSON.stringify({ ok: true, path: outPath }))
    return
  }

  if (cmd === 'serve') {
    const shared = await loadMsixShared(msixShared)
    const feed = path.resolve(flags.feed)
    fs.mkdirSync(feed, { recursive: true })
    const server = http.createServer((req, res) => {
      let urlPath
      try { urlPath = decodeURIComponent((req.url || '/').split('?')[0]) }
      catch { res.writeHead(400).end('bad path'); return }
      const rel = urlPath.replace(/^\/+/, '')
      const target = path.resolve(feed, rel)
      if (!target.startsWith(feed + path.sep) && target !== feed) {
        res.writeHead(403).end('forbidden')
        return
      }
      fs.stat(target, (err, stat) => {
        if (err || !stat.isFile()) {
          console.log(`[feed] 404 ${urlPath}`)
          res.writeHead(404).end('not found')
          return
        }
        const mime = shared.contentTypeFor(path.basename(target)) || 'application/octet-stream'
        const headers = { 'Content-Type': mime, 'Accept-Ranges': 'bytes', 'Cache-Control': 'no-store' }
        const range = byteRange(req.headers.range, stat.size)
        if (range === 'unsatisfiable') {
          res.writeHead(416, { ...headers, 'Content-Range': `bytes */${stat.size}` }).end()
          console.log(`[feed] 416 ${urlPath} (${req.headers.range})`)
          return
        }
        const { start, end } = range || { start: 0, end: stat.size - 1 }
        const status = range ? 206 : 200
        res.writeHead(status, { ...headers, 'Content-Length': end - start + 1,
          ...(range ? { 'Content-Range': `bytes ${start}-${end}/${stat.size}` } : {}) })
        if (req.method === 'HEAD' || stat.size === 0) { res.end(); return }
        const stream = fs.createReadStream(target, { start, end })
        stream.on('error', () => res.destroy())
        res.on('close', () => stream.destroy())
        stream.pipe(res)
        console.log(`[feed] ${status} ${urlPath} (${mime}${range ? ` bytes ${start}-${end}` : ''})`)
      })
    })
    server.listen(0, '127.0.0.1', () => {
      const url = `http://127.0.0.1:${server.address().port}`
      fs.writeFileSync(flags['port-file'], url)
      console.log(`[feed] serving ${feed} at ${url}`)
    })
    return
  }

  console.error('usage: pin | download | descriptor | serve (see file header)')
  process.exit(2)
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(err => {
    console.error(err && err.stack || String(err))
    if (err?.cause !== undefined) console.error(`cause chain: ${describeError(err)}`)
    process.exit(1)
  })
}
