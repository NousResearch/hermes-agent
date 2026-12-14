// windows-bundled-helpers — unit tests for the pure helpers of the
// Windows packaged-app E2E arm. Pure manifest validation plus real descriptor
// CLI calls through the release Python module; no Windows installation needed.
//
//   node --test tests/install/e2e-assets/windows-bundled-helpers.test.mjs
import { test } from 'node:test'
import { execFile } from 'node:child_process'
import http from 'node:http'
import { promisify } from 'node:util'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { createHash } from 'node:crypto'

import { OUT_OF_STORE_PUBLISHER } from '../../../scripts/msix-shared.mjs'
import { awaitCheckRun, byteRange, fetchTextWithRetries, requireInstalledOld, validateBaselineRow, validatePinnedManifest } from './windows-bundled-helpers.mjs'

test('native acceptance descriptor CLI uses explicit publisher and a stable subscription across upgrades', () => {
  const feed = fs.mkdtempSync(path.join(os.tmpdir(), 'wbh-descriptor-'))
  try {
    for (const version of ['1.2.3.0', '1.2.4.31']) {
      execFileSync(process.execPath, [fileURLToPath(new URL('./windows-bundled-helpers.mjs', import.meta.url)),
        'descriptor', '--feed', feed, '--base-url', 'http://127.0.0.1:9',
        '--identity', 'Fixture.App', '--publisher', 'CN=Fixture & "Team"',
        '--version', version, '--bundle', `${version}.msixbundle`, '--descriptor-filename', 'update.appinstaller',
      ])
      const xml = fs.readFileSync(path.join(feed, 'update.appinstaller'), 'utf8')
      assert.match(xml, /Publisher="CN=Fixture &amp; &quot;Team&quot;"/)
      assert.match(xml, /Uri="http:\/\/127.0.0.1:9\/update.appinstaller"/)
      assert.ok(xml.includes(`Uri="http://127.0.0.1:9/${version}.msixbundle"`))
      assert.equal((xml.match(new RegExp(`Version="${version.replaceAll('.', '\\.')}"`, 'g')) || []).length, 2)
      assert.match(xml, /HoursBetweenUpdateChecks="12"/)
    }
  } finally { fs.rmSync(feed, { recursive: true, force: true }) }
})

test('the feed honours byte ranges, which App Installer requires (0x80D05011 without them)', () => {
  assert.equal(byteRange(undefined, 1000), null)
  assert.deepEqual(byteRange('bytes=0-99', 1000), { start: 0, end: 99 })
  assert.deepEqual(byteRange('bytes=900-', 1000), { start: 900, end: 999 })
  assert.deepEqual(byteRange('bytes=-100', 1000), { start: 900, end: 999 })
  assert.deepEqual(byteRange('bytes=990-5000', 1000), { start: 990, end: 999 })
  assert.equal(byteRange('bytes=1000-', 1000), 'unsatisfiable')
  assert.equal(byteRange('bytes=0-1,5-9', 1000), null)
})

function transition() {
  const side = (tag, version, commit, sha) => ({ tag, version, commit, identity: 'Fixture.App', publisher: 'CN=Fixture',
    applicationId: 'App', artifact: { url: `https://example.com/${version}.msixbundle`, sha256: sha.repeat(64) } })
  return { schema: 1, platform: 'windows', arch: 'arm64', old: side('v1.2.0', '1.2.0.0', 'a'.repeat(40), 'a'),
    new: side('v1.3.0', '1.3.0.0', 'b'.repeat(40), 'b') }
}

test('pinning admits the transition without any package bytes and rejects what the download used to catch', () => {
  const text = JSON.stringify(transition())
  const sha = createHash('sha256').update(text).digest('hex')
  const ok = { arch: 'arm64', expectedPublisher: 'CN=Fixture', manifestSha256: sha, expectedCommit: 'b'.repeat(40) }
  assert.equal(validatePinnedManifest(text, ok).new.version, '1.3.0.0')
  assert.throws(() => validatePinnedManifest(text, { ...ok, manifestSha256: '0'.repeat(64) }), /manifest SHA-256/)
  assert.throws(() => validatePinnedManifest(text, { ...ok, expectedPublisher: 'CN=Other' }), /OUT_OF_STORE_PUBLISHER/)
  assert.throws(() => validatePinnedManifest(text, { ...ok, expectedCommit: 'c'.repeat(40) }), /workflow SHA/)
  assert.throws(() => validatePinnedManifest(text, { ...ok, arch: 'x64' }), /architecture/)
  const downgrade = transition(); downgrade.new.version = '1.1.0.0'
  assert.throws(() => validatePinnedManifest(JSON.stringify(downgrade), { ...ok, manifestSha256: undefined }), /increase/)
})

test('the manifest fetch retries a dropped connection or 5xx, and fails at once on a 404', async () => {
  const calls = []
  const flaky = async url => {
    calls.push(url)
    if (calls.length === 1) throw Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNRESET' } })
    if (calls.length === 2) return new Response('busy', { status: 503 })
    return new Response('{"ok":1}', { status: 200 })
  }
  assert.equal(await fetchTextWithRetries('https://example.com/m.json', { fetchImpl: flaky, delayMs: 1 }), '{"ok":1}')
  assert.equal(calls.length, 3)
  let missing = 0
  await assert.rejects(fetchTextWithRetries('https://example.com/m.json', {
    fetchImpl: async () => { missing++; return new Response('', { status: 404 }) }, delayMs: 1 }), /HTTP 404/)
  assert.equal(missing, 1)
  await assert.rejects(fetchTextWithRetries('http://example.com/m.json', { fetchImpl: flaky, delayMs: 1 }), /HTTPS/)
  // Every redirect hop must stay HTTPS: a downgrade is refused before it is fetched, once.
  const hops = []
  const redirecting = to => async url => {
    hops.push(url)
    return url.endsWith('/m.json') ? new Response('', { status: 302, headers: { location: to } }) : new Response('{"ok":2}', { status: 200 })
  }
  assert.equal(await fetchTextWithRetries('https://example.com/m.json', { fetchImpl: redirecting('/moved.json'), delayMs: 1 }), '{"ok":2}')
  assert.deepEqual(hops, ['https://example.com/m.json', 'https://example.com/moved.json'])
  hops.length = 0
  await assert.rejects(fetchTextWithRetries('https://example.com/m.json', {
    fetchImpl: redirecting('http://evil.example/m2.json'), delayMs: 1 }), /HTTPS/)
  assert.deepEqual(hops, ['https://example.com/m.json'])
})

test('a descriptor can point App Installer at the published HTTPS bundle while the feed stays local', () => {
  const feed = fs.mkdtempSync(path.join(os.tmpdir(), 'wbh-remote-'))
  const helper = fileURLToPath(new URL('./windows-bundled-helpers.mjs', import.meta.url))
  const base = ['descriptor', '--feed', feed, '--base-url', 'http://127.0.0.1:9', '--identity', 'Fixture.App',
    '--publisher', 'CN=Fixture', '--version', '1.2.3.0']
  try {
    execFileSync(process.execPath, [helper, ...base, '--artifact-url', 'https://cdn.example/r/old.msixbundle'])
    const xml = fs.readFileSync(path.join(feed, 'update.appinstaller'), 'utf8')
    assert.match(xml, /<AppInstaller [^>]*Uri="http:\/\/127.0.0.1:9\/update.appinstaller"/)
    assert.match(xml, /<MainBundle [^>]*Uri="https:\/\/cdn.example\/r\/old.msixbundle"/)
    for (const bad of [[], ['--bundle', 'x.msixbundle', '--artifact-url', 'https://cdn.example/x'], ['--artifact-url', 'http://cdn.example/x']]) {
      assert.throws(() => execFileSync(process.execPath, [helper, ...base, ...bad], { stdio: 'pipe' }))
    }
  } finally { fs.rmSync(feed, { recursive: true, force: true }) }
})

test('the leg pins the manifest, then fetches only the slot it asks for, SHA-checked', async () => {
  const bytes = Buffer.from('new transport payload')
  const manifest = transition()
  for (const side of ['old', 'new']) manifest[side].publisher = OUT_OF_STORE_PUBLISHER
  manifest.new.artifact.sha256 = createHash('sha256').update(bytes).digest('hex')
  const served = []
  const server = http.createServer((req, res) => {
    served.push(req.url)
    if (req.url === '/m.json') { res.end(JSON.stringify(manifest)); return }
    res.end(bytes)
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'wbh-pin-'))
  const helper = fileURLToPath(new URL('./windows-bundled-helpers.mjs', import.meta.url))
  const run = promisify(execFile)
  const env = { ...process.env, GITHUB_ACTIONS: '', BUNDLE_MANIFEST_SHA256: '' }
  try {
    const base = `http://127.0.0.1:${server.address().port}`
    manifest.new.artifact.url = `${base}/new.msixbundle`
    const pinned = path.join(dir, 'pinned.json')
    await run(process.execPath, [helper, 'pin', '--manifest-url', `${base}/m.json`, '--arch', 'arm64', '--out', pinned], { env })
    assert.deepEqual(served, ['/m.json'])
    await run(process.execPath, [helper, 'download', '--manifest', pinned, '--slot', 'new', '--out', path.join(dir, 'new.msixbundle')], { env })
    assert.deepEqual(fs.readFileSync(path.join(dir, 'new.msixbundle')), bytes)
    assert.ok(!served.some(url => url.startsWith('/1.2.0.0')), 'OLD is never downloaded by the leg')
    const tampered = JSON.parse(fs.readFileSync(pinned, 'utf8')); tampered.new.artifact.sha256 = 'f'.repeat(64)
    fs.writeFileSync(path.join(dir, 'bad.json'), JSON.stringify(tampered))
    await assert.rejects(run(process.execPath, [helper, 'download', '--manifest', path.join(dir, 'bad.json'), '--slot', 'new', '--out', path.join(dir, 'bad.msixbundle')], { env }), /SHA-256 mismatch/)
    assert.ok(!fs.existsSync(path.join(dir, 'bad.msixbundle')))
  } finally {
    server.closeAllConnections(); server.close()
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('an early-started leg admits only the published OLD row it installs, and only a manifest upgrading from it', () => {
  const manifest = transition()
  const row = { ...manifest.old, platform: 'windows', arch: 'arm64' }
  const ok = { arch: 'arm64', expectedPublisher: 'CN=Fixture' }
  assert.equal(validateBaselineRow(JSON.stringify(row), ok).version, '1.2.0.0')
  assert.throws(() => validateBaselineRow(JSON.stringify(row), { ...ok, arch: 'x64' }), /architecture/)
  assert.throws(() => validateBaselineRow(JSON.stringify(row), { ...ok, expectedPublisher: 'CN=Other' }), /OUT_OF_STORE_PUBLISHER/)
  assert.throws(() => validateBaselineRow(JSON.stringify({ ...row, artifact: { ...row.artifact, sha256: 'x' } }), ok), /SHA-256/)
  manifest.old = row
  // Key order is not identity: the planner and the transition serialize the same row.
  const reordered = Object.fromEntries(Object.entries(row).reverse())
  assert.equal(requireInstalledOld(manifest, reordered), manifest)
  assert.throws(() => requireInstalledOld(manifest, { ...row, artifact: { ...row.artifact, sha256: 'c'.repeat(64) } }), /differs/)
})

test('the NEW wait follows this run\'s latest planner attempt, survives API blips and fails fast on a red planner', async () => {
  const mine = id => `https://github.com/o/r/actions/runs/7/job/${id}`
  const replies = [
    () => { throw Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNRESET' } }) },
    () => new Response('{}', { status: 502 }),
    () => Response.json({ check_runs: [] }),
    () => Response.json({ check_runs: [{ id: 1, status: 'completed', conclusion: 'failure', details_url: mine(1) },
      { id: 2, status: 'in_progress', conclusion: null, details_url: mine(2) },
      { id: 9, status: 'completed', conclusion: 'success', details_url: 'https://github.com/o/r/actions/runs/8/job/9' }] }),
    () => Response.json({ check_runs: [{ id: 1, status: 'completed', conclusion: 'failure', details_url: mine(1) },
      { id: 2, status: 'completed', conclusion: 'success', details_url: mine(2) }] }),
  ]
  const seen = []
  const fetchImpl = async (url, init) => { seen.push([url, init.headers.Authorization]); return replies[seen.length - 1]() }
  const base = { name: 'Pin (win32)', repo: 'o/r', sha: 'a'.repeat(40), runId: '7', token: 't', sleep: async () => {},
    deadline: Date.now() + 3_600_000 }
  assert.equal((await awaitCheckRun({ ...base, fetchImpl })).id, 2)
  assert.equal(seen.length, 5)
  assert.match(seen[0][0], /\/commits\/a{40}\/check-runs\?check_name=Pin%20\(win32\)&filter=all/)
  assert.equal(seen[0][1], 'Bearer t')
  const red = async () => Response.json({ check_runs: [{ id: 3, status: 'completed', conclusion: 'skipped', details_url: mine(3) }] })
  await assert.rejects(awaitCheckRun({ ...base, fetchImpl: red }), /concluded skipped/)
})

test('the NEW wait lasts while the planner is queued or running, up to the leg\'s deadline, and then names itself', async () => {
  const mine = id => `https://github.com/o/r/actions/runs/7/job/${id}`
  const base = { name: 'Pin (win32)', repo: 'o/r', sha: 'a'.repeat(40), runId: '7', token: 't' }
  // Not started for 80 minutes (the builds before it still run), then running, then green:
  // no fixed budget gives up while the deadline (the job clock) still allows it.
  let clock = 0
  const states = t => t < 80 * 60_000 ? [] : t < 100 * 60_000
    ? [{ id: 2, status: 'in_progress', details_url: mine(2) }]
    : [{ id: 2, status: 'completed', conclusion: 'success', details_url: mine(2) }]
  const timed = { ...base, now: () => clock, sleep: async ms => { clock += ms },
    fetchImpl: async () => Response.json({ check_runs: states(clock) }) }
  assert.equal((await awaitCheckRun({ ...timed, deadline: 110 * 60_000 })).id, 2)
  assert.ok(clock >= 100 * 60_000)
  // The deadline passes while the planner still runs: a distinct, annotated not-ready error.
  clock = 0
  const logged = []
  const log = console.log
  console.log = line => logged.push(line)
  try {
    await assert.rejects(awaitCheckRun({ ...timed, deadline: 90 * 60_000 }),
      error => error.notReady && /still in_progress at this leg's deadline/.test(error.message))
  } finally { console.log = log }
  assert.ok(logged.some(line => line.startsWith('::error title=NEW packages not ready::')))
  await assert.rejects(awaitCheckRun({ ...timed }), /needs a deadline/)
})
