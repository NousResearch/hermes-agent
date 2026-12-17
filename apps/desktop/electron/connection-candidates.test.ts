/**
 * Tests for electron/connection-candidates.ts.
 *
 * Run with: npx vitest run electron/connection-candidates.test.ts
 *
 * The point of these: the dial order and the fallback rule decide whether a client that
 * "cannot connect" recovers on its own, so they are pinned here rather than left to the
 * electron main process.
 */

import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  buildCandidateChain,
  buildDiagnosticsText,
  candidateSourceLabel,
  classifyLink,
  type ConnectionCandidate,
  describeUrl,
  linkKindLabel,
  type ProbeOutcome,
  resolveCandidateChain
} from './connection-candidates'

const primary: ConnectionCandidate = { label: '主连接', source: 'primary', url: 'http://192.168.1.10:9119' }
const lastUsed: ConnectionCandidate = { label: '旧机', source: 'last-used', url: 'http://100.64.0.2:9119' }
const bundled: ConnectionCandidate = { label: '预置', source: 'bundled-default', url: 'http://192.168.1.10:9119' }

test('the chain is primary → last-used → bundled, with duplicate URLs dropped', () => {
  const chain = buildCandidateChain(primary, lastUsed, bundled)

  assert.deepEqual(
    chain.map(c => c.source),
    ['primary', 'last-used']
  )

  // The bundled default is the same URL as primary above; it must not be dialed twice.
  assert.equal(chain.length, 2)
})

test('a missing primary still falls through to last-used and the bundled default', () => {
  assert.deepEqual(
    buildCandidateChain(null, lastUsed, bundled).map(c => c.source),
    ['last-used', 'bundled-default']
  )
  assert.deepEqual(
    buildCandidateChain(undefined, undefined, bundled).map(c => c.source),
    ['bundled-default']
  )
  assert.deepEqual(buildCandidateChain(null, null, null), [])
})

test('resolution stops at the first reachable candidate and keeps the failures on record', async () => {
  const probed: string[] = []
  const { attempts, winner } = await resolveCandidateChain(buildCandidateChain(primary, lastUsed, null), async c => {
    probed.push(c.source)

    return c.source === 'primary'
      ? { ok: false, detail: 'TCP unreachable' }
      : { ok: true, detail: '200 +23ms' }
  })

  assert.deepEqual(probed, ['primary', 'last-used'])
  assert.equal(winner?.source, 'last-used')
  assert.equal(attempts.length, 2)
  assert.equal(attempts[0].outcome.detail, 'TCP unreachable')
  assert.equal(attempts[1].outcome.ok, true)
})

test('a prober that throws fails that candidate instead of aborting the chain', async () => {
  const { attempts, winner } = await resolveCandidateChain([primary, lastUsed], async c => {
    if (c.source === 'primary') {
      throw new Error('probe crashed')
    }

    return { ok: true, detail: '200' }
  })

  assert.equal(winner?.source, 'last-used')
  assert.deepEqual(attempts[0].outcome, { ok: false, detail: 'probe crashed' })
})

test('no candidate reachable resolves to null with every attempt reported', async () => {
  const fail: ProbeOutcome = { ok: false, detail: 'timeout 8000ms' }
  const { attempts, winner } = await resolveCandidateChain(buildCandidateChain(primary, lastUsed, null), async () => fail)

  assert.equal(winner, null)
  assert.equal(attempts.length, 2)
})

test('elapsed time comes from the injected clock', async () => {
  let clock = 1000
  const ticks = [0, 400, 400, 120]

  const { attempts } = await resolveCandidateChain(
    [primary, lastUsed],
    async c => ({ ok: c.source === 'last-used', detail: 'x' }),
    () => {
      clock += ticks.shift() ?? 0

      return clock
    }
  )

  assert.equal(attempts[0].elapsedMs, 400)
  assert.equal(attempts[1].elapsedMs, 120)
})

test('link classification separates mesh from plain LAN and treats the rest as public', () => {
  assert.equal(classifyLink('http://192.168.1.10:9119'), 'lan')
  assert.equal(classifyLink('http://100.64.0.2:9119'), 'mesh')
  assert.equal(classifyLink('http://10.8.0.2:9119'), 'lan')
  assert.equal(classifyLink('http://172.20.1.7:9119'), 'lan')
  assert.equal(classifyLink('http://127.0.0.1:9119'), 'local')
  assert.equal(classifyLink('http://localhost:9119'), 'local')
  assert.equal(classifyLink('https://hermes.example.com'), 'public')
  assert.equal(classifyLink('https://172.32.0.1'), 'public')
  // Unparseable input must not crash a diagnostics build.
  assert.equal(classifyLink('not a url'), 'public')

  assert.equal(linkKindLabel('mesh'), '组网隧道')
})

test('describeUrl prints host and path only — never credentials, query or fragment', () => {
  assert.equal(describeUrl('https://alice:s3cret@gateway.example.com:9119/api/'), 'gateway.example.com:9119/api')
  assert.equal(describeUrl('http://192.168.1.10:9119/?token=abc#x'), '192.168.1.10:9119')
})

test('the diagnostics block names the fallback and lists every candidate', () => {
  const text = buildDiagnosticsText({
    build: '0.0.0 (2026-12-14 09:44)',
    configPath: 'C:\\Users\\L\\AppData\\Roaming\\Hermes\\gateway-connections.json',
    resolution: {
      attempts: [
        { candidate: primary, elapsedMs: 8001, outcome: { ok: false, detail: 'timeout 8000ms' } },
        { candidate: lastUsed, elapsedMs: 23, outcome: { ok: true, detail: '200 +23ms' } }
      ],
      winner: lastUsed
    },
    wsTicket: { detail: 'issued', status: 200 },
    wsClose: { code: 1006, reason: 'abnormal' }
  })

  assert.match(text, /^版本: 0\.0\.0 \(2026-12-14 09:44\)/m)
  assert.match(text, /^目标: 100\.64\.0\.2:9119$/m)
  assert.match(text, /^链路: 组网隧道$/m)
  assert.match(text, /^来源: 上次使用$/m)
  assert.match(text, /^探活: 200 \+23ms \(23ms\)$/m)
  assert.match(text, /^ws-ticket: issued \(HTTP 200\)$/m)
  assert.match(text, /^WS 关闭: code 1006 · abnormal$/m)
  assert.match(text, /FAIL 主连接 192\.168\.1\.10:9119 — timeout 8000ms/)
  assert.match(text, /OK {3}上次使用 100\.64\.0\.2:9119/)
})

test('a resolution with no winner says so instead of printing a blank target', () => {
  const text = buildDiagnosticsText({
    resolution: { attempts: [], winner: null }
  })

  assert.match(text, /^目标: 未连上任何连接$/m)
})

test('source labels are the words shown on the connection page', () => {
  assert.equal(candidateSourceLabel('primary'), '主连接')
  assert.equal(candidateSourceLabel('last-used'), '上次使用')
  assert.equal(candidateSourceLabel('bundled-default'), '安装包预置')
})
