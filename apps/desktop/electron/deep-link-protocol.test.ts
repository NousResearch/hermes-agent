import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'

import { test } from 'vitest'

import { createDeepLinkReadiness, handleLaunchDeepLink, registerDeepLinkProtocol } from './deep-link-protocol'

test('only the current primary document can accept queued links after a reload or crash', () => {
  const primary = Object.assign(new EventEmitter(), { mainFrame: {}, isDestroyed: () => false })
  const peer = Object.assign(new EventEmitter(), { mainFrame: {}, isDestroyed: () => false })
  const gate = createDeepLinkReadiness()
  gate.bind(primary)
  assert.equal(gate.accept(peer, peer.mainFrame), false)
  assert.equal(gate.accept(primary, {}), false)
  assert.equal(gate.ready(), false)
  assert.equal(gate.accept(primary, primary.mainFrame), true)
  primary.emit('did-start-navigation', { isMainFrame: true, isSameDocument: true })
  primary.emit('did-start-navigation', { isMainFrame: false, isSameDocument: false })
  assert.equal(gate.ready(), true)
  primary.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })
  assert.equal(gate.ready(), false)
  assert.equal(gate.accept(primary, primary.mainFrame), false)
  primary.emit('did-navigate')
  assert.equal(gate.accept(primary, primary.mainFrame), true)
  primary.emit('render-process-gone')
  assert.equal(gate.ready(), false)
  assert.equal(gate.accept(primary, primary.mainFrame), false)
  gate.bind(peer)
  assert.equal(gate.accept(primary, primary.mainFrame), false)
  assert.equal(gate.accept(peer, peer.mainFrame), true)
  primary.emit('destroyed')
  assert.equal(gate.ready(), true)
})

test('an aborted navigation resumes the same document and drains queued requests once', () => {
  const primary = Object.assign(new EventEmitter(), { mainFrame: {}, isDestroyed: () => false })
  let drains = 0
  const gate = createDeepLinkReadiness(() => {
    drains++
  })
  gate.bind(primary)
  gate.accept(primary, primary.mainFrame)
  primary.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })
  primary.emit('did-fail-load', {}, -3, 'ERR_ABORTED', 'https://download.test', false)
  assert.equal(gate.ready(), false)
  primary.emit('did-fail-load', {}, -3, 'ERR_ABORTED', 'https://download.test', true)
  assert.equal(gate.ready(), true)
  primary.emit('did-stop-loading')
  assert.equal(drains, 2)

  // A download or HTTP 204 can stop without a commit or failure event.
  primary.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })
  primary.emit('did-stop-loading')
  assert.equal(gate.ready(), true)
  assert.equal(drains, 3)
})

test('a failed navigation cannot restore a replaced or crashed primary document', () => {
  let loading = true
  const primary = Object.assign(new EventEmitter(), {
    mainFrame: {},
    isDestroyed: () => false,
    isLoadingMainFrame: () => loading
  })
  const gate = createDeepLinkReadiness()
  gate.bind(primary)
  gate.accept(primary, primary.mainFrame)
  primary.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false })
  primary.emit('did-fail-provisional-load', {}, -3, 'ERR_ABORTED', 'file:///superseded', true)
  assert.equal(gate.ready(), false)
  assert.equal(gate.accept(primary, primary.mainFrame), false)
  loading = false
  primary.mainFrame = {}
  primary.emit('did-fail-load', {}, -6, 'ERR_FILE_NOT_FOUND', 'file:///missing', true)
  assert.equal(gate.ready(), false)
  assert.equal(gate.accept(primary, primary.mainFrame), true)
  primary.emit('render-process-gone')
  primary.emit('did-stop-loading')
  assert.equal(gate.accept(primary, primary.mainFrame), false)
})

function run(env: NodeJS.ProcessEnv, defaultApp = true) {
  const calls: unknown[][] = []
  const log: string[] = []
  registerDeepLinkProtocol({
    app: { setAsDefaultProtocolClient: (...args: unknown[]) => { calls.push(args);

 return true } },
    protocol: 'hermes',
    env,
    defaultApp,
    argv: ['/electron', '.'],
    execPath: '/electron',
    resolve: entry => `/checkout/${entry}`,
    log: line => log.push(line)
  })

  return { calls, log }
}

test('the E2E/dev guard leaves the OS hermes:// handler untouched; normal launches still register', () => {
  const skipped = run({ HERMES_DESKTOP_SKIP_PROTOCOL_REGISTRATION: '1' })
  assert.deepEqual(skipped.calls, [])
  assert.match(skipped.log.join('\n'), /registration skipped/)

  assert.deepEqual(run({}).calls, [['hermes', '/electron', ['/checkout/.']]])
  assert.deepEqual(run({}, false).calls, [['hermes']])
})

function launch(url: string, ready = true) {
  let activated = 0
  const handled = handleLaunchDeepLink(url, ['hermes-dev', 'hermes'], { ready, activate: () => { activated += 1 } })

  return { handled, activated }
}

test('hermes://launch only focuses the app, whatever it carries, malformed tails included', () => {
  for (const url of ['hermes://launch', 'hermes://launch/', 'hermes://launch/chat/new?prompt=rm%20-rf', 'hermes://launch/%', 'hermes-dev://launch?x=1']) {
    assert.deepEqual(launch(url), { handled: true, activated: 1 }, url)
  }

  // A window still booting reveals itself; the link is consumed without an early show.
  assert.deepEqual(launch('hermes://launch', false), { handled: true, activated: 0 })

  for (const url of ['hermes://', 'hermes://open/launch', 'hermes://plugin/install?repo=launch', 'hermes://launcher', 'hermes://close-preview', 'other://launch', 'not a url']) {
    assert.deepEqual(launch(url), { handled: false, activated: 0 }, url)
  }
})
