import assert from 'node:assert/strict'

import { test, vi } from 'vitest'

import { applyConnectionChange } from './connection-apply'
import { createFirstRunSetupGate } from './first-run-setup-gate'
import { runPrimaryBackendStartup } from './primary-backend-startup'
import { rehomePrimaryConnection } from './primary-connection-rehome'

test.each(['remote', 'cloud'])('first-run %s apply releases setup and connects without local bootstrap', async mode => {
  const hideChoice = vi.fn()
  const onChosen = vi.fn()
  const gate = createFirstRunSetupGate({ hideChoice, onChosen, stuckAfterMs: 0 })

  const bootstrapBackend = {
    activeRoot: '/tmp/hermes-home/hermes-agent',
    kind: 'bootstrap-needed',
    platform: 'linux'
  }

  const candidateRemote = {
    authMode: 'token',
    baseUrl: 'https://gateway.example.com/hermes',
    source: 'settings',
    token: 'secret',
    wsUrl: 'wss://gateway.example.com/hermes/api/ws?token=secret'
  }

  let savedRemote: typeof candidateRemote | null = null

  const resolveRemote = vi.fn(async () => {
    // The saved route can need a network round trip to mint an OAuth ticket.
    // The renderer must already be counting down again at that point.
    if (savedRemote) {
      assert.equal(onChosen.mock.calls.length, 1)
    }

    return savedRemote
  })
  const connectRemote = vi.fn(async remote => ({ ...remote, mode: 'remote' as const }))
  const runBootstrap = vi.fn()

  const ensureLocalRuntime = vi.fn(async backend => {
    await runBootstrap()

    return { ...backend, command: 'hermes' }
  })

  const teardownPrimaryBackend = vi.fn(async () => {})
  const cancelSshBootstrap = vi.fn(async () => {})
  const teardownSsh = vi.fn(async () => {})
  const clearLocalBootstrapFailure = vi.fn()
  const notifyConnectionApplied = vi.fn()
  const waitForLocalStart = vi.fn(async () => {})
  const prepareLocalBackend = vi.fn(async () => bootstrapBackend)

  const pendingConnection = runPrimaryBackendStartup({
    assertCurrentAttempt: () => {},
    connectRemote,
    ensureLocalRuntime,
    prepareLocalBackend,
    resolveRemote,
    waitForDecision: gate.wait,
    waitForLocalStart
  })

  await vi.waitFor(() => assert.equal(gate.hasWaiter(), true))
  assert.equal(onChosen.mock.calls.length, 0)

  // Mirrors the IPC handler's production ordering: persist the tested config,
  // then re-home. The pending start must re-resolve this saved value.
  savedRemote = candidateRemote

  await applyConnectionChange({
    cancelAndWait: cancelSshBootstrap,
    isPrimary: true,
    rehomePrimary: () =>
      rehomePrimaryConnection({
        clearLocalBootstrapFailure,
        mode,
        notifyConnectionApplied,
        resumeFirstRunRemote: gate.abandonForRemoteApply,
        teardownPrimaryBackend
      }),
    scope: '',
    sendApplied: notifyConnectionApplied,
    stopPool: vi.fn(),
    teardownPrimary: teardownPrimaryBackend,
    teardownSsh
  })

  assert.equal(hideChoice.mock.calls.length, 1)
  assert.deepEqual(await pendingConnection, {
    kind: 'remote',
    connection: { ...candidateRemote, mode: 'remote' }
  })
  assert.equal(ensureLocalRuntime.mock.calls.length, 0)
  assert.equal(runBootstrap.mock.calls.length, 0)
  assert.equal(teardownPrimaryBackend.mock.calls.length, 0)
  assert.equal(notifyConnectionApplied.mock.calls.length, 0)
})

test('recovering a previously ready local gateway does not prompt or install when the runtime probe fails', async () => {
  const promptChoice = vi.fn()
  const gate = createFirstRunSetupGate({ promptChoice, stuckAfterMs: 0 })
  const installed = { kind: 'command' }
  let resolved = installed
  const ensureLocalRuntime = vi.fn(async backend => backend)

  const start = () =>
    runPrimaryBackendStartup({
      assertCurrentAttempt: () => {},
      connectRemote: async () => assert.fail('expected a local gateway'),
      ensureLocalRuntime,
      prepareLocalBackend: () => resolved,
      resolveRemote: async () => null,
      waitForDecision: gate.wait,
      waitForLocalStart: async () => {}
    })

  assert.deepEqual(await start(), { kind: 'local', backend: installed })
  gate.markLocalGatewayReady()
  resolved = { kind: 'bootstrap-needed' }

  // An accidental first-run prompt must fail the test without parking it.
  promptChoice.mockImplementation(() => {
    throw new Error('unexpected first-run setup prompt')
  })
  await assert.rejects(start(), /Retry the gateway connection/)
  assert.equal(ensureLocalRuntime.mock.calls.length, 1)

  gate.resetForRetry()
  resolved = installed
  assert.deepEqual(await start(), { kind: 'local', backend: installed })
})

test('a primary apply without an active first-run gate tears down before reconnect notification', async () => {
  const order: string[] = []
  const clearLocalBootstrapFailure = vi.fn(() => order.push('clear-failure'))

  const teardownPrimaryBackend = vi.fn(async () => {
    order.push('teardown')
  })

  const notifyConnectionApplied = vi.fn(() => order.push('notify'))

  assert.deepEqual(
    await rehomePrimaryConnection({
      clearLocalBootstrapFailure,
      mode: 'remote',
      notifyConnectionApplied,
      resumeFirstRunRemote: () => false,
      teardownPrimaryBackend
    }),
    { resumedFirstRunRemote: false }
  )
  assert.deepEqual(teardownPrimaryBackend.mock.calls, [[{ soft: true }]])
  assert.deepEqual(order, ['clear-failure', 'teardown', 'notify'])
})
