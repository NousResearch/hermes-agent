import { afterEach, describe, expect, it, vi } from 'vitest'

import { DialReadiness } from '@/api/dial-readiness'
import type { DesktopConnectionConfig } from '@/global'
import { en } from '@/i18n/en'
import { getRuntimeI18nLocale, setRuntimeI18nLocale } from '@/i18n/runtime'
import { $desktopBoot, applyDesktopBootProgress, failDesktopBoot } from '@/store/boot'
import { readableError } from '@/store/notifications'

import { sshGatewayAttachIpcError } from '../../../shared/src/ssh-gateway-attach-errors'

import { sshBootFailureHeadline, sshFailureMessage } from './boot-failure-reauth'

const ssh = { mode: 'ssh', sshHost: 'box' } as DesktopConnectionConfig
const copy = en.settings.gateway
const OPT_OUT = '--no-ssh-gateway-attach'

const OPT_OUT_SENTENCE = 'To connect without the host gateway, launch Desktop with --no-ssh-gateway-attach.'

// What electron/ssh-gateway-attach.ts throws when the host's gateway refuses or never answers
// (its own tests pin these texts): message and kind as main hands them to the renderer.
const failures: Array<[string, string, string]> = [
  [
    'probe killed by the watchdog',
    'gateway-probe-indeterminate',
    'Could not tell whether Hermes on this host can attach Desktop to its gateway (the probe was killed (exit 137)). Desktop did not start a private session instead. Check the SSH connection and retry.'
  ],
  [
    'probe timed out locally',
    'gateway-probe-indeterminate',
    'Could not tell whether Hermes on this host can attach Desktop to its gateway (ssh timed out after 83000ms). Desktop did not start a private session instead. Check the SSH connection and retry.'
  ],
  ['gateway refused: authorization', 'gateway-attach-refused', 'gateway inaccessible: authorization'],
  ['gateway refused: runtime_protocol', 'gateway-attach-refused', 'gateway incompatible: runtime_protocol'],
  ['gateway still starting', 'gateway-attach-retry', 'gateway starting: deadline']
]

const attachFailure = (kind: string, reason: string) =>
  Object.assign(new Error(`${reason}\n${OPT_OUT_SENTENCE}`), { kind })

// ipcRenderer.invoke rejects with a fresh Error: main's custom fields are gone, only the message is left.
const throughInvoke = (channel: string, error: unknown) =>
  new Error(`Error invoking remote method '${channel}': ${String(error)}`)

describe('an SSH gateway attach failure', () => {
  it.each(failures)(
    '%s: the boot overlay and the Settings toast show its own words and the way out',
    (_label, kind, reason) => {
      const error = attachFailure(kind, reason)

      expect(error.message).toContain(OPT_OUT)
      expect(sshBootFailureHeadline(ssh, error.message, copy, error.kind)).toBe(error.message)
      expect(readableError(error, copy.sshErrUnknown).message).toBe(error.message)
      // main's boot/connect wrapper carries the kind as `sshError`, and IPC wraps the message.
      const wrapped = Object.assign(
        new Error(`Error invoking remote method 'hermes:connection-config:apply': Error: ${error.message}`),
        { sshError: kind }
      )

      expect(readableError(wrapped, copy.sshErrUnknown).message).toBe(error.message)
    }
  )

  it('localizes the remaining pause after IPC without changing the gateway reason', () => {
    const previous = getRuntimeI18nLocale()
    try {
      setRuntimeI18nLocale('fr')
      const error = attachFailure('gateway-attach-retry', 'Retry paused for 3 s.\nGateway ticket channel: no hello')
      const received = throughInvoke('hermes:connection', sshGatewayAttachIpcError(error))
      const expected = `Nouvelle tentative suspendue pendant 3 s.\nGateway ticket channel: no hello\n${OPT_OUT_SENTENCE}`

      expect(readableError(received, copy.sshErrUnknown).message).toBe(expected)
      failDesktopBoot(received.message)
      expect(sshBootFailureHeadline(ssh, $desktopBoot.get().error, copy, $desktopBoot.get().errorKind)).toBe(expected)
    } finally {
      setRuntimeI18nLocale(previous)
    }
  })

  it('keeps interactive SSH guidance distinct from a rejected key at startup', () => {
    const message = 'Tailscale SSH requires an interactive browser check. In Terminal, run ssh me@box true.'

    expect(sshBootFailureHeadline(ssh, message, copy)).toBe(copy.sshErrInteractiveAuth)
  })

  it('leaves real SSH failures on their own wording', () => {
    expect(sshBootFailureHeadline(ssh, 'SSH authentication failed (publickey).', copy, 'auth-failed')).toBe(
      copy.sshErrAuth
    )
    expect(sshBootFailureHeadline(ssh, 'ssh timed out after 15000ms', copy, 'timeout')).toBe(copy.sshErrTimeout)
    expect(sshBootFailureHeadline(ssh, 'SSH authentication failed (publickey).', copy)).toBe(copy.sshErrAuth)
  })

  it.each(failures)(
    '%s: survives the invoke() rejection with its kind and its whole message',
    (_label, kind, reason) => {
      const error = attachFailure(kind, reason)
      const received = throughInvoke('hermes:connection', sshGatewayAttachIpcError(error))

      expect(Object.keys(received)).toEqual([])
      expect(readableError(received, copy.sshErrUnknown)).toEqual({ message: error.message, category: 'other' })

      failDesktopBoot(received.message)
      expect($desktopBoot.get()).toMatchObject({ error: error.message, errorKind: kind })
      expect(sshBootFailureHeadline(ssh, $desktopBoot.get().error, copy, $desktopBoot.get().errorKind)).toBe(
        error.message
      )
      expect($desktopBoot.get().message).not.toContain('[ssh-gateway-attach')
    }
  )

  it('leaves errors that are not attach failures untouched on the way through invoke()', () => {
    const transport = Object.assign(new Error('SSH authentication failed (publickey).'), { kind: 'auth-failed' })

    expect(sshGatewayAttachIpcError(transport)).toBe(transport)
    const tagged = sshGatewayAttachIpcError(
      attachFailure('gateway-attach-refused', 'gateway inaccessible: authorization')
    )

    expect(sshGatewayAttachIpcError(tagged)).toBe(tagged)
  })

  it('keeps the kind with the boot error it came with, and drops it with a new one', () => {
    const error = attachFailure(failures[0][1], failures[0][2])

    applyDesktopBootProgress({
      error: error.message,
      errorKind: error.kind,
      fakeMode: false,
      message: 'Desktop boot failed',
      phase: 'backend.error',
      progress: 40,
      running: false,
      timestamp: 1
    })
    expect($desktopBoot.get().errorKind).toBe('gateway-probe-indeterminate')

    failDesktopBoot(error.message)
    expect($desktopBoot.get().errorKind).toBe('gateway-probe-indeterminate')

    failDesktopBoot('Timed out connecting to Hermes backend')
    expect($desktopBoot.get().errorKind ?? null).toBeNull()
  })
})

// The renderer's readiness gate fails a public dial with these texts once SSH, the tunnel and the
// remote backend are already up; `drive` plays the transport events that end the dial.
async function readinessFailure(drive: (gate: DialReadiness) => void): Promise<string> {
  const gate = new DialReadiness(() => false)
  const dial = gate.begin(1, false)
  drive(gate)

  return dial.then(
    () => 'ready',
    (error: Error) => error.message
  )
}

const closedBeforeReady = (detail: string) => (gate: DialReadiness) => {
  gate.trackTransport('open')
  gate.trackTransport('closed', detail)
}

describe('a gateway socket failure on an SSH connection', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it('a readiness timeout is shown as the gateway timing out, not as SSH', async () => {
    vi.useFakeTimers()
    const message = await readinessFailure(() => vi.advanceTimersByTime(15_000))

    expect(message).toBe('Hermes gateway protocol readiness timed out')
    expect(sshFailureMessage(ssh, message, copy)).toBe(message)
    expect(sshBootFailureHeadline(ssh, message, copy)).toBe(message)
  })

  it.each([
    ['the gateway is still starting', 'code 4513: gateway_unavailable: gateway_starting:not_ready'],
    ['the gateway refused this user', 'code 4513: gateway_unavailable: gateway_inaccessible:authorization'],
    ['the dial was cut off', 'code 4513: gateway_unavailable: dial_timeout'],
    ['the gateway went away', 'code 4514: going away']
  ])('a relay close before readiness (%s) keeps the gateway reason', async (_label, detail) => {
    const message = await readinessFailure(closedBeforeReady(detail))

    expect(message).toBe(`Hermes gateway connection closed before protocol readiness (${detail})`)
    expect(sshFailureMessage(ssh, message, copy)).toBe(message)
    expect(sshBootFailureHeadline(ssh, message, copy)).toBe(message)
  })

  it.each([
    'Hermes gateway is not connected',
    'Could not connect to Hermes gateway (no WebSocket open within 15000 ms)',
    'Timed out minting the gateway WebSocket URL'
  ])('%s: keeps its own words', message => {
    expect(sshFailureMessage(ssh, message, copy)).toBe(message)
    expect(sshBootFailureHeadline(ssh, message, copy)).toBe(message)
  })

  it('a dial that never opened fails as not connected, kept as is', async () => {
    const message = await readinessFailure(gate => gate.fail())

    expect(sshBootFailureHeadline(ssh, message, copy)).toBe('Hermes gateway is not connected')
  })

  it.each([
    ['ssh timed out after 15000ms', copy.sshErrTimeout],
    ['Timed out waiting for the remote dashboard to announce its port', copy.sshErrTimeout],
    ['Timed out connecting to Hermes backend', copy.sshErrTimeout],
    ['SSH authentication failed (publickey).', copy.sshErrAuth],
    ['Host key verification failed.', copy.sshErrHostKey],
    ['bash: hermes: command not found', copy.sshErrNotInstalled],
    ['unsupported remote platform', copy.sshErrPlatform],
    ['Hermes on the host needs an update', copy.sshErrUpdateRequired],
    ['ssh: connect to host box port 22: Network is unreachable', copy.sshErrUnreachable],
    ['unexpected failure', copy.sshErrUnknown]
  ])('a real SSH failure (%s) keeps its localized SSH sentence', (error, expected) => {
    expect(sshFailureMessage(ssh, error, copy)).toBe(expected)
    expect(sshBootFailureHeadline(ssh, error, copy)).toBe(expected)
  })
})
