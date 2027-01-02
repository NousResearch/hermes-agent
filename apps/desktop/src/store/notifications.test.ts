// @vitest-environment jsdom
import { GatewayTransportError, JsonRpcGatewayError } from '@hermes/shared'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import { MAX_ERROR_TEXT_BYTES } from '@/lib/error-size'

import {
  $notifications,
  clearNotifications,
  diskFullNotificationKey,
  dismissNotification,
  isDiskFullErrorMessage,
  notify,
  notifyError
} from './notifications'
import { $backendRestartRequest, $routeRequest } from './recovery-requests'
import { $connection } from './session'
import { providePortalPresentation } from './shell-presentation'

const initialConnection = $connection.get()

beforeEach(() => {
  providePortalPresentation(atom(false))
  clearNotifications()
})

afterEach(() => {
  $connection.set(initialConnection)
})

function lastMessage(): string {
  return $notifications.get()[0]?.message ?? ''
}

// Regression for #39365: a gateway auth 401 (bad API_SERVER_KEY) must not be
// summarized as a provider (OpenAI/OpenRouter) API key problem. The toast says
// "sign in again" in plain words and opens Gateways — no env-var names.
test('gateway_auth_failed error is summarized as sign-in, with an Open Gateways action', () => {
  notifyError(
    new Error(
      '401 {"error": {"message": "Invalid gateway API key (API_SERVER_KEY)", "type": "gateway_auth_error", "code": "gateway_auth_failed"}}'
    ),
    'Request failed'
  )

  expect(lastMessage()).not.toMatch(/API_SERVER_KEY|OpenAI|authentication failed/i)

  const action = $notifications.get()[0]?.action
  expect(action?.label).toBe(en.notifications.actions.openGateways)
  action?.onClick()
  expect($routeRequest.get()?.path).toBe('/settings?tab=gateway')
})

// A gateway re-auth crosses preload as a plain object (an Error's fields do not cross the bridge).
test('a plain-object rejection with a message toasts that message, not the fallback', () => {
  notifyError(
    { message: 'Your remote gateway session has expired.', name: 'GatewayReauthRequiredError', needsOauthLogin: true },
    'Request failed'
  )

  expect(lastMessage()).toBe('Your remote gateway session has expired.')
})

test('provider invalid_api_key error maps to the OpenAI summary and deep-links to Keys', () => {
  notifyError(
    new Error('401 {"error": {"message": "Incorrect API key provided", "code": "invalid_api_key"}}'),
    'Request failed'
  )

  expect(lastMessage()).not.toMatch(/401|invalid_api_key/)
  $notifications.get()[0]?.action?.onClick()
  expect($routeRequest.get()?.path).toBe('/settings?tab=keys&key=OPENAI_API_KEY')
})

test('no ready speech-to-text provider toasts that reason, not a bare failure', () => {
  notifyError(
    new Error(
      'No STT provider available. Install faster-whisper for free local transcription, configure ' +
        'HERMES_LOCAL_STT_COMMAND or install a local whisper CLI, set GROQ_API_KEY for free Groq Whisper, ' +
        'set MISTRAL_API_KEY for Mistral Voxtral Transcribe, or set OPENAI_API_KEY for the OpenAI Whisper API.'
    ),
    'Voice transcription failed'
  )

  expect(lastMessage()).toBe(en.notifications.errors.noSttProvider)
})

test('ELEVENLABS_API_KEY not set toasts plain copy with an Open Keys action for that key', () => {
  notifyError(new Error('ELEVENLABS_API_KEY not set'), 'Voice failed')

  expect(lastMessage()).not.toMatch(/ELEVENLABS_API_KEY|STT/)
  $notifications.get()[0]?.action?.onClick()
  expect($routeRequest.get()?.path).toBe('/settings?tab=keys&key=ELEVENLABS_API_KEY')
})

test('structured storage_* error codes route to Maintenance', () => {
  notifyError(new Error('500 {"detail":{"message":"database is locked","code":"storage_locked"}}'), 'Prompt failed')

  $notifications.get()[0]?.action?.onClick()
  expect($routeRequest.get()?.path).toBe('/command-center?section=maintenance')
})

test('405 method-not-allowed toasts a restart in plain words with a Restart Hermes action', () => {
  const before = $backendRestartRequest.get()
  notifyError(new Error('405 Method Not Allowed'), 'Request failed')

  expect(lastMessage()).not.toMatch(/405|Method Not Allowed|backend/i)
  expect($notifications.get()[0]?.action?.label).toBe(en.notifications.actions.restartHermes)
  $notifications.get()[0]?.action?.onClick()
  expect($backendRestartRequest.get()).toBe(before + 1)
})

test('disk-full / ENOSPC phrasings are classified as disk-full, other storage failures are not', () => {
  expect(isDiskFullErrorMessage('OSError: [Errno 28] No space left on device')).toBe(true)
  expect(isDiskFullErrorMessage('sqlite3.OperationalError: database or disk is full')).toBe(true)
  expect(isDiskFullErrorMessage('disk full: session storage could not be written — free some disk space')).toBe(true)
  expect(isDiskFullErrorMessage('This is often a full disk — free some space')).toBe(true)
  // SQLite's own result code, and the kernel's quota refusal, read as a full disk too.
  expect(isDiskFullErrorMessage('SQLITE_FULL: database or disk is full')).toBe(true)
  expect(isDiskFullErrorMessage('{"code":"sqlite_full"}')).toBe(true)
  expect(isDiskFullErrorMessage('OSError: [Errno 122] Disk quota exceeded')).toBe(true)
  expect(isDiskFullErrorMessage('EDQUOT: write failed')).toBe(true)
  expect(isDiskFullErrorMessage('session storage could not be written: permission denied')).toBe(false)
  expect(isDiskFullErrorMessage('network timeout')).toBe(false)
})

test('every failing chat on one backend replaces the same disk-full toast instead of stacking', () => {
  const id = diskFullNotificationKey(null, null)

  for (let session = 0; session < 24; session += 1) {
    notifyError(new Error(`no space left on device (session ${session})`), en.notifications.errors.diskFull, { id })
  }

  const toasts = $notifications.get()
  expect(toasts).toHaveLength(1)
  expect(toasts[0]).toMatchObject({ id, message: en.notifications.errors.diskFull })
  // The summary IS the caller's label, so the card says that sentence once.
  expect(toasts[0]?.title).toBeUndefined()
})

test('the disk-full key names the backend, not the whole app', () => {
  expect(diskFullNotificationKey(null, null)).toBe('disk-full:local:default')
  expect(diskFullNotificationKey('local', 'default')).toBe('disk-full:local:default')
  expect(diskFullNotificationKey('homelab', 'work')).toBe('disk-full:homelab:work')
})

test('repeated disk-full errors with no explicit id replace one backend toast instead of stacking', () => {
  // A refused prompt.submit retried by an impatient user: each retry is the same full disk.
  $connection.set({ connectionId: 'homelab', profile: 'work' } as unknown as HermesConnection)

  for (let retry = 0; retry < 6; retry += 1) {
    notifyError(new Error('OSError: [Errno 28] No space left on device'), 'Prompt failed')
  }

  const toasts = $notifications.get()
  expect(toasts).toHaveLength(1)
  expect(toasts[0]).toMatchObject({
    id: diskFullNotificationKey('homelab', 'work'),
    message: en.notifications.errors.diskFull
  })
})

test('a structured disk_full code the plain-text rules miss still collapses onto the backend key', () => {
  // The backend's own error data, not a sentence a person would read: only the code says the disk.
  $connection.set({ connectionId: 'homelab', profile: 'work' } as unknown as HermesConnection)

  for (let retry = 0; retry < 3; retry += 1) {
    notifyError(new Error('{"code":"disk_full"}'), 'Prompt failed')
  }

  const toasts = $notifications.get()
  expect(toasts).toHaveLength(1)
  expect(toasts[0]?.id).toBe(diskFullNotificationKey('homelab', 'work'))
})

test('notifyError posts the full error to desktop.log, not the summary', () => {
  const logLine = vi.fn()

  const previous = (window as unknown as { hermesDesktop?: unknown }).hermesDesktop

  ;(window as unknown as { hermesDesktop: { logLine: typeof logLine } }).hermesDesktop = { logLine }

  try {
    const error = new Error('sqlite3.OperationalError: database is locked')
    error.stack = 'Error: sqlite3.OperationalError: database is locked\n    at saveSession (session.ts:12)'

    notifyError(error, 'Prompt failed')

    expect(logLine).toHaveBeenCalledTimes(1)
    expect(logLine.mock.calls[0][0]).toContain('Prompt failed')
    expect(logLine.mock.calls[0][0]).toContain('database is locked')
    expect(logLine.mock.calls[0][0]).toContain('session.ts:12')
  } finally {
    if (previous === undefined) {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    } else {
      ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = previous
    }
  }
})

test.each(['missing', 'closed'] as const)(
  'notifyError still shows a toast when the log bridge is %s',
  (state: 'missing' | 'closed'): void => {
    vi.stubGlobal(
      'hermesDesktop',
      state === 'missing'
        ? undefined
        : {
            logLine: (): never => {
              throw new Error('IPC channel closed')
            }
          }
    )

    try {
      const id: string = notifyError(new Error('database is locked'), 'Prompt failed')

      expect($notifications.get()[0]).toMatchObject({ id, kind: 'error', message: 'database is locked' })
    } finally {
      vi.unstubAllGlobals()
    }
  }
)

test('code-skew 503 unwraps to a restart-required summary, not raw IPC JSON', () => {
  notifyError(
    new Error(
      'Error invoking remote method \'hermes:api\': Error: 503: {"detail":"Restart required: This process is running code from 08b4875f4a but the checkout on disk is now 48d2528066."}'
    ),
    'Could not load models'
  )

  expect(lastMessage()).not.toMatch(/hermes:api|systemctl|backend/i)
  const before = $backendRestartRequest.get()
  expect($notifications.get()[0]?.action?.label).toBe(en.notifications.actions.restartHermes)
  $notifications.get()[0]?.action?.onClick()
  expect($backendRestartRequest.get()).toBe(before + 1)
})

// A turn a restart lost (`unknown`) is a fail-closed barrier on its session: delete, restore,
// edit and model picks are refused until the lost turn is discarded. The bare reason code named
// no way out; the toast names the Discard card that clears it.
test.each([
  [
    'a refused delete (HTTP 409)',
    new Error('Error invoking remote method \'hermes:api\': Error: 409: {"detail":"unknown_execution"}'),
    'Delete failed'
  ],
  [
    'a refused restore (gateway RPC)',
    new JsonRpcGatewayError('unknown_execution', { code: 4001, data: { reason: 'unknown_execution' } }),
    'Restore failed'
  ],
  [
    'the ACP sentence',
    new Error('unknown_execution: do not resend accepted input; a turn in this session was lost'),
    'Could not switch model'
  ]
])('%s names the lost turn and its Discard, not the bare code', (_label, error, fallback) => {
  notifyError(error, fallback)

  expect(lastMessage()).toBe(en.notifications.errors.lostTurnBlocks)
  expect(lastMessage()).not.toMatch(/unknown_execution|hermes:api|409/)
})

test('a reason that only starts like the lost-turn code keeps its own text', () => {
  notifyError(new Error('unknown_executions_cache_miss'), 'Delete failed')

  expect(lastMessage()).toBe('unknown_executions_cache_miss')
})

test('a detail that quotes something is shown whole, unescaped', () => {
  notifyError(
    new Error('502: {"detail":"Voice could not start: the vendor said \\"Invalid API key\\" (401)."}'),
    'Could not start voice chat'
  )

  expect(lastMessage()).toBe('Voice could not start: the vendor said "Invalid API key" (401).')
})

// The live-voice session route's structured refusal of a vendor key (speech/voice/live_auth.py::KeyRejected),
// exactly as `/api/audio/voice-live/session` answers it: the sentence names the key the call used, so it is
// shown whole (past the 180-char summary limit) and the Keys action opens that key, never OPENAI_API_KEY.
function liveKeyRejection(message: string, key: string): Error {
  return new Error(
    `Error invoking remote method 'hermes:api': Error: 502: ${JSON.stringify({ detail: { key, kind: 'api_key_rejected', message } })}`
  )
}

test.each([
  [
    'ElevenLabs Realtime: ElevenLabs rejected the API key (401: Invalid API key). Replace your ElevenLabs API key (ELEVENLABS_API_KEY) in Settings → Providers → API keys.',
    'ELEVENLABS_API_KEY'
  ],
  // OpenAI echoes the key; the backend redacted it before it left the host.
  [
    'GPT-Live: OpenAI rejected the API key (401: Incorrect API key provided: sk-pro...M3n4). Replace your OpenAI API key (VOICE_TOOLS_OPENAI_KEY) in Settings → Providers → API keys.',
    'VOICE_TOOLS_OPENAI_KEY'
  ]
])('a rejected live-voice key keeps its sentence and opens its own key: %s', (message, key) => {
  notifyError(liveKeyRejection(message, key), 'Could not start voice chat')

  const toast = $notifications.get()[0]
  expect(toast?.message).toBe(message)
  toast?.action?.onClick()
  expect($routeRequest.get()?.path).toBe(`/settings?tab=keys&key=${key}`)
})

test('a rejected key set in config.yaml keeps its sentence and offers no Keys action', () => {
  const message =
    'ElevenLabs Realtime: ElevenLabs rejected the API key (401: Invalid API key). Replace voice.elevenlabs_live.api_key in config.yaml.'

  notifyError(liveKeyRejection(message, 'voice.elevenlabs_live.api_key'), 'Could not start voice chat')

  expect(lastMessage()).toBe(message)
  expect($notifications.get()[0]?.action).toBeUndefined()
})

// RT-39: an edit/restore aimed above a compaction boundary is refused by the owner with
// invalid_params on target_message_id and a `compacted:` detail. The toast says so in plain words.
test('a rewind refused for a compacted target says the message was summarized', () => {
  const refused = new JsonRpcGatewayError('invalid_params', {
    code: 4001,
    data: {
      reason: 'invalid_params',
      field: 'target_message_id',
      detail: 'compacted: target user message was summarized when the session was compressed'
    }
  })

  notifyError(refused, 'Restore failed')

  const toast = $notifications.get()[0]
  expect(toast?.title).toBe('Restore failed')
  expect(toast?.message).toBe(en.promptNotices.compactedTurnUnavailable)
  expect(toast?.message).not.toMatch(/invalid_params/)
  expect(toast?.detail).toBeUndefined()
})

// The same refusal without the marker (a turn another window undid, an assistant row, an unknown id)
// never claims a compression happened.
test('a rewind refused for any other stale target says it is no longer in the history', () => {
  notifyError(
    new JsonRpcGatewayError('invalid_params', {
      code: 4001,
      data: {
        reason: 'invalid_params',
        field: 'target_message_id',
        detail: 'target user message is no longer in session history'
      }
    }),
    'Restore failed'
  )

  const toast = $notifications.get()[0]
  expect(toast?.title).toBe('Restore failed')
  expect(toast?.message).toBe(en.promptNotices.staleTurnUnavailable)
  expect(toast?.message).not.toBe(en.promptNotices.compactedTurnUnavailable)
  expect(toast?.detail).toBeUndefined()
})

test('an unrelated invalid_params keeps the generic toast', () => {
  notifyError(
    new JsonRpcGatewayError('invalid_params', { code: 4001, data: { reason: 'invalid_params', field: 'title' } }),
    'Restore failed'
  )
  expect(lastMessage()).toBe('invalid_params')

  clearNotifications()
  notifyError(
    new JsonRpcGatewayError('invalid_params', { code: 4001, data: { reason: 'invalid_params' } }),
    'Edit failed'
  )
  expect(lastMessage()).toBe('invalid_params')
})

// #148486: a refused reload.mcp names the server that did not connect in data.detail; the toast
// showed only the reason code, so the user could not tell which server blocked "Everything on".
test('a gateway refusal toast shows the reason the gateway named', () => {
  notifyError(
    new JsonRpcGatewayError('mcp_servers_unavailable', {
      code: 4001,
      data: { reason: 'mcp_servers_unavailable', field: 'mcp_servers', detail: 'did not connect: zoho' }
    }),
    'MCP reload failed'
  )

  const toast = $notifications.get()[0]
  expect(toast?.title).toBe('MCP reload failed')
  expect(toast?.detail).toBe('did not connect: zoho')
})

// #143133: a model pick or option change on a chat whose launch API key changed showed the raw
// `launch_credentials_unavailable` code. Every retry repeats it; a new chat runs on the current key.
test('a launch-credentials refusal says the key changed and offers a new chat', () => {
  notifyError(
    new JsonRpcGatewayError('launch_credentials_unavailable', {
      code: 4001,
      data: {
        reason: 'launch_credentials_unavailable',
        field: 'model.api_key',
        detail: 'changed in config.yaml since this session started'
      }
    }),
    en.shell.modelOptions.updateFailed
  )

  const toast = $notifications.get()[0]
  expect(toast?.message).toBe(en.assistant.thread.errorCodes.launch_credentials_unavailable.body)
  expect(toast?.message).not.toContain('launch_credentials_unavailable')
  expect(toast?.action?.label).toBe(en.assistant.thread.errorStartNewSession)

  // A deferred pick's refusal event carries only the bare code.
  clearNotifications()
  notifyError(new Error('launch_credentials_unavailable'), en.desktop.modelSwitchFailed)
  expect(lastMessage()).toBe(en.assistant.thread.errorCodes.launch_credentials_unavailable.body)
})

// A route that raises with a dict detail ({message, kind}: Saved connections Test and Connect on an SSH
// row) showed the whole JSON body instead of its sentence.
const sshTimeout = 'SSH operation to user@ssh.example.test timed out. It will be re-established on the next attempt.'

const sshAuthFailed =
  'SSH authentication to user@ssh.example.test failed. Hermes runs ssh non-interactively (BatchMode), so a key ' +
  'requiring a passphrase or 2FA must be loaded into ssh-agent first. Original error: Permission denied (publickey).'

const objectDetail = (message: string, kind: string) => `502: ${JSON.stringify({ detail: { message, kind } })}`

test.each([
  ['browser', (body: string) => body],
  ['native IPC', (body: string) => `Error invoking remote method 'hermes:api': Error: ${body}`]
])('a %s error with an object detail toasts its message, not the JSON', (_, wrap) => {
  notifyError(new Error(wrap(objectDetail(sshTimeout, 'timeout'))), 'Test failed')

  expect($notifications.get()[0]).toMatchObject({ message: sshTimeout, detail: undefined })
})

test('a long object-detail message keeps the fallback toast and puts the sentence in Details', () => {
  notifyError(new Error(objectDetail(sshAuthFailed, 'auth-failed')), 'Test failed')

  expect($notifications.get()[0]).toMatchObject({ message: 'Test failed', detail: sshAuthFailed })
})

test('a proxy’s HTML error page toasts as one sentence with no markup detail; other errors keep their detail', () => {
  const page = `502: <!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body>${'<p>origin down</p>'.repeat(30)}</body></html>`
  notifyError(new Error(`Error invoking remote method 'hermes:api': Error: ${page}`), 'Could not duplicate agent')

  const [shown] = $notifications.get()
  expect(shown?.message).toBe(en.notifications.errors.errorPage(502))
  expect(shown?.detail).toBeUndefined()

  const reason = `400: ${'Profile name is reserved by another installation on this machine. '.repeat(4)}`
  notifyError(new Error(reason), 'Could not duplicate agent')
  expect($notifications.get()[0]?.detail).toBe(reason.trim())
})

// A transport failure toasts its plain sentence; the wire text (method, seconds, close code) stays in Details.
test.each([
  ['request timed out after 30s: session.resume', en.notifications.errors.gatewayNoReply],
  ["Error invoking remote method 'hermes:rpc': Error: request timed out after 30s: session.create", en.notifications.errors.gatewayNoReply],
  ['Hermes gateway connection closed', en.notifications.errors.gatewayDisconnected],
  ['Hermes gateway connection changed; reopen the session', en.notifications.errors.gatewayConnectionChanged],
  ['Hermes gateway is not connected', en.notifications.errors.gatewayNotConnected],
  ['Could not connect to Hermes gateway (no WebSocket open within 15000 ms)', en.notifications.errors.gatewayUnreachable]
])('a gateway transport failure (%s) toasts plain words and keeps the wire text in Details', (wire, sentence) => {
  notifyError(new Error(wire), 'Resume failed')

  const [shown] = $notifications.get()
  expect(shown?.message).toBe(sentence)
  expect(shown?.message).not.toMatch(/session\.(resume|create)|\d+s\b|gateway/)
  expect(shown?.detail).toBe(wire.replace(/^Error invoking remote method '[^']+': Error: /, ''))
})

test('a typed transport failure is named by its kind, not by matching its text', () => {
  notifyError(new GatewayTransportError('restarting', 'anything at all'), 'Could not create a new session')

  expect(lastMessage()).toBe(en.notifications.errors.gatewayRestarting)
})

const WRAPPER = "Error invoking remote method 'hermes:api': Error: "
const wrappedErrorOf = (bytes: number) => WRAPPER + 'x'.repeat(bytes - WRAPPER.length)

test.each([
  ['just below', MAX_ERROR_TEXT_BYTES - 1],
  ['at', MAX_ERROR_TEXT_BYTES]
])('an error %s the size limit is unwrapped and kept in Details', (_, bytes) => {
  const wire = wrappedErrorOf(bytes)
  notifyError(new Error(wire), 'Could not save')

  expect($notifications.get()[0]).toMatchObject({ message: 'Could not save', detail: wire.slice(WRAPPER.length) })
})

test.each([
  ['just above the size limit', wrappedErrorOf(MAX_ERROR_TEXT_BYTES + 1)],
  ['short enough in characters but not in bytes', 'é'.repeat(MAX_ERROR_TEXT_BYTES / 2 + 1)],
  ['of 1 MB made of repeated wrappers', `${`${WRAPPER}a`.repeat(20_000)}\nx`],
  ['too large that also names a storage code', `${wrappedErrorOf(MAX_ERROR_TEXT_BYTES)} {"code": "disk_full"}`]
])('an error %s toasts one generic sentence and none of its text', (_, wire) => {
  notifyError(new Error(wire), 'Could not save')
  notifyError(wire, 'Could not save')
  notifyError({ message: wire, name: 'GatewayReauthRequiredError', needsOauthLogin: true }, 'Could not save')

  const shown = $notifications.get()
  expect(shown).toHaveLength(3)

  for (const toast of shown) {
    expect(toast).toMatchObject({ title: 'Could not save', message: en.notifications.errors.tooLarge })
    expect(toast.detail).toBeUndefined()
    expect(toast.action).toBeUndefined()
  }
})

// The redesign's toasts; the classic shell keeps every error until it is closed.
const inRedesign = () => providePortalPresentation(atom(true))

test('the same error again replaces itself and is counted; one that differs in anything stays its own', () => {
  inRedesign()
  const failure = { kind: 'error', message: 'Same thing', title: 'Oops' } as const
  notify(failure)
  notify({ ...failure, detail: 'another cause' })
  notify(failure)
  // Work that is lost waits; the same words about something harmless close. Neither takes the other's place.
  notify({ ...failure, durationMs: 0 })
  notify(failure)

  expect($notifications.get().map(item => [item.detail, item.closesAfterMs === undefined, item.count])).toEqual([
    [undefined, false, 3],
    [undefined, true, undefined],
    ['another cause', false, undefined]
  ])

  // Another agent, or another page, is another error, and Ask Hermes keeps each.
  clearNotifications()
  notify({ ...failure, owner: { connectionId: null, profile: 'one' } })
  notify({ ...failure, owner: { connectionId: null, profile: 'two' } })
  window.location.hash = '#/settings'
  notify({ ...failure, owner: { connectionId: null, profile: 'two' } })
  window.location.hash = ''
  expect($notifications.get().map(item => [item.origin?.owner.profile, item.origin?.path])).toEqual([
    ['two', '/settings'],
    ['two', '/'],
    ['one', '/']
  ])
})

test.each(['action', 'secondaryAction', 'onDismiss'] as const)(
  'two agents or chats that report the same keep their own %s; only a shared id replaces',
  callback => {
    inRedesign()
    const ran: string[] = []

    const report = (who: string, id?: string) => {
      const run = () => void ran.push(who)

      return notify({
        id,
        kind: 'error',
        message: 'Restart failed',
        [callback]: callback === 'onDismiss' ? run : { label: 'Retry', onClick: run }
      })
    }

    report('first')
    report('second')

    for (const item of $notifications.get()) {
      if (callback === 'onDismiss') {
        dismissNotification(item.id)
      } else {
        item[callback]?.onClick()
      }
    }

    expect(ran).toEqual(['second', 'first'])

    clearNotifications()
    report('first', 'restart')
    report('second', 'restart')
    expect($notifications.get()).toHaveLength(1)
  }
)

test.each([
  ['a full disk', 'write failed: No space left on device'],
  ['a sign-in', '401: {"detail":"expired"}'],
  ['a payment', '402: {"detail":"no credits"}'],
  ['a missing model', 'No inference provider configured. Run `hermes model`.']
])('%s waits for the person however it was raised', (_, message) => {
  inRedesign()
  vi.useFakeTimers()
  notify({ durationMs: 5_000, kind: 'warning', message })
  notifyError(new Error(message), 'Could not send')
  vi.advanceTimersByTime(120_000)
  vi.useRealTimers()

  expect($notifications.get().map(item => item.closesAfterMs)).toEqual([undefined, undefined])
})
