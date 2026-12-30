// @vitest-environment jsdom
import { beforeEach, expect, test } from 'vitest'

import {
  type AgentNoticePayload,
  clearAgentNotice,
  nativeNoticeInput,
  noticeToToast,
  showAgentNotice,
  splitMeta,
  usageFraction
} from './agent-notices'
import { $notifications, clearNotifications } from './notifications'
import { $routeRequest } from './recovery-requests'

function usage(overrides: Partial<AgentNoticePayload> = {}): AgentNoticePayload {
  return {
    key: 'credits.usage',
    kind: 'sticky',
    level: 'info',
    text: "• You've used $110.00 of your $220.00 cap",
    ...overrides
  }
}

beforeEach(() => {
  clearNotifications()
})

// ── noticeToToast: the whole mapping contract ────────────────────────────────

test('a pending plugin update keeps the reason and command behind Details, without granting consent', () => {
  const text =
    'Plugin update for notes needs your review; nothing was changed. Run `hermes plugins update notes` in a terminal. ' +
    "(Updating 'notes' to 104633df adds hooks: on_tool_start. Confirm to continue.)"
  const notice = { key: 'startup-warning.12345678', level: 'warn', text }
  expect(noticeToToast(notice)?.action).toBeUndefined()
  const toast = noticeToToast(notice, { connectionId: 'remote', profile: 'research' })

  expect(toast?.message).toBe('Plugin update for notes needs your review; nothing was changed.')
  expect(toast?.detail).toContain('104633df adds hooks: on_tool_start')
  expect(toast?.detail).toContain('hermes plugins update notes')
  expect(noticeToToast({ key: 'other', text })?.message).toBe(text)
  toast?.action?.onClick()
  expect($routeRequest.get()?.path).toBe(
    '/settings?agentProfile=research&connection=remote&panel=capabilities&tab=plugins'
  )
})

test('a profile-pinned plugin warning keeps the profile and still gets Details', () => {
  const text =
    'Plugin update for notes needs your review; nothing was changed. ' +
    'Run `hermes -p writer plugins update notes` in a terminal. ' +
    "(Updating 'notes' to 104633df adds hooks: on_tool_start. Confirm to continue.)"
  const notice = { key: 'startup-warning.12345679', level: 'warn', text }
  const toast = noticeToToast(notice, { connectionId: 'remote', profile: 'writer' })

  expect(toast?.message).toBe('Plugin update for notes needs your review; nothing was changed.')
  expect(toast?.detail).toContain('hermes -p writer plugins update notes')
  expect(toast?.detail).toContain('104633df adds hooks: on_tool_start')
  expect(toast?.action).toBeDefined()
})

test('identical plugin warnings keep one navigation action per backend until cleared', () => {
  const notice = {
    key: 'startup-warning.01234567',
    text: 'Plugin update for a needs your review; nothing was changed. Run `hermes plugins update a` in a terminal. (New hook)'
  }
  const owner = (connectionId: string) => ({
    agent: { connectionId, profile: 'default' }, backend: connectionId, sessionId: 'one'
  })
  for (const id of ['local', 'remote', 'local']) {
    showAgentNotice(notice, owner(id))
  }
  expect($notifications.get()).toHaveLength(2)
  clearAgentNotice(notice.key, { scope: 'account', owner: owner('local') })
  expect($notifications.get()).toHaveLength(1)
  $notifications.get()[0]?.action?.onClick()
  expect($routeRequest.get()?.path).toContain('connection=remote')
  clearAgentNotice(notice.key)
  expect($notifications.get()).toHaveLength(0)
})

test('drops a notice with no text', () => {
  expect(noticeToToast(undefined)).toBeNull()
  expect(noticeToToast({ text: '' })).toBeNull()
  expect(noticeToToast({ text: '   ' })).toBeNull()
})

test('level maps to toast kind (warn → warning)', () => {
  expect(noticeToToast(usage({ level: 'info' }))?.kind).toBe('info')
  expect(noticeToToast(usage({ level: 'warn' }))?.kind).toBe('warning')
  expect(noticeToToast(usage({ level: 'error' }))?.kind).toBe('error')
  expect(noticeToToast(usage({ level: 'success' }))?.kind).toBe('success')
})

test('unknown / missing level falls back to info', () => {
  expect(noticeToToast({ text: 'x', level: 'bogus' })?.kind).toBe('info')
  expect(noticeToToast({ text: 'x' })?.kind).toBe('info')
})

test('sticky notices never auto-dismiss', () => {
  expect(noticeToToast(usage({ kind: 'sticky' }))?.durationMs).toBe(0)
})

test('ttl notice carries its ttl_ms as the duration', () => {
  const toast = noticeToToast({
    key: 'credits.restored',
    kind: 'ttl',
    level: 'success',
    text: '✓ restored',
    ttl_ms: 8000
  })

  expect(toast?.durationMs).toBe(8000)
})

test('ttl notice without a usable ttl_ms defers to notify()’s default', () => {
  expect(noticeToToast({ text: 'x', kind: 'ttl' })?.durationMs).toBeUndefined()
  expect(noticeToToast({ text: 'x', kind: 'ttl', ttl_ms: 0 })?.durationMs).toBeUndefined()
})

test('the notice key is the toast id, falling back to id', () => {
  expect(noticeToToast(usage({ key: 'credits.usage' }))?.id).toBe('credits.usage')
  expect(noticeToToast({ text: 'x', id: 'n1', key: undefined })?.id).toBe('n1')
})

test('the leading severity glyph is stripped from the toast message', () => {
  // The toast renders a kind icon, so the message must not double up on a glyph.
  expect(noticeToToast(usage())?.message).toBe("You've used $110.00 of your $220.00 cap")
  expect(noticeToToast(usage({ level: 'error', text: '✕ Credit access paused' }))?.message).toBe('Credit access paused')
  expect(noticeToToast(usage({ level: 'success', text: '✓ Credit access restored' }))?.message).toBe(
    'Credit access restored'
  )
})

test('the trailing "· detail" is split off as a secondary meta line, not inlined', () => {
  // Detail-carrying notices split on the first ` · `.
  const paused = noticeToToast({
    key: 'credits.depleted',
    level: 'error',
    text: '✕ Credit access paused · run /billing topup to top up'
  })

  expect(paused?.message).toBe('Credit access paused')
  expect(paused?.meta).toBe('run /billing topup to top up')

  // grant_spent carries a `· detail` tail too.
  const grant = noticeToToast({ key: 'credits.grant_spent', level: 'info', text: '• Grant spent · $12.00 top-up left' })
  expect(grant?.message).toBe('Grant spent')
  expect(grant?.meta).toBe('$12.00 top-up left')

  // The usage line has no middot → whole line is the message, no meta.
  const plain = noticeToToast(usage())
  expect(plain?.message).toBe("You've used $110.00 of your $220.00 cap")
  expect(plain?.meta).toBeUndefined()
})

test('splitMeta splits on the first space-middot-space only', () => {
  // Interior middots after the first split stay in the meta.
  expect(splitMeta('a · b · c')).toEqual(['a', 'b · c'])
})

// ── noticeAccent: severity color ramp keyed off $used / $cap ─────────────────

test('usageFraction derives $used / $cap from the notice text', () => {
  expect(usageFraction("You've used $15.00 of your $20.00 cap")).toBeCloseTo(0.75)
  expect(usageFraction("You've used $198.00 of your $220.00 cap")).toBeCloseTo(0.9)
  // Fewer than two amounts, or a zero cap → no fraction.
  expect(usageFraction('Grant spent')).toBeNull()
  expect(usageFraction("You've used $5.00 of your $0.00 cap")).toBeNull()
  expect(usageFraction(undefined)).toBeNull()
})

// ── show / clear: rendered through the notifications store ────────────────────

test('showAgentNotice renders a toast; empty text is a no-op', () => {
  showAgentNotice(usage())
  expect($notifications.get()).toHaveLength(1)
  expect($notifications.get()[0]?.id).toBe('credits.usage')

  showAgentNotice({ text: '' })
  expect($notifications.get()).toHaveLength(1)
})

test('re-emitting the same key replaces the toast instead of stacking (50→75→90)', () => {
  showAgentNotice(usage({ level: 'info', text: "• You've used $10.00 of your $20.00 cap" }))
  showAgentNotice(usage({ level: 'warn', text: "⚠ You've used $15.00 of your $20.00 cap" }))
  showAgentNotice(usage({ level: 'warn', text: "⚠ You've used $18.00 of your $20.00 cap" }))

  const toasts = $notifications.get().filter(item => item.id === 'credits.usage')
  expect(toasts).toHaveLength(1)
  expect(toasts[0]?.message).toBe("You've used $18.00 of your $20.00 cap")
  expect(toasts[0]?.kind).toBe('warning')
})

test('clearAgentNotice dismisses only the matching key', () => {
  showAgentNotice(usage())
  showAgentNotice({ key: 'credits.depleted', kind: 'sticky', level: 'error', text: '✕ paused' })
  expect($notifications.get()).toHaveLength(2)

  clearAgentNotice('credits.usage')
  const ids = $notifications.get().map(item => item.id)
  expect(ids).toContain('credits.depleted')
  expect(ids).not.toContain('credits.usage')

  clearAgentNotice(undefined)
  expect($notifications.get()).toHaveLength(1)
})

// ── nativeNoticeInput: only the urgent credit pair breaks through the OS ──────

test('only credits.depleted and credits.restored map to a native notification', () => {
  expect(nativeNoticeInput(usage({ key: 'credits.usage' }), 'Credits')).toBeNull()
  expect(nativeNoticeInput(usage({ key: 'credits.grant_spent' }), 'Credits')).toBeNull()
  expect(nativeNoticeInput({ text: 'x', key: undefined }, 'Credits')).toBeNull()
  expect(nativeNoticeInput({ text: '', key: 'credits.depleted' }, 'Credits')).toBeNull()
})

test('the urgent pair maps to a global native input carrying the text as its body', () => {
  const depleted = nativeNoticeInput(
    { key: 'credits.depleted', kind: 'sticky', level: 'error', text: '✕ Credit access paused · run /billing topup to top up' },
    'Credits'
  )

  expect(depleted).toEqual({
    body: '✕ Credit access paused · run /billing topup to top up',
    global: true,
    kind: 'credits',
    title: 'Credits'
  })

  const restored = nativeNoticeInput(
    { key: 'credits.restored', kind: 'ttl', level: 'success', text: '✓ Credit access restored', ttl_ms: 8000 },
    'Credits'
  )

  expect(restored?.kind).toBe('credits')
  expect(restored?.body).toBe('✓ Credit access restored')
})

// ── a window plan's limit line: the error card says it, not a toast ──────────

test("a window plan's limit line is no toast, but still an OS notification", () => {
  const limit: AgentNoticePayload = {
    key: 'credits.window_limit',
    kind: 'sticky',
    level: 'error',
    text: "✕ You've hit your daily limit · resets 15:56 · /billing topup to add credits"
  }

  expect(noticeToToast(limit)).toBeNull()
  showAgentNotice(limit)
  expect($notifications.get()).toHaveLength(0)
  expect(nativeNoticeInput(limit, 'Hermes credits')?.body).toBe(limit.text)
})

// ── a window plan's 90% heads-up (credits.window.<id>) ───────────────────────

test('the 90% heads-up is an orange ttl toast, replaced in place per allowance', () => {
  const headsUp: AgentNoticePayload = {
    key: 'credits.window.week',
    kind: 'ttl',
    level: 'warn',
    text: '⚠ 91% of your weekly limit used · resets Thu 09:00',
    ttl_ms: 10_000
  }

  const toast = noticeToToast(headsUp)

  expect(toast?.accentColor).toBe('var(--ui-orange)')
  expect(toast?.message).toBe('91% of your weekly limit used')
  expect(toast?.id).toBe('credits.window.week')
  // A heads-up, not an alarm: no OS notification.
  expect(nativeNoticeInput(headsUp, 'Hermes credits')).toBeNull()
})
