import { describe, expect, it, vi } from 'vitest'

import {
  createQuickEntryShortcut,
  createQuickEntrySubmitRelay,
  DEFAULT_QUICK_ENTRY_SHORTCUT,
  type GlobalShortcutLike,
  parseQuickEntryShortcut,
  parseQuickEntrySubmit,
  QUICK_ENTRY_MAX_ATTACHMENTS,
  quickEntryWindowBounds,
  sanitizeQuickEntryAttachments,
  sanitizeQuickEntrySettings
} from './quick-entry'

describe('quick-entry submit ack relay', () => {
  it('ignores an ack for a stale correlation id', async () => {
    const relay = createQuickEntrySubmitRelay({ onSuccess: vi.fn(), timeoutMs: 1000 })
    let correlationId = ''
    let settled = false

    const pending = relay
      .begin(id => {
        correlationId = id
      })
      .then(() => {
        settled = true
      })

    relay.acknowledge('qe-stale', { ok: true })
    await Promise.resolve()

    expect(settled).toBe(false)
    expect(relay.pendingCount()).toBe(1)
    relay.acknowledge(correlationId, { ok: false })
    await pending
    expect(relay.pendingCount()).toBe(0)
  })

  it('resolves an unacknowledged submit as an unknown, non-retryable timeout and keeps it reconcilable', async () => {
    vi.useFakeTimers()
    const relay = createQuickEntrySubmitRelay({ onSuccess: vi.fn(), timeoutMs: 15000 })
    const pending = relay.begin(vi.fn())

    await vi.advanceTimersByTimeAsync(15000)

    await expect(pending).resolves.toMatchObject({ code: 'timeout', ok: false, retryable: false })
    expect(relay.pendingCount()).toBe(0)
    expect(relay.reconcilableCount()).toBe(1)
    vi.useRealTimers()
  })

  it('reconciles a late success through onLateResult without hiding the window', async () => {
    vi.useFakeTimers()
    const onSuccess = vi.fn()
    const onLateResult = vi.fn()
    const relay = createQuickEntrySubmitRelay({ onLateResult, onSuccess, timeoutMs: 15000 })
    let correlationId = ''

    const pending = relay.begin(id => {
      correlationId = id
    })

    await vi.advanceTimersByTimeAsync(15000)
    await pending
    relay.acknowledge(correlationId, { ok: true })

    expect(onLateResult).toHaveBeenCalledTimes(1)
    expect(onLateResult).toHaveBeenCalledWith(correlationId, { ok: true })
    expect(onSuccess).not.toHaveBeenCalled()
    expect(relay.reconcilableCount()).toBe(0)
    vi.useRealTimers()
  })

  it('reconciles a late failure through onLateResult', async () => {
    vi.useFakeTimers()
    const onLateResult = vi.fn()
    const relay = createQuickEntrySubmitRelay({ onLateResult, onSuccess: vi.fn(), timeoutMs: 15000 })
    let correlationId = ''

    const pending = relay.begin(id => {
      correlationId = id
    })

    await vi.advanceTimersByTimeAsync(15000)
    await pending
    relay.acknowledge(correlationId, { code: 'submit-failed', ok: false })

    expect(onLateResult).toHaveBeenCalledTimes(1)
    expect(relay.reconcilableCount()).toBe(0)
    vi.useRealTimers()
  })

  it('ignores a duplicate late ack', async () => {
    vi.useFakeTimers()
    const onLateResult = vi.fn()
    const relay = createQuickEntrySubmitRelay({ onLateResult, onSuccess: vi.fn(), timeoutMs: 15000 })
    let correlationId = ''

    const pending = relay.begin(id => {
      correlationId = id
    })

    await vi.advanceTimersByTimeAsync(15000)
    await pending
    relay.acknowledge(correlationId, { ok: true })
    relay.acknowledge(correlationId, { ok: true })

    expect(onLateResult).toHaveBeenCalledTimes(1)
    expect(relay.reconcilableCount()).toBe(0)
    vi.useRealTimers()
  })

  it('runs hide and primary focus only after an ok acknowledgement', async () => {
    const events: string[] = []

    const relay = createQuickEntrySubmitRelay({
      onSuccess: () => events.push('hide-primary-show-focus'),
      timeoutMs: 1000
    })

    let correlationId = ''

    const pending = relay.begin(id => {
      correlationId = id
      events.push('forward')
    })

    relay.acknowledge(correlationId, { ok: false })
    await expect(pending).resolves.toMatchObject({ ok: false })
    expect(events).toEqual(['forward'])

    let okCorrelationId = ''

    const okPending = relay.begin(id => {
      okCorrelationId = id
      events.push('forward-ok')
    })

    relay.acknowledge(okCorrelationId, { ok: true })
    await expect(okPending).resolves.toMatchObject({ ok: true })
    expect(events).toEqual(['forward', 'forward-ok', 'hide-primary-show-focus'])
  })
})

function fakeGlobalShortcut(options: { register?: boolean; taken?: string[] } = {}) {
  const held = new Set(options.taken ?? [])

  const globalShortcut: GlobalShortcutLike = {
    isRegistered: vi.fn((accelerator: string) => held.has(accelerator)),
    register: vi.fn((accelerator: string) => {
      if (options.register === false) {
        return false
      }

      held.add(accelerator)

      return true
    }),
    unregister: vi.fn((accelerator: string) => void held.delete(accelerator))
  }

  return { globalShortcut, held }
}

describe('parseQuickEntryShortcut', () => {
  it('normalizes casing, aliases, and modifier order', () => {
    expect(parseQuickEntryShortcut('cmdorctrl+shift+space')).toEqual({
      accelerator: 'CommandOrControl+Shift+Space',
      ok: true
    })
    expect(parseQuickEntryShortcut('  Shift + CTRL + k ')).toEqual({ accelerator: 'Control+Shift+K', ok: true })
    expect(parseQuickEntryShortcut('Alt+f5')).toEqual({ accelerator: 'Alt+F5', ok: true })
    expect(parseQuickEntryShortcut('Meta+/')).toEqual({ accelerator: 'Super+/', ok: true })
  })

  it('collapses duplicate modifiers', () => {
    expect(parseQuickEntryShortcut('Ctrl+Control+Shift+J')).toEqual({ accelerator: 'Control+Shift+J', ok: true })
  })

  it('requires a modifier so a global bind cannot swallow a bare key', () => {
    expect(parseQuickEntryShortcut('K')).toEqual({ ok: false, reason: 'no-modifier' })
    expect(parseQuickEntryShortcut('Space')).toEqual({ ok: false, reason: 'no-modifier' })
  })

  it('requires exactly one non-modifier key', () => {
    expect(parseQuickEntryShortcut('Shift+Control')).toEqual({ ok: false, reason: 'no-key' })
    expect(parseQuickEntryShortcut('Shift+A+B')).toEqual({ ok: false, reason: 'invalid-key' })
    expect(parseQuickEntryShortcut('A+Shift')).toEqual({ ok: false, reason: 'invalid-modifier' })
  })

  it('rejects empty, junk, and the reserved Escape key', () => {
    expect(parseQuickEntryShortcut('')).toEqual({ ok: false, reason: 'empty' })
    expect(parseQuickEntryShortcut('   ')).toEqual({ ok: false, reason: 'empty' })
    expect(parseQuickEntryShortcut(null)).toEqual({ ok: false, reason: 'empty' })
    expect(parseQuickEntryShortcut('Ctrl+NotAKey')).toEqual({ ok: false, reason: 'invalid-key' })
    // Escape hides the window; binding it globally would make it un-toggleable.
    expect(parseQuickEntryShortcut('Ctrl+Escape')).toEqual({ ok: false, reason: 'reserved' })
  })

  it('accepts the shipped default unchanged', () => {
    expect(parseQuickEntryShortcut(DEFAULT_QUICK_ENTRY_SHORTCUT)).toEqual({
      accelerator: DEFAULT_QUICK_ENTRY_SHORTCUT,
      ok: true
    })
  })
})

describe('sanitizeQuickEntrySettings', () => {
  it('defaults to enabled with the default shortcut', () => {
    expect(sanitizeQuickEntrySettings(undefined)).toEqual({ enabled: true, shortcut: DEFAULT_QUICK_ENTRY_SHORTCUT })
    expect(sanitizeQuickEntrySettings('not an object')).toEqual({
      enabled: true,
      shortcut: DEFAULT_QUICK_ENTRY_SHORTCUT
    })
  })

  it('keeps an explicit disable and normalizes a stored shortcut', () => {
    expect(sanitizeQuickEntrySettings({ enabled: false, shortcut: 'alt+j' })).toEqual({
      enabled: false,
      shortcut: 'Alt+J'
    })
  })

  it('falls back to the default when the stored shortcut is unusable', () => {
    expect(sanitizeQuickEntrySettings({ enabled: true, shortcut: 'Q' })).toEqual({
      enabled: true,
      shortcut: DEFAULT_QUICK_ENTRY_SHORTCUT
    })
  })

  it('treats a non-boolean enabled as off (only `true` opts in once present)', () => {
    expect(sanitizeQuickEntrySettings({ enabled: 'yes' }).enabled).toBe(false)
  })
})

describe('createQuickEntryShortcut', () => {
  it('registers the normalized accelerator when enabled', () => {
    const { globalShortcut } = fakeGlobalShortcut()
    const onTrigger = vi.fn()
    const controller = createQuickEntryShortcut(globalShortcut, onTrigger)

    const state = controller.apply({ enabled: true, shortcut: 'cmdorctrl+shift+space' })

    expect(state).toEqual({ error: null, registered: true, shortcut: 'CommandOrControl+Shift+Space' })
    expect(globalShortcut.register).toHaveBeenCalledWith('CommandOrControl+Shift+Space', onTrigger)
    expect(controller.current()).toEqual(state)
  })

  it('never registers while the setting is disabled', () => {
    const { globalShortcut } = fakeGlobalShortcut()
    const controller = createQuickEntryShortcut(globalShortcut, vi.fn())

    const state = controller.apply({ enabled: false, shortcut: DEFAULT_QUICK_ENTRY_SHORTCUT })

    expect(globalShortcut.register).not.toHaveBeenCalled()
    expect(state).toEqual({ error: null, registered: false, shortcut: DEFAULT_QUICK_ENTRY_SHORTCUT })
  })

  it('releases the old accelerator before registering a new one', () => {
    const { globalShortcut, held } = fakeGlobalShortcut()
    const controller = createQuickEntryShortcut(globalShortcut, vi.fn())

    controller.apply({ enabled: true, shortcut: 'Alt+J' })
    controller.apply({ enabled: true, shortcut: 'Alt+K' })

    expect(globalShortcut.unregister).toHaveBeenCalledWith('Alt+J')
    expect(held.has('Alt+J')).toBe(false)
    expect(held.has('Alt+K')).toBe(true)
  })

  it('turning the feature off releases the live accelerator', () => {
    const { globalShortcut, held } = fakeGlobalShortcut()
    const controller = createQuickEntryShortcut(globalShortcut, vi.fn())

    controller.apply({ enabled: true, shortcut: 'Alt+J' })
    const off = controller.apply({ enabled: false, shortcut: 'Alt+J' })

    expect(globalShortcut.unregister).toHaveBeenCalledWith('Alt+J')
    expect(held.size).toBe(0)
    expect(off.registered).toBe(false)
    expect(off.error).toBeNull()
  })

  it("surfaces 'taken' when another app already owns the chord", () => {
    const { globalShortcut } = fakeGlobalShortcut({ taken: ['Alt+J'] })
    const controller = createQuickEntryShortcut(globalShortcut, vi.fn())

    const state = controller.apply({ enabled: true, shortcut: 'alt+j' })

    expect(globalShortcut.register).not.toHaveBeenCalled()
    expect(state).toEqual({ error: 'taken', registered: false, shortcut: 'Alt+J' })
  })

  it("surfaces 'taken' when the OS refuses the registration", () => {
    const { globalShortcut } = fakeGlobalShortcut({ register: false })
    const controller = createQuickEntryShortcut(globalShortcut, vi.fn())

    expect(controller.apply({ enabled: true, shortcut: 'Alt+J' })).toEqual({
      error: 'taken',
      registered: false,
      shortcut: 'Alt+J'
    })
  })

  it("surfaces 'invalid' for an unusable shortcut without asking the OS", () => {
    const { globalShortcut } = fakeGlobalShortcut()
    const controller = createQuickEntryShortcut(globalShortcut, vi.fn())

    expect(controller.apply({ enabled: true, shortcut: 'J' })).toEqual({
      error: 'invalid',
      registered: false,
      shortcut: 'J'
    })
    expect(globalShortcut.register).not.toHaveBeenCalled()
  })

  it('survives a throwing globalShortcut', () => {
    const globalShortcut: GlobalShortcutLike = {
      isRegistered: () => false,
      register: () => {
        throw new Error('x11 grab failed')
      },
      unregister: () => {}
    }

    const controller = createQuickEntryShortcut(globalShortcut, vi.fn())

    expect(controller.apply({ enabled: true, shortcut: 'Alt+J' }).error).toBe('taken')
  })

  it('dispose releases the accelerator and is idempotent', () => {
    const { globalShortcut, held } = fakeGlobalShortcut()
    const controller = createQuickEntryShortcut(globalShortcut, vi.fn())

    controller.apply({ enabled: true, shortcut: 'Alt+J' })
    controller.dispose()
    controller.dispose()

    expect(globalShortcut.unregister).toHaveBeenCalledTimes(1)
    expect(held.size).toBe(0)
    expect(controller.current().registered).toBe(false)
  })
})

describe('quickEntryWindowBounds', () => {
  it('centers horizontally and sits below the top edge of the work area', () => {
    const bounds = quickEntryWindowBounds({ height: 1000, width: 1600, x: 0, y: 0 })

    expect(bounds.width).toBe(640)
    expect(bounds.x).toBe((1600 - 640) / 2)
    expect(bounds.y).toBeGreaterThan(0)
    expect(bounds.y + bounds.height).toBeLessThanOrEqual(1000)
  })

  it('respects a display origin offset (second monitor)', () => {
    const bounds = quickEntryWindowBounds({ height: 900, width: 1440, x: 1600, y: -200 })

    expect(bounds.x).toBe(1600 + (1440 - 640) / 2)
    expect(bounds.y).toBeGreaterThanOrEqual(-200)
  })

  it('stays inside a tiny work area', () => {
    const bounds = quickEntryWindowBounds({ height: 120, width: 320, x: 0, y: 0 })

    expect(bounds.width).toBeLessThanOrEqual(320)
    expect(bounds.height).toBeLessThanOrEqual(120)
    expect(bounds.y + bounds.height).toBeLessThanOrEqual(120)
  })

  it('falls back to the origin without a work area', () => {
    expect(quickEntryWindowBounds()).toEqual({ height: 168, width: 640, x: 0, y: 0 })
  })
})

describe('sanitizeQuickEntryAttachments', () => {
  it('keeps well-formed absolute paths and fills a missing label from the path', () => {
    expect(
      sanitizeQuickEntryAttachments([
        { kind: 'image', label: 'shot.png', path: '/tmp/shot.png' },
        { kind: 'file', path: 'C:\\Users\\me\\notes.md' },
        { kind: 'folder', label: '  ', path: '/Users/me/src/' }
      ])
    ).toEqual([
      { kind: 'image', label: 'shot.png', path: '/tmp/shot.png' },
      { kind: 'file', label: 'notes.md', path: 'C:\\Users\\me\\notes.md' },
      { kind: 'folder', label: 'src', path: '/Users/me/src/' }
    ])
  })

  it('drops malformed, relative, unknown-kind and duplicate entries', () => {
    expect(
      sanitizeQuickEntryAttachments([
        null,
        'a string',
        { kind: 'url', path: '/tmp/a' },
        { kind: 'file', path: 'relative/path.txt' },
        { kind: 'file', path: '/tmp/nul\0byte' },
        { kind: 'file', path: 42 },
        { kind: 'file', path: '/tmp/a' },
        { kind: 'image', path: '/tmp/a' }
      ])
    ).toEqual([{ kind: 'file', label: 'a', path: '/tmp/a' }])
  })

  it('caps the count and ignores a non-array payload', () => {
    const many = Array.from({ length: QUICK_ENTRY_MAX_ATTACHMENTS + 5 }, (_, index) => ({
      kind: 'file',
      path: `/tmp/f${index}`
    }))

    expect(sanitizeQuickEntryAttachments(many)).toHaveLength(QUICK_ENTRY_MAX_ATTACHMENTS)
    expect(sanitizeQuickEntryAttachments(undefined)).toEqual([])
    expect(sanitizeQuickEntryAttachments({ kind: 'file', path: '/tmp/a' })).toEqual([])
  })
})

describe('parseQuickEntrySubmit', () => {
  it('keeps the text-only wire shape and accepts the v1 bare string', () => {
    expect(parseQuickEntrySubmit({ target: 's1', text: '  hi  ' })).toEqual({ target: 's1', text: 'hi' })
    expect(parseQuickEntrySubmit('hello')).toEqual({ target: 'current', text: 'hello' })
  })

  it('accepts an attachment-only prompt and drops invalid attachments', () => {
    expect(
      parseQuickEntrySubmit({
        attachments: [
          { kind: 'image', path: '/tmp/shot.png' },
          { kind: 'file', path: 'relative.txt' }
        ],
        target: 'new',
        text: ''
      })
    ).toEqual({ attachments: [{ kind: 'image', label: 'shot.png', path: '/tmp/shot.png' }], target: 'new', text: '' })
  })

  it('treats a submit with neither text nor valid attachments as empty', () => {
    expect(parseQuickEntrySubmit({ attachments: [{ kind: 'file', path: 'x' }], text: '   ' })).toBeNull()
    expect(parseQuickEntrySubmit('   ')).toBeNull()
    expect(parseQuickEntrySubmit(null)).toBeNull()
  })
})
