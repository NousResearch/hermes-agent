import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { KeybindSettings } from '@/app/settings/keybind-settings'
import type { HermesConnection } from '@/global'
import type { HermesGateway } from '@/hermes'
import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'
import { $busyInputConfig, type BusyInputMode, busyInputOwnerKey } from '@/store/busy-input-mode'
import { setSessionCompacting } from '@/store/compaction'
import { mainComposerScope } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import {
  $capture,
  $comboIndex,
  beginCapture,
  bindingsFor,
  clearBinding,
  endCapture,
  reachableCombo,
  resetAllBindings,
  resetBinding,
  setBinding
} from '@/store/keybinds'
import { $replyTargets, setReplyTarget } from '@/store/reply-target'
import { $connection, $gatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import { placeCaretAtEnd } from './test-utils'

import { ChatBar } from './index'

vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() }) }))

const MODES = ['queue', 'steer', 'interrupt'] as const
const onSteer = vi.fn(async (_text: string, _mode?: string) => true)
const onSubmit = vi.fn(async (_text: string) => true)
const onCancel = vi.fn()
const pin = vi.fn()
const initial = { connection: $connection.get(), gateway: $gatewayState.get(), shell: $shellChoice.get() }

const pairs = [['/new', 'Start a new session']]
const gateway = {
  request: async () => ({ categories: [{ name: 'Session', pairs }], pairs, items: [] })
} as unknown as HermesGateway

interface Parts {
  ChatBar: typeof ChatBar
  KeybindSettings: typeof KeybindSettings
  useKeybinds: typeof useKeybinds
}

interface Props {
  busy?: boolean
  settings?: boolean
  gateway?: HermesGateway
  parts?: Parts
}

function Harness({ busy = true, settings = false, gateway, parts }: Props) {
  const {
    ChatBar: Bar,
    KeybindSettings: Settings,
    useKeybinds: useGlobalKeys
  } = parts ?? {
    ChatBar,
    KeybindSettings,
    useKeybinds
  }
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })
  useGlobalKeys({
    archiveSelectedSession: vi.fn(),
    openNewSessionTab: vi.fn(),
    requestGateway: vi.fn(async () => ({}) as never),
    startFreshSession: vi.fn(),
    toggleCommandCenter: vi.fn(),
    toggleSelectedPin: pin
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <I18nProvider configClient={null} initialLocale="en">
        {settings ? (
          <Settings />
        ) : (
          <Bar
            busy={busy}
            disabled={false}
            gateway={gateway ?? null}
            onCancel={onCancel}
            onSteer={onSteer}
            onSubmit={onSubmit}
            queueSessionKey="chat"
            sessionId="chat"
            state={{
              model: { canSwitch: false, model: '', provider: '' },
              tools: { enabled: false, label: '' },
              voice: { enabled: false, active: false }
            }}
          />
        )}
      </I18nProvider>
    </AssistantRuntimeProvider>
  )
}

const mount = (props: Props = {}) =>
  render(
    <MemoryRouter>
      <Harness {...props} />
    </MemoryRouter>
  )
const policy = (mode: BusyInputMode) =>
  $busyInputConfig.set({ owner: busyInputOwnerKey('', 'default'), connection: $connection.get(), mode })
const editor = () => window.document.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
const flush = () => act(() => new Promise<void>(resolve => setTimeout(resolve, 30)))
const queued = () => getQueuedPrompts('chat').map(entry => entry.text)
const MOD_ENTER = { key: 'Enter', code: 'Enter', ctrlKey: true }
const MOD_U = { key: 'u', code: 'KeyU', ctrlKey: true, altKey: true }

async function type(text: string) {
  await act(async () => {
    editor().focus()
    editor().textContent = text
    placeCaretAtEnd(editor())
    fireEvent.input(editor())
    fireEvent.keyUp(editor(), { key: text.at(-1) })
  })
  await flush()
}

/** True when the key was consumed. */
async function press(init: KeyboardEventInit = MOD_ENTER, target: Element = editor()) {
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init })
  await act(async () => void target.dispatchEvent(event))
  await flush()

  return event.defaultPrevented
}

function bind(mode: BusyInputMode, combo = 'mod+enter') {
  act(() => {
    clearBinding('composer.queue')
    setBinding(`composer.${mode}`, [combo])
  })
}

const outcome = () => [...queued().map(text => `queue:${text}`), ...onSteer.mock.calls.map(c => `${c[1]}:${c[0]}`)]

beforeEach(() => {
  vi.clearAllMocks()
  $gatewayState.set('open')
  $shellChoice.set(false)
  policy('interrupt')
})

afterEach(() => {
  cleanup()
  resetAllBindings()
  endCapture()
  setSessionCompacting('chat', false)
  $connection.set(initial.connection)
  onSubmit.mockImplementation(async () => true)
  $queuedPromptsBySession.set({})
  $replyTargets.set({})
  $busyInputConfig.set(null)
  $gatewayState.set(initial.gateway)
  $shellChoice.set(initial.shell)
  mainComposerScope.clear()
  localStorage.clear()
})

it('queues on Ctrl+Enter by default and leaves Enter to the policy', async () => {
  mount()
  await type('one')
  await press()
  await type('two')
  await press({ key: 'Enter', code: 'Enter' })
  expect(outcome()).toEqual(['queue:one', 'interrupt:two'])
})

it.each(MODES.flatMap(mode => MODES.map(saved => [mode, saved] as const)))(
  'Ctrl+Enter bound to %s ignores the %s policy',
  async (mode, saved) => {
    policy(saved)
    bind(mode)
    mount()
    // Not flushed to React state: the shortcut reads the live editor.
    editor().textContent = 'now'
    expect(await press()).toBe(true)
    expect(outcome()).toEqual([`${mode}:now`])
    expect(composerPlainText(editor())).toBe('')
  }
)

it.each(MODES)('%s is consumed and sends nothing while idle or empty', async mode => {
  bind(mode, 'mod+alt+u')
  const view = mount({ busy: false })
  await type('later')
  expect(await press(MOD_U)).toBe(true)
  expect(await press()).toBe(true)
  expect(composerPlainText(editor())).toBe('later')
  view.rerender(
    <MemoryRouter>
      <Harness />
    </MemoryRouter>
  )
  await type('')
  await press(MOD_U)
  expect([outcome(), onSubmit.mock.calls, onCancel.mock.calls]).toEqual([[], [], []])
})

it.each([
  ['steer', 'attach', []],
  ['interrupt', 'attach', [['advance']]],
  ['steer', 'quote', []],
  ['interrupt', 'quote', []]
] as const)('%s with %s falls back like Enter', async (mode, kind, cancels) => {
  policy('queue')
  bind(mode)
  mount()
  act(() => {
    if (kind === 'attach') {
      mainComposerScope.add({ id: 'a', kind: 'url', label: 'a', refText: '@url:https://example.com' })
    } else {
      setReplyTarget('chat', { author: 'assistant', excerpt: 'earlier', messageId: 'm1' })
    }
  })
  await type('see this')
  await press()
  const [entry] = getQueuedPrompts('chat')
  expect(entry.text).toBe('see this')
  expect(kind === 'attach' ? entry.attachments.length : entry.replyTo?.messageId).toBe(kind === 'attach' ? 1 : 'm1')
  expect(onCancel.mock.calls).toEqual(cancels)
  expect(onSteer).not.toHaveBeenCalled()
})

it('leaves IME and an open completion list alone, and saves a queued edit', async () => {
  bind('steer')
  mount({ gateway })
  await type('draft')
  await press({ ...MOD_ENTER, isComposing: true })
  await press({ ...MOD_ENTER, keyCode: 229 })
  await type('/')
  await vi.waitFor(() => expect(window.document.querySelector('[role="listbox"] button')).not.toBeNull(), {
    timeout: 5000
  })
  await press({ key: 'ArrowDown', code: 'ArrowDown' })
  await press()
  expect(composerPlainText(editor())).toContain('/new')
  await type('')
  act(() => void enqueueQueuedPrompt('chat', { attachments: [], text: 'old' }))
  await press({ key: 'ArrowUp', code: 'ArrowUp' })
  await type('edited')
  await press()
  expect(outcome()).toEqual(['queue:edited'])
  expect(onSubmit).not.toHaveBeenCalled()
})

it('follows rebinding, clearing and reset, and runs one action per chord', async () => {
  mount()
  act(() => setBinding('composer.steer', ['mod+enter']))
  expect($comboIndex.get().get('mod+enter')).toEqual(['composer.steer', 'composer.queue'])
  await type('a')
  await press()
  bind('steer', 'mod+alt+u')
  await type('b')
  expect(await press()).toBe(true)
  await press(MOD_U)
  act(() => resetBinding('composer.queue'))
  await type('c')
  await press()
  expect(outcome()).toEqual(['queue:c', 'steer:a', 'steer:b'])
})

it('never runs through the global dispatcher', async () => {
  bind('steer', 'mod+alt+u')
  mount()
  Object.defineProperty(editor(), 'isContentEditable', { value: true })
  await type('a')
  expect(await press(MOD_U, window.document.body)).toBe(false)
  act(() => setBinding('session.togglePin', ['mod+alt+u']))
  expect(await press(MOD_U, window.document.body)).toBe(true)
  expect(pin).toHaveBeenCalledTimes(1)
  await press(MOD_U)
  expect([outcome(), pin.mock.calls.length]).toEqual([['steer:a'], 1])
  act(() => {
    clearBinding('composer.steer')
    resetBinding('composer.queue')
    setBinding('session.togglePin', ['mod+enter'])
  })
  await type('b')
  await press()
  expect([outcome(), pin.mock.calls.length]).toEqual([['steer:a'], 2])
})

it('records, refuses and flags shortcuts in Settings', async () => {
  mount({ settings: true })
  const row = (label: string) => within(screen.getByText(label).parentElement!)
  const steer = row(en.keybinds.actions['composer.steer'])
  expect(row(en.composer.redirect).getByLabelText(en.keybinds.rebind)).toBeTruthy()
  fireEvent.click(steer.getByLabelText(en.keybinds.rebind))
  for (const init of [
    { key: 'Enter', code: 'Enter' },
    { key: 'Enter', code: 'Enter', shiftKey: true },
    { key: 'a', code: 'KeyA' }
  ]) {
    await press(init, window.document.body)
    expect(steer.getByRole('alert')).toBeTruthy()
  }
  await press({ key: 'Escape', code: 'Escape' }, window.document.body)
  expect(bindingsFor('composer.steer')).toEqual([])
  fireEvent.click(steer.getByLabelText(en.keybinds.rebind))
  await press(MOD_ENTER, window.document.body)
  expect(steer.getByTitle(en.keybinds.conflictWith(en.keybinds.actions['composer.queue']))).toBeTruthy()
  fireEvent.click(steer.getByLabelText(en.keybinds.reset))
  expect(bindingsFor('composer.steer')).toEqual([])
})

it.each([
  [false, 'steer'],
  [true, 'steer'],
  [false, 'interrupt'],
  [true, 'queue']
] as const)('shows the bound key in tooltips and help (redesign %s, %s)', async (redesign, mode) => {
  const label = { steer: en.composer.steer, interrupt: en.composer.redirect, queue: en.composer.queueMessage }[mode]
  $shellChoice.set(redesign)
  bind(mode, 'mod+alt+u')
  mount()
  await type('?')
  expect(screen.getByText(en.keybinds.actions[`composer.${mode}`])).toBeTruthy()
  expect(screen.queryByText(en.keybinds.actions[mode === 'steer' ? 'composer.queue' : 'composer.steer'])).toBeNull()
  await type('a')
  fireEvent.pointerMove(screen.getByLabelText(label), { pointerType: 'mouse' })
  expect((await screen.findByRole('tooltip')).textContent).toContain('Ctrl+Alt+U')
})

it('shows no key for an unassigned action', async () => {
  mount()
  await type('a')
  fireEvent.pointerMove(screen.getByLabelText(en.composer.steer), { pointerType: 'mouse' })
  expect((await screen.findByRole('tooltip')).textContent).toBe(en.composer.steer)
})

it('leaves an AltGr character to the editor and keeps Ctrl+Alt+Enter', async () => {
  bind('steer', 'mod+alt+e')
  act(() => setBinding('composer.queue', ['mod+alt+enter']))
  mount()
  await type('price 5')
  const chord = { code: 'KeyE', ctrlKey: true, altKey: true }
  expect(await press({ ...chord, key: '€', modifierAltGraph: true })).toBe(false)
  expect(await press({ ...chord, key: 'Dead', modifierAltGraph: true })).toBe(false)
  expect([outcome(), composerPlainText(editor())]).toEqual([[], 'price 5'])
  await press({ ...chord, key: 'e' })
  await type('next')
  await press({ ...MOD_ENTER, altKey: true, modifierAltGraph: true })
  expect(outcome()).toEqual(['queue:next', 'steer:price 5'])
})

it.each([false, true])('shows no busy shortcut on Stop (compacting %s)', async compacting => {
  policy('queue')
  setSessionCompacting('chat', compacting)
  mount()
  await type('')
  fireEvent.pointerMove(screen.getByLabelText(en.composer.stop), { pointerType: 'mouse' })
  expect((await screen.findByRole('tooltip')).textContent).toBe(`${en.composer.stop}↵`)
})

it('records the numpad Enter as Enter for these shortcuts only', async () => {
  const numpad = { ...MOD_ENTER, code: 'NumpadEnter' }
  mount({ settings: true })
  fireEvent.click(
    within(screen.getByText(en.keybinds.actions['composer.steer']).parentElement!).getByLabelText(en.keybinds.rebind)
  )
  await press(numpad, window.document.body)
  expect(bindingsFor('composer.steer')).toEqual(['mod+enter'])
  const before = bindingsFor('session.togglePin')
  act(() => beginCapture('session.togglePin'))
  await press(numpad, window.document.body)
  expect([bindingsFor('session.togglePin'), $capture.get()]).toEqual([before, 'session.togglePin'])
})

it('sends once while the shortcut is held and the server has not answered', async () => {
  $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
  onSubmit.mockImplementation(() => new Promise<boolean>(() => {}))
  mount()
  await type('once')
  await press()
  expect(await press({ ...MOD_ENTER, repeat: true })).toBe(true)
  expect(onSubmit).toHaveBeenCalledTimes(1)
})

const steerRow = () => within(screen.getByText(en.keybinds.actions['composer.steer']).parentElement!)

it('refuses to record an AltGr character and still records Ctrl+Alt+Enter', async () => {
  mount({ settings: true })
  fireEvent.click(steerRow().getByLabelText(en.keybinds.rebind))
  const altGr = { ctrlKey: true, altKey: true, modifierAltGraph: true }
  await press({ ...altGr, key: '€', code: 'KeyE' }, window.document.body)
  expect([bindingsFor('composer.steer'), $capture.get()]).toEqual([[], 'composer.steer'])
  expect(steerRow().getByRole('alert').textContent).toBe(en.keybinds.composerComboRefused)
  await press({ ...MOD_ENTER, ...altGr }, window.document.body)
  expect(bindingsFor('composer.steer')).toEqual(['mod+alt+enter'])
  act(() => beginCapture('session.togglePin'))
  await press({ ...altGr, key: '€', code: 'KeyE' }, window.document.body)
  expect(bindingsFor('session.togglePin')).toEqual(['mod+alt+e'])
})

it('shows the hint of a shortcut on Ctrl+L, which wins over focusing the composer', async () => {
  bind('steer', 'mod+l')
  mount()
  await type('a')
  await press({ key: 'l', code: 'KeyL', ctrlKey: true })
  expect(outcome()).toEqual(['steer:a'])
  await type('?')
  expect(screen.queryByText(en.keybinds.actions['composer.steer'])).not.toBeNull()
  await type('b')
  fireEvent.pointerMove(screen.getByLabelText(en.composer.steer), { pointerType: 'mouse' })
  expect((await screen.findByRole('tooltip')).textContent).toContain('Ctrl+L')
})

it('keeps the hint of another action whose key a busy shortcut shares', async () => {
  bind('steer', 'mod+b')
  expect(reachableCombo('view.toggleSidebar')).toBe('mod+b')
  act(() => setBinding('session.togglePin', ['mod+b']))
  mount()
  await press({ key: 'b', code: 'KeyB', ctrlKey: true }, window.document.body)
  expect([reachableCombo('session.togglePin'), pin.mock.calls.length]).toEqual(['mod+b', 1])
  expect(reachableCombo('view.toggleSidebar')).toBeUndefined()
})

it('on macOS refuses the Control forms of undo, redo and send queued, and runs what it records', async () => {
  Object.defineProperty(navigator, 'platform', { configurable: true, value: 'MacIntel' })
  vi.resetModules()

  try {
    const mac = await import('@/store/keybinds')
    const { IS_MAC } = await import('@/lib/keybinds/combo')
    const { useKeybinds: useMacKeybinds } = await import('@/app/hooks/use-keybinds')
    const { KeybindSettings: MacSettings } = await import('@/app/settings/keybind-settings')
    const { ChatBar: MacChatBar } = await import('./index')
    const session = await import('@/store/session')
    const busyInput = await import('@/store/busy-input-mode')
    expect(IS_MAC).toBe(true)
    session.$gatewayState.set('open')
    busyInput.$busyInputConfig.set({
      owner: busyInput.busyInputOwnerKey('', 'default'),
      connection: session.$connection.get(),
      mode: 'queue'
    })
    const show = (settings: boolean) =>
      render(
        <MemoryRouter>
          <Harness
            parts={{ ChatBar: MacChatBar, KeybindSettings: MacSettings, useKeybinds: useMacKeybinds }}
            settings={settings}
          />
        </MemoryRouter>
      )
    const chord = (key: string, held: KeyboardEventInit = { ctrlKey: true }) => ({
      key,
      code: `Key${key.toUpperCase()}`,
      ...held
    })
    const shift = { ctrlKey: true, shiftKey: true }
    const chords = [
      chord('z'),
      chord('y'),
      chord('Z', shift),
      chord('K', shift),
      chord('K', { metaKey: true, shiftKey: true }),
      chord('z', { ctrlKey: true, metaKey: true }),
      chord('u')
    ]
    const [recorded, ran]: string[][] = [[], []]

    for (const init of chords) {
      act(() => mac.clearBinding('composer.steer'))
      show(true)
      fireEvent.click(steerRow().getByLabelText(en.keybinds.rebind))
      await press(init, window.document.body)
      const [combo] = mac.bindingsFor('composer.steer')

      if (!combo) {
        expect(steerRow().getByRole('alert')).toBeTruthy()
        act(() => mac.endCapture())
      }

      cleanup()

      if (combo) {
        recorded.push(combo)
        onSteer.mockClear()
        show(false)
        await type('a')
        await press(init)
        ran.push(...onSteer.mock.calls.map(() => combo))
        cleanup()
      }
    }

    expect({ recorded, ran }).toEqual({ recorded: ['ctrl+u'], ran: ['ctrl+u'] })
  } finally {
    Reflect.deleteProperty(navigator, 'platform')
    vi.resetModules()
  }
}, 30000)
