// @vitest-environment jsdom
/**
 * A plugin's composer control (`composer.leading` / `composer.actions`) never squishes the single-row
 * pill. The row has room for `+` · field · model/effort/voice/Send and nothing else: a contributed
 * icon pushed the field onto its 6rem floor and truncated the model name to "DeepSeek V4.1 Fla…"
 * (HADESK-626). The card now takes its two-row layout while any such control is mounted, which is
 * the same grown card a wrapped draft gets — the field keeps a row of its own, the tool lane the
 * other — and every contributed control stays a direct, one-click click target.
 */
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { setInterfaceMode } from '@/store/interface-mode'

import { COMPOSER_AREAS } from '../contrib'

import { PortalComposer } from './portal-composer'

function useRuntime() {
  return useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })
}

/** PortalComposerHost's own plumbing is irrelevant here: the layout only reads the two slots. */
function Composer() {
  const runtime = useRuntime()

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <PortalComposer
            announce={() => {}}
            attachments={[]}
            autoSpeak={false}
            busy={false}
            canSteer={false}
            canSubmit
            composing={false}
            conversation={{
              active: false,
              levelStore: atom(0),
              micLevelStore: atom(0),
              muted: false,
              onEnd: vi.fn(),
              onStart: vi.fn(),
              onStopTurn: vi.fn(),
              onToggleMute: vi.fn(),
              status: 'idle',
              wordsStore: atom('')
            }}
            dictation={{
              activity: { elapsedSeconds: 0, levelStore: atom(0), status: 'idle' },
              cancel: vi.fn(),
              status: 'idle',
              stop: vi.fn(),
              stopAndSend: vi.fn()
            }}
            disabled={false}
            editorRef={{ current: null }}
            hasComposerPayload={false}
            input={<div contentEditable data-slot="composer-rich-input" role="textbox" />}
            model={{ canSwitch: false, model: 'deepseek-v4.1-flash', provider: 'deepseek' }}
            onDictate={vi.fn()}
            onInsertText={vi.fn()}
            onOpenUrlDialog={vi.fn()}
            onQueue={vi.fn()}
            onRemoveAttachment={vi.fn()}
            onStartConversation={vi.fn()}
            onSteer={vi.fn()}
            onStop={vi.fn()}
            onToggleAutoSpeak={vi.fn()}
            queuedOverlapsDrawer={false}
            queuedPrompts={[]}
            region={null}
            scopeKey="plugin-controls"
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

let disposers: Array<() => void> = []

function contribute(area: string, id: string) {
  disposers.push(
    registry.register({
      area,
      id,
      render: () => (
        <button aria-label={id} data-testid={`${id}-control`} type="button">
          {id}
        </button>
      )
    })
  )
}

function bodyOf(container: HTMLElement) {
  const body = container.querySelector<HTMLElement>("[data-slot='portal-composer-body']")

  expect(body, 'the composer body mounts').toBeTruthy()

  return body!
}

beforeEach(() => {
  setInterfaceMode('advanced')
})

afterEach(() => {
  cleanup()
  act(() => disposers.forEach(dispose => dispose()))
  disposers = []
})

describe('portal composer with a plugin control (HADESK-626)', () => {
  it('takes the two-row card for a trailing control, keeping the field and the model slot', () => {
    contribute(COMPOSER_AREAS.actions, 'camera')
    const { container } = render(<Composer />)
    const body = bodyOf(container)

    expect(body.hasAttribute('data-expanded')).toBe(true)
    // The control is still the plugin's own button in the tool lane, next to Send/Talk.
    const control = container.querySelector("[data-testid='camera-control']")

    expect(control?.closest("[data-slot='composer-trailing-actions']")).toBeTruthy()
    // The row it shares with the primary circle: nothing was hidden or folded into a menu.
    expect(container.querySelector('.portal-composer-talk')).toBeTruthy()
    // The field and the model pill keep their slots on the card.
    expect(container.querySelector('.portal-composer-field')).toBeTruthy()
    expect(container.querySelector('.portal-composer-model')).toBeTruthy()
  })

  it('takes the two-row card for a leading control too', () => {
    contribute(COMPOSER_AREAS.leading, 'draftroom')
    const { container } = render(<Composer />)

    expect(bodyOf(container).hasAttribute('data-expanded')).toBe(true)
    expect(
      container.querySelector("[data-testid='draftroom-control']")?.closest("[data-slot='composer-leading-actions']")
    ).toBeTruthy()
  })

  it('expands reactively when a plugin registers after mount and keeps expanded until the last control unregisters', () => {
    const { container } = render(<Composer />)
    expect(bodyOf(container).hasAttribute('data-expanded')).toBe(false)

    let disposeFirst: (() => void) | undefined
    let disposeSecond: (() => void) | undefined

    act(() => {
      disposeFirst = registry.register({
        area: COMPOSER_AREAS.leading,
        id: 'lead-btn',
        render: () => <button type="button">lead</button>
      })
      disposeSecond = registry.register({
        area: COMPOSER_AREAS.actions,
        id: 'trail-btn',
        render: () => <button type="button">trail</button>
      })
    })
    expect(bodyOf(container).hasAttribute('data-expanded')).toBe(true)

    act(() => disposeFirst?.())
    expect(bodyOf(container).hasAttribute('data-expanded')).toBe(true)

    act(() => disposeSecond?.())
    expect(bodyOf(container).hasAttribute('data-expanded')).toBe(false)
  })

  it('ignores data-only or disabled contributions in composer areas', () => {
    disposers.push(
      registry.register({ area: COMPOSER_AREAS.actions, id: 'data-only' }),
      registry.register({
        area: COMPOSER_AREAS.leading,
        enabled: false,
        id: 'disabled-btn',
        render: () => <button type="button">disabled</button>
      })
    )

    const { container } = render(<Composer />)
    expect(bodyOf(container).hasAttribute('data-expanded')).toBe(false)
  })
})
