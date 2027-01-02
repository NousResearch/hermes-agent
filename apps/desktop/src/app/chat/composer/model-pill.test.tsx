import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { useContext } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatBarState } from '@/app/chat/composer/types'
import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { ModelMenuCloseContext } from '@/app/shell/model-menu-panel'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { onReleaseTypingFocus } from '@/components/ui/keyboard-first'
import { registry } from '@/contrib/registry'
import { formatModelPillLabel } from '@/lib/model-status-label'
import { $touchPointer } from '@/lib/touch-interaction'
import { composerSpeed } from '@/store/composer-speed'
import {
  $activeSessionId,
  setCurrentFastMode,
  setCurrentModel,
  setCurrentModelSource,
  setCurrentServiceTier
} from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { COMPOSER_AREAS, type ComposerModelPillContext, type ComposerModelPillProvider } from './contrib'
import { requestModelMenuToggle } from './focus'
import { ModelPill } from './model-pill'
import { RICH_INPUT_SLOT } from './rich-editor'

const modelState = (over: Partial<ChatBarState['model']> = {}): ChatBarState['model'] => ({
  canSwitch: true,
  model: 'gpt-6',
  provider: 'openai',
  ...over
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  setCurrentFastMode(false)
  setCurrentModel('')
  setCurrentModelSource('')
  setCurrentServiceTier('')
  $shellChoice.set(null)
  $touchPointer.set(false)
})

// #62055: a manual composer pick is sticky and silently overrides the
// Settings → Model default for every NEW chat. The pill must say so.
/** The name the pill shows, read across the two parts it is made of. */
const shownName = () => screen.getByTestId('model-pill').querySelector('.portal-composer-model-name')?.textContent

describe('ModelPill pinned-override badge', () => {
  it('stays quiet when the composer reflects the profile default', () => {
    setCurrentModel('google/gemma-4-26b-a4b-it:free')
    setCurrentModelSource('default')
    $activeSessionId.set(null)

    render(<ModelPill disabled={false} model={modelState()} />)

    expect(screen.queryByTestId('model-pinned-dot')).toBeNull()
  })

  it('stays quiet on a live session (footer shows that session, not the pin)', () => {
    setCurrentModel('deepseek/deepseek-v4-flash')
    setCurrentModelSource('manual')
    $activeSessionId.set('live-1')

    render(<ModelPill disabled={false} model={modelState()} />)

    expect(screen.queryByTestId('model-pinned-dot')).toBeNull()
  })

  it('shows the pin dot on a draft running a manual pick, in both render paths', () => {
    setCurrentModel('deepseek/deepseek-v4-flash')
    setCurrentModelSource('manual')
    $activeSessionId.set(null)

    // Fallback (no live menu) path.
    const { unmount } = render(
      <ModelPill disabled={false} model={modelState({ model: 'deepseek/deepseek-v4-flash' })} />
    )

    expect(screen.getByTestId('model-pinned-dot')).toBeTruthy()
    unmount()

    // Live-menu (dropdown) path.
    render(
      <ModelPill
        disabled={false}
        model={modelState({ model: 'deepseek/deepseek-v4-flash', modelMenuContent: <div /> })}
      />
    )
    expect(screen.getByTestId('model-pinned-dot')).toBeTruthy()
  })
})

function MenuChoice() {
  const close = useContext(ModelMenuCloseContext)

  return <button onClick={() => close?.()}>Choose model</button>
}

it.each([false, true])('keeps the current model readable in the compact touch picker (live menu: %s)', liveMenu => {
  $touchPointer.set(true)
  render(
    <ModelPill
      compact
      disabled={false}
      model={modelState({ model: 'gpt-6.1-sol-900k', modelMenuContent: liveMenu ? <MenuChoice /> : undefined })}
    />
  )

  const picker = screen.getByRole('button')
  expect(picker.textContent).toContain('GPT-6.1-sol')
  expect(picker.className).toMatch(/\bmin-w-0\b/)
  expect(picker.className).toMatch(/\bshrink\b/)
})

it('keeps the non-touch compact picker icon-only', () => {
  render(<ModelPill compact disabled={false} model={modelState({ model: 'gpt-6.1-sol-900k' })} />)

  expect(screen.getByRole('button').textContent).toBe('')
})

it('does not keep a stale compact touch label while its model is unknown', () => {
  $touchPointer.set(true)
  const { rerender } = render(<ModelPill compact disabled={false} model={modelState({ model: 'gpt-6.1-sol-900k' })} />)

  rerender(<ModelPill compact disabled={false} model={modelState({ model: '' })} />)

  expect(screen.queryByText('GPT-6.1-sol')).toBeNull()
})

it('returns to the exact caret or backward selection after the model menu closes', async () => {
  const surface = document.createElement('div')
  surface.dataset.composerTarget = 'main'
  const editor = document.createElement('div')
  editor.dataset.slot = RICH_INPUT_SLOT
  editor.contentEditable = 'true'
  editor.tabIndex = 0
  editor.textContent = 'before and after'
  surface.append(editor)
  document.body.append(surface)

  try {
    render(<ModelPill disabled={false} model={modelState({ modelMenuContent: <MenuChoice /> })} />)

    for (const [anchor, focus] of [
      [3, 3],
      [10, 4]
    ]) {
      editor.focus()
      window.getSelection()!.setBaseAndExtent(editor.firstChild!, anchor, editor.firstChild!, focus)
      await act(async () => {
        requestModelMenuToggle()
        await new Promise(resolve => setTimeout(resolve, 0))
      })
      const choice = await screen.findByText('Choose model')
      choice.focus()
      window.getSelection()!.removeAllRanges()
      fireEvent.click(choice)
      await waitFor(() => expect(document.activeElement).toBe(editor))
      expect(window.getSelection()!.anchorOffset).toBe(anchor)
      expect(window.getSelection()!.focusOffset).toBe(focus)
    }
  } finally {
    surface.remove()
  }
})

describe('ModelPill per-surface model label', () => {
  it.each([false, true])(
    'shows the chat-bar model even when the primary global differs (compact touch: %s)',
    compact => {
      $touchPointer.set(compact)
      setCurrentModel('primary/model')
      $activeSessionId.set('primary-runtime')

      const tileView: SessionView = {
        kind: 'tile',
        $awaitingResponse: atom(false),
        $busy: atom(false),
        $cwd: atom(''),
        $fast: atom(false),
        $lastVisibleIsUser: atom(false),
        $messages: atom([]),
        $messagesEmpty: atom(true),
        $model: atom('tile/claude-sonnet'),
        $provider: atom('anthropic'),
        $reasoningEffort: atom('high'),
        $reasoningEffortPending: atom(false),
        $reasoningEffortWire: atom(''),
        $runtimeId: atom('tile-runtime'),
        $storedId: atom('stored-tile'),
        $transcriptStoredId: atom('stored-tile'),
        $turnStartedAt: atom<number | null>(null)
      }

      render(
        <SessionViewProvider value={tileView}>
          <ModelPill
            compact={compact}
            disabled={false}
            model={modelState({ model: 'tile/claude-sonnet', provider: 'anthropic', modelMenuContent: <div /> })}
          />
        </SessionViewProvider>
      )

      expect(shownName()).toBe('Sonnet')
      expect(screen.queryByText(/primary/i)).toBeNull()
    }
  )
})

// #172952: how much of a name is painted is checked in a browser (webapp-composer-model-name.spec.ts);
// here, which names have a limit, where one is split and that nothing of it is lost.
describe('ModelPill name', () => {
  const partsOf = (model: string) => {
    setCurrentModel(model)
    const view = render(<ModelPill disabled={false} model={modelState({ model })} />)
    const label = screen.getByTestId('model-pill').querySelector('.portal-composer-model-name')
    const [start, ending] = [...(label?.children ?? [])].map(part => part.textContent ?? '')

    view.unmount()

    return { ending, start }
  }

  it('gives a name its own ending, so two versions of one model differ in the pill', () => {
    const family = 'NemoChonk-Nano-95B-A7B-Preview-OO4e-Mtp-Instruct-256k'

    for (const [version, ending] of [
      ['Reasoning', 'Reasoning'],
      ['Reasoning-v2', 'Reasoning V2'],
      ['Rev3', '256k Rev3']
    ]) {
      const parts = partsOf(`${family}-${version}`)

      expect(parts.ending).toBe(ending)
      expect(parts.start + parts.ending).toBe(formatModelPillLabel(`${family}-${version}`))
    }

    // An unbroken id has no word to start at.
    expect(partsOf(`${'a'.repeat(33)}v2`).ending).toBe('aaaav2')
  })

  it('limits names over 32 letters, and counts a Chinese or Japanese letter as two', () => {
    const limited = (model: string) => {
      setCurrentModel(model)
      const view = render(<ModelPill disabled={false} model={modelState({ model })} />)
      const label = screen.getByTestId('model-pill').querySelector('.portal-composer-model-name')!
      const found = label.className.includes('max-w-')

      view.unmount()

      return found
    }

    expect(limited('a'.repeat(32))).toBe(false)
    expect(limited('a'.repeat(33))).toBe(true)
    expect(limited('通'.repeat(16))).toBe(false)
    expect(limited('通'.repeat(17))).toBe(true)
    expect(limited('モ'.repeat(17))).toBe(true)
  })

  it('keeps the joined shapes of an unbroken Arabic name', () => {
    const { ending, start } = partsOf('نموذجطويلجدابدونمسافات')

    expect(start.endsWith('\u200d')).toBe(true)
    expect(ending.startsWith('\u200d')).toBe(true)
  })

  it('keeps the full name in the accessible name and tooltip when the live menu is unavailable', async () => {
    const longModel = 'a'.repeat(33)
    setCurrentModel(longModel)
    $activeSessionId.set(null)

    render(<ModelPill disabled={false} model={modelState({ model: longModel })} />)

    const pill = screen.getByTestId('model-pill')
    expect(pill.getAttribute('aria-label')).toContain(longModel)
    fireEvent.pointerMove(pill, { pointerType: 'mouse' })
    expect((await screen.findByRole('tooltip')).textContent).toContain(longModel)
  })
})

// The `composer.modelPill` slot: a provider may override the pill's LABEL
// (compact reasoning label, custom naming) while the pill keeps its chrome,
// pin dot, and menu. A declining provider leaves the core label untouched.
describe('ModelPill label providers', () => {
  const disposers: Array<() => void> = []

  afterEach(() => {
    disposers.splice(0).forEach(dispose => dispose())
  })

  const register = (label: ComposerModelPillProvider['label'], id = 'pill-label') =>
    disposers.push(
      registry.register({
        area: COMPOSER_AREAS.modelPill,
        data: { label } satisfies ComposerModelPillProvider,
        id,
        source: 'disk'
      })
    )

  it('renders a provider-supplied label, and the core label once the provider declines', () => {
    setCurrentModel('deepseek/deepseek-v4-flash')

    const label = vi.fn(
      ({ model, reasoningEffort }: ComposerModelPillContext) => `${model} · ${reasoningEffort || 'none'}`
    )

    register(label)

    const { unmount } = render(
      <ModelPill disabled={false} model={modelState({ model: 'deepseek/deepseek-v4-flash' })} />
    )

    expect(screen.getByTestId('model-pill').textContent).toContain('deepseek/deepseek-v4-flash · none')
    expect(label).toHaveBeenCalled()
    unmount()

    // Non-touch compact mode renders only the chevron. Providers are skipped
    // in either compact layout; touch shows the core model name instead.
    label.mockClear()

    const compactRender = render(
      <ModelPill compact disabled={false} model={modelState({ model: 'deepseek/deepseek-v4-flash' })} />
    )

    expect(label).not.toHaveBeenCalled()
    compactRender.unmount()

    $touchPointer.set(true)

    const touchCompactRender = render(
      <ModelPill compact disabled={false} model={modelState({ model: 'deepseek/deepseek-v4-flash' })} />
    )

    expect(label).not.toHaveBeenCalled()
    expect(screen.getByRole('button').textContent).toContain(formatModelPillLabel('deepseek/deepseek-v4-flash'))
    touchCompactRender.unmount()
    $touchPointer.set(false)

    // Declining provider: the override text is gone, the core label is back.
    disposers.splice(0).forEach(dispose => dispose())
    register(() => null)

    render(<ModelPill disabled={false} model={modelState({ model: 'deepseek/deepseek-v4-flash' })} />)

    expect(screen.queryByText(/· none/)).toBeNull()
    expect(shownName()).toBe(formatModelPillLabel('deepseek/deepseek-v4-flash', { fastMode: false }))
  })

  it('falls through on throw and on a non-string return; the first string wins and later providers are not asked', () => {
    setCurrentModel('deepseek/deepseek-v4-flash')

    register(() => {
      throw new Error('broken provider')
    }, 'broken')
    // A non-string (object/array/number) is not a label: rendering it would
    // throw inside ModelPill (no error boundary there) and blank the composer.
    register(() => ({ text: 'object label' }) as unknown as string, 'wrong-type')
    register(() => 'first wins', 'first')
    const second = vi.fn(() => 'second loses')
    register(second, 'second')

    render(<ModelPill disabled={false} model={modelState({ model: 'deepseek/deepseek-v4-flash' })} />)

    expect(shownName()).toBe('first wins')
    expect(second).not.toHaveBeenCalled()
  })
})

describe('ModelPill speed-tier gating', () => {
  it('omits Ultrafast when a live session reports fast=false for an unsupported model', () => {
    $activeSessionId.set('live-gemini')
    setCurrentFastMode(false)
    setCurrentServiceTier('ultrafast')

    render(<ModelPill disabled={false} model={modelState({ model: 'gemini-4-neon', provider: 'gemini' })} />)

    expect(shownName()).toBe('Gemini 4 Neon')
    expect(screen.queryByText(/Ultrafast/)).toBeNull()
  })

  it('omits Ultrafast on a draft before model capabilities load', () => {
    $activeSessionId.set(null)
    composerSpeed.set('ultrafast')

    render(<ModelPill disabled={false} model={modelState({ model: 'gemini-4-neon', provider: 'gemini' })} />)

    expect(shownName()).toBe('Gemini 4 Neon')
    expect(screen.queryByText(/Ultrafast/)).toBeNull()
    composerSpeed.set('')
  })

  it('shows Ultrafast when both fastMode and ultrafast support are true', () => {
    $activeSessionId.set('live-codex')
    setCurrentFastMode(true)
    setCurrentServiceTier('ultrafast')

    render(
      <ModelPill
        disabled={false}
        model={modelState({
          model: 'openai/gpt-6.1-sol',
          provider: 'openai-codex',
          supportsFast: true,
          supportsUltrafast: true
        })}
      />
    )

    expect(shownName()).toBe('GPT-6.1-sol · Ultrafast')
  })
})

// A `-900k` pick is the base model with the larger window: the pill names the base and chips the window.
describe('ModelPill on a large-context pick', () => {
  it('shows the base model label plus the account budget chip, never the raw -900k id', () => {
    render(<ModelPill disabled={false} model={modelState({ contextWindow: 872_000, model: 'gpt-6.2-sol-900k' })} />)

    expect(screen.getByTestId('model-pill-context').textContent).toBe('872K')
    expect(shownName()).toBe(formatModelPillLabel('gpt-6.2-sol'))
    expect(screen.queryByText(/900k/i)).toBeNull()
  })
})

describe('ModelPill Portal single-caret rule and floating surface hook (HADESK-532)', () => {
  it('hides the caret on ModelPill in Portal when ReasoningPill is available and restores it in model-only mode or Classic', () => {
    $shellChoice.set(true)

    const { unmount } = render(
      <ModelPill
        disabled={false}
        model={modelState({
          modelMenuContent: <div />,
          reasoningMenuContent: <div />,
          supportsReasoning: true
        })}
      />
    )

    const withEffort = screen.getByTestId('model-pill')

    // Hidden by CSS, not dropped: the narrow lane folds Effort into `…` and shows this caret again.
    expect(withEffort.getAttribute('data-caret-hidden')).toBe('true')
    expect(withEffort.querySelector('.portal-composer-pill-caret')).toBeTruthy()
    unmount()

    // Model-only mode (effort unavailable): ModelPill keeps its caret.
    const modelOnly = render(
      <ModelPill
        disabled={false}
        model={modelState({
          modelMenuContent: <div />,
          reasoningMenuContent: <div />,
          supportsReasoning: false
        })}
      />
    )

    expect(screen.getByTestId('model-pill').getAttribute('data-caret-hidden')).toBeNull()
    expect(screen.getByTestId('model-pill').querySelector('.portal-composer-pill-caret')).toBeTruthy()
    modelOnly.unmount()

    // Classic shell: untouched, always keeps its caret even when effort is available.
    $shellChoice.set(false)
    render(
      <ModelPill
        disabled={false}
        model={modelState({
          modelMenuContent: <div />,
          reasoningMenuContent: <div />,
          supportsReasoning: true
        })}
      />
    )

    expect(screen.getByTestId('model-pill').getAttribute('data-caret-hidden')).toBeNull()
    expect(screen.getByTestId('model-pill').querySelector('.portal-composer-pill-caret')).toBeTruthy()
  })
})

// A keep-alive tab stays MOUNTED while hidden, so an open composer menu must
// not outlive its pane: the portal would sit over the newly fronted tab and,
// once the trigger loses layout under a cover, anchor at the viewport corner.
describe('ModelPill keep-alive pane visibility', () => {
  const panePill = (visible: boolean) => (
    <>
      <VisibleComposerSurface />
      <PaneVisibleContext.Provider value={visible}>
        <ModelPill disabled={false} model={modelState({ modelMenuContent: <MenuChoice /> })} />
      </PaneVisibleContext.Provider>
    </>
  )

  it('closes an open menu when its pane hides, without returning focus to the hidden pill', async () => {
    const { rerender } = render(panePill(true))

    await act(async () => {
      requestModelMenuToggle()
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(await screen.findByText('Choose model')).toBeTruthy()

    rerender(panePill(false))

    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    expect(screen.queryByText('Choose model')).toBeNull()
    expect(window.document.activeElement).not.toBe(screen.getByTestId('model-pill'))
  })

  it('ignores both the hotkey and a click while its pane is hidden', async () => {
    // The event still resolves to a visible surface: this is the tab-switch
    // case where the fronted tab and the hidden one share the `main` target.
    render(
      <>
        <VisibleComposerSurface />
        <div data-pane-hidden>
          <PaneHiddenModelPill />
        </div>
      </>
    )

    const hiddenPill = screen.getByTestId('model-pill')

    await act(async () => {
      requestModelMenuToggle()
      await new Promise(resolve => setTimeout(resolve, 0))
    })
    fireEvent.click(hiddenPill)

    expect(screen.queryByRole('menu')).toBeNull()
    expect(screen.queryByText('Choose model')).toBeNull()
  })

  it('does not latch open when clicked while hidden and later revealed', () => {
    const view = render(
      <PaneVisibleContext.Provider value={false}>
        <ModelPill disabled={false} model={modelState({ modelMenuContent: <MenuChoice /> })} />
      </PaneVisibleContext.Provider>
    )

    fireEvent.click(screen.getByTestId('model-pill'))
    expect(screen.queryByRole('menu')).toBeNull()

    view.rerender(
      <PaneVisibleContext.Provider value={true}>
        <ModelPill disabled={false} model={modelState({ modelMenuContent: <MenuChoice /> })} />
      </PaneVisibleContext.Provider>
    )

    expect(screen.queryByRole('menu')).toBeNull()
  })
})

function VisibleComposerSurface() {
  return <div data-composer-target="main" />
}

function PaneHiddenModelPill() {
  return (
    <PaneVisibleContext.Provider value={false}>
      <ModelPill disabled={false} model={modelState({ modelMenuContent: <MenuChoice /> })} />
    </PaneVisibleContext.Provider>
  )
}

describe('ModelPill forced close', () => {
  it('does not hand typing focus back when a closed pill becomes disabled', () => {
    const released = vi.fn()
    const stop = onReleaseTypingFocus(released)

    try {
      const view = render(
        <PaneVisibleContext.Provider value={true}>
          <ModelPill disabled={false} model={modelState({ modelMenuContent: <MenuChoice /> })} />
        </PaneVisibleContext.Provider>
      )

      view.rerender(
        <PaneVisibleContext.Provider value={true}>
          <ModelPill disabled model={modelState({ modelMenuContent: <MenuChoice /> })} />
        </PaneVisibleContext.Provider>
      )

      expect(released).not.toHaveBeenCalled()
    } finally {
      stop()
    }
  })
})
