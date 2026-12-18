// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'
import { formatCombo } from '@/lib/keybinds/combo'
import { $composerAttachments } from '@/store/composer'
import { $portalAgentAvatars } from '@/store/portal-agent-avatar'
import { $voiceLiveStatus } from '@/store/voice-live'
import { $wakeWord } from '@/store/wake-word'

import { useComposerActions } from '../../hooks/use-composer-actions'

import { PortalAttachMenu } from './portal-attach-menu'
import { PortalComposerBelowCard } from './portal-composer-below-card'
import { PortalComposerHost } from './portal-composer-host'
import { PortalDictationStrip } from './portal-dictation-strip'
import { PortalPlaceholder } from './portal-placeholder'
import { PortalVoiceOptionsMenu } from './portal-voice-options-menu'
import { PortalVoiceStrip } from './portal-voice-strip'

const WAKE = {
  available: true,
  enabled: false,
  engineFailing: false,
  listening: false,
  notice: '',
  pending: false,
  phrase: 'hey hermes',
  unheard: [],
  unsaved: '',
  unsavedIf: ''
}

const captured = vi.hoisted(() => ({ props: null as null | Record<string, unknown> }))

vi.mock('./portal-composer', () => ({
  PortalComposer: (props: Record<string, unknown>) => {
    captured.props = props

    return <div data-testid="portal-composer" />
  }
}))

function wrap(ui: React.ReactNode) {
  return render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        {ui}
      </I18nProvider>
    </MemoryRouter>
  )
}

beforeEach(() => {
  $wakeWord.set(WAKE)
  $voiceLiveStatus.set(null)
})

afterEach(() => {
  cleanup()
  $composerAttachments.set([])
  Reflect.deleteProperty(window, 'hermesDesktop')
  vi.restoreAllMocks()
})

describe('simplified composer (HADESK-378)', () => {
  it('renders the placeholder as an aria-hidden visual overlay', () => {
    const view = wrap(<PortalPlaceholder animated leaving={null} phrase="Ask Hermes anything" />)
    const overlay = view.container.querySelector('[data-slot="portal-composer-placeholder"]')

    expect(overlay?.getAttribute('aria-hidden')).toBe('true')
    expect(overlay?.textContent?.replace(/\s+/g, ' ').trim()).toBe('Ask Hermes anything')
  })

  it('offers only files/photos + link and the paste hint in Simple', async () => {
    wrap(
      <PortalAttachMenu
        advanced={false}
        disabled={false}
        onInsertText={() => {}}
        onOpenUrlDialog={() => {}}
        onPickFiles={() => {}}
        onPickFolders={() => {}}
      />
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Add files or links' }))
    await screen.findByText('Files and photos')
    expect(screen.getByText('Link')).toBeTruthy()
    expect(screen.queryByText('Folder')).toBeNull()
    expect(screen.getByText(`Drag files or paste (${formatCombo('mod+v')})`)).toBeTruthy()
  })

  it('adds Folder and the directive tip in Advanced', async () => {
    wrap(
      <PortalAttachMenu
        advanced
        disabled={false}
        onInsertText={() => {}}
        onOpenUrlDialog={() => {}}
        onPickFiles={() => {}}
        onPickFolders={() => {}}
      />
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Add files or links' }))
    await screen.findByRole('menuitem', { name: /Folder/ })
    expect(screen.getByText('@ for files, / for commands')).toBeTruthy()
  })

  it.each([false, true])(
    'reaches prompt snippets from the + menu (advanced=%s) and inserts the explainer request',
    async (advanced: boolean) => {
      const onInsertText = vi.fn()

      wrap(
        <PortalAttachMenu
          advanced={advanced}
          disabled={false}
          onInsertText={onInsertText}
          onOpenUrlDialog={() => {}}
          onPickFiles={() => {}}
          onPickFolders={() => {}}
        />
      )

      fireEvent.pointerDown(screen.getByRole('button', { name: 'Add files or links' }))
      fireEvent.click(await screen.findByRole('menuitem', { name: 'Prompt snippets…' }))
      await screen.findByRole('dialog', { name: 'Prompt snippets' })
      fireEvent.click(screen.getByRole('button', { name: /^Interactive request trace/ }))

      expect(onInsertText).toHaveBeenCalledTimes(1)
      expect(onInsertText.mock.calls[0][0]).toContain('```explainer')
      expect(onInsertText.mock.calls[0][0]).toContain('"placement": "inline"')
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    }
  )

  it('attaches picked photos from Files and photos as images and non-images as @file: refs', async () => {
    const selectPaths = vi.fn(async () => ['/client/photo.png', '/workspace/readme.md'])
    const readFileDataUrl = vi.fn(async () => 'data:image/png;base64,cGhvdG8=')

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl, selectPaths }
    })

    function Harness() {
      const composer = useComposerActions({
        activeSessionId: null,
        currentCwd: '/workspace',
        requestGateway: vi.fn()
      })

      return (
        <PortalAttachMenu
          advanced={false}
          disabled={false}
          onInsertText={() => {}}
          onOpenUrlDialog={() => {}}
          onPickFiles={() => void composer.pickContextPaths('file')}
          onPickFilesOrPhotos={() => void composer.pickContextPaths('file', { attachImages: true })}
          onPickFolders={() => void composer.pickContextPaths('folder')}
          onPickImages={() => void composer.pickImages()}
        />
      )
    }

    wrap(<Harness />)
    fireEvent.pointerDown(screen.getByRole('button', { name: 'Add files or links' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: /Files and photos/ }))

    await waitFor(() => expect($composerAttachments.get()).toHaveLength(2))
    expect($composerAttachments.get()).toEqual([
      expect.objectContaining({ kind: 'image', label: 'photo.png', path: '/client/photo.png' }),
      expect.objectContaining({ kind: 'file', label: 'readme.md', refText: '@file:readme.md' })
    ])
  })

  it('one-click dictation strip cancels on × and Escape and exposes stop / stop-and-send', async () => {
    const cancel = vi.fn()
    const stop = vi.fn()
    const send = vi.fn()

    wrap(
      <PortalDictationStrip
        activity={{ elapsedSeconds: 7, levelStore: atom(0.4), status: 'recording' }}
        cancel={cancel}
        onStop={stop}
        onStopAndSend={send}
      />
    )

    expect(screen.getByText('0:07')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Stop dictation' }))
    fireEvent.click(screen.getByRole('button', { name: 'Stop and send' }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel dictation' }))
    expect(stop).toHaveBeenCalledTimes(1)
    expect(send).toHaveBeenCalledTimes(1)
    expect(cancel).toHaveBeenCalledTimes(1)

    fireEvent.keyDown(window, { key: 'Escape' })
    expect(cancel).toHaveBeenCalledTimes(2)
  })

  it('the split ▾ opens voice options as menuitemcheckboxes without any engine picker', async () => {
    wrap(<PortalVoiceOptionsMenu autoSpeak disabled={false} onToggleAutoSpeak={() => {}} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice options' }))
    await waitFor(() => expect(screen.getAllByRole('menuitemcheckbox').length).toBe(2))
    const wake = screen.getByRole('menuitemcheckbox', { name: /Wake word/ })
    expect(wake.getAttribute('aria-checked')).toBe('false')
    expect(wake.querySelector('.sw')).toBeTruthy()
    expect(screen.getByText('Say "Hey Hermes" to start')).toBeTruthy()
    expect(screen.getByRole('menuitemcheckbox', { name: /Read replies aloud/ })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: /Voice settings/ })).toBeTruthy()
    expect(screen.queryByText(/GPT-Live/)).toBeNull()
  })

  it.each([
    ['config has it on', true],
    ['a first enable', false]
  ])('a wake word that could not arm (%s) reads off and says why', async (_case, enabled) => {
    // The microphone refused: nothing listens, so the switch must not claim it does, and the
    // reason replaces the "say the phrase" hint. A first enable fails before config flips on.
    $wakeWord.set({ ...WAKE, enabled, listening: false, notice: 'Requested device not found' })
    wrap(<PortalVoiceOptionsMenu autoSpeak={false} disabled={false} onToggleAutoSpeak={() => {}} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice options' }))
    const wake = await screen.findByRole('menuitemcheckbox', { name: /Wake word/ })

    expect(wake.getAttribute('aria-checked')).toBe('false')
    expect(wake.textContent).toContain('Requested device not found')
    expect(wake.textContent).not.toContain('to start')
  })

  it('a listening ear that cannot hear an agent phrase says which, instead of "say the phrase"', async () => {
    // The keyword model has no pieces for É: Hermes's "Hey José" is never heard. The switch is on
    // (other phrases still work), but it must not stay silent about the deaf one.
    $wakeWord.set({
      ...WAKE,
      enabled: true,
      listening: true,
      unheard: [{ phrase: 'hey josé', profile: 'default', reason: 'cannot_spell' }]
    })
    wrap(<PortalVoiceOptionsMenu autoSpeak={false} disabled={false} onToggleAutoSpeak={() => {}} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice options' }))
    const wake = await screen.findByRole('menuitemcheckbox', { name: /Wake word/ })

    expect(wake.getAttribute('aria-checked')).toBe('true')
    expect(wake.textContent).toContain(
      "The wake model can't recognise 'Hey José' (Hermes); pick a phrase in plain letters"
    )
    expect(wake.textContent).not.toContain('to start')
  })

  it('names a phrase another agent keeps, and an ear that could hear no phrase at all', async () => {
    // a and b both set "hey team": a keeps it, so b is told. Refused outright (nothing hearable),
    // the switch reads off and lists why instead of a bare error.
    $wakeWord.set({
      ...WAKE,
      enabled: true,
      listening: false,
      notice: 'no wake phrase can be heard', // what applyWakeStartResult sets for reason 'unheard'
      unheard: [
        { phrase: 'hey josé', profile: 'default', reason: 'cannot_spell' },
        { phrase: 'hey team', profile: 'b', reason: 'taken_by', taken_by: 'a' }
      ]
    })
    wrap(<PortalVoiceOptionsMenu autoSpeak={false} disabled={false} onToggleAutoSpeak={() => {}} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice options' }))
    const wake = await screen.findByRole('menuitemcheckbox', { name: /Wake word/ })

    expect(wake.getAttribute('aria-checked')).toBe('false')
    expect(wake.textContent).toContain(
      "The wake model can't recognise 'Hey José' (Hermes); pick a phrase in plain letters · 'Hey Team' is also set for b; it opens a"
    )
  })

  it('an ear on for this session only says its enable could not be saved', async () => {
    $wakeWord.set({ ...WAKE, enabled: true, listening: true, unsaved: 'read-only file system' })
    wrap(<PortalVoiceOptionsMenu autoSpeak={false} disabled={false} onToggleAutoSpeak={() => {}} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice options' }))
    const wake = await screen.findByRole('menuitemcheckbox', { name: /Wake word/ })

    expect(wake.getAttribute('aria-checked')).toBe('true')
    expect(wake.textContent).toContain("Wake word is on for now but couldn't be saved: read-only file system")
  })

  it('mounts the voice glow outside the card during Talk and nothing below it', () => {
    const view = wrap(
      <div data-slot="composer-shell">
        <div data-slot="composer-surface" />
        <PortalComposerBelowCard
          conversation={{ levelStore: atom(0.4), muted: false, status: 'listening' }}
          conversationActive
          disabled={false}
          guidedChat={false}
          portal
        />
      </div>
    )

    const card = view.container.querySelector<HTMLElement>("[data-slot='composer-surface']")
    const glow = view.container.querySelector<HTMLElement>("[data-slot='portal-voice-glow']")

    expect(glow).toBeTruthy()
    // The glow is a sibling of the card, never clipped by its overflow; nothing
    // else renders below the card.
    expect(card!.contains(glow)).toBe(false)
    expect(glow!.previousElementSibling).toBe(card)
    expect(view.container.querySelector("[data-slot='portal-composer-simple-row']")).toBeNull()
    expect(view.container.querySelector('.portal-composer-meta')).toBeNull()
  })

  it('End stops the voice conversation through its own callback, and Mute reflects the state', () => {
    const onEnd = vi.fn()
    const onToggleMute = vi.fn()
    const conversation = {
      active: true,
      levelStore: atom(0),
      micLevelStore: atom(0),
      wordsStore: atom(''),
      muted: false,
      onEnd,
      onStart: vi.fn(),
      onStopTurn: vi.fn(),
      onToggleMute,
      status: 'listening' as const
    }

    const view = wrap(<PortalVoiceStrip conversation={conversation} disabled={false} />)
    fireEvent.click(screen.getByRole('button', { name: 'End voice conversation' }))
    expect(onEnd).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole('button', { name: 'Mute microphone' }))
    expect(onToggleMute).toHaveBeenCalledTimes(1)

    view.rerender(
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <PortalVoiceStrip conversation={{ ...conversation, muted: true }} disabled={false} />
        </I18nProvider>
      </MemoryRouter>
    )

    const strip = view.container.querySelector('[data-slot="portal-voice-strip"]')
    expect(strip?.hasAttribute('data-muted')).toBe(true)
    expect(screen.getByRole('button', { name: 'Unmute microphone' }).getAttribute('aria-pressed')).toBe('true')
  })
})

describe('PortalVoiceStrip state and identity', () => {
  const conversation = (status: 'listening' | 'speaking' | 'thinking' | 'transcribing') => ({
    active: true,
    levelStore: atom(0),
    micLevelStore: atom(0),
    wordsStore: atom(''),
    muted: false,
    onEnd: vi.fn(),
    onStart: vi.fn(),
    onStopTurn: vi.fn(),
    onToggleMute: vi.fn(),
    status
  })

  const statusText = (view: ReturnType<typeof wrap>) =>
    view.container.querySelector('[data-slot="portal-voice-status"]')?.textContent

  afterEach(() => $portalAgentAvatars.set({}))

  it('names transcribing and thinking instead of saying the agent is still listening (HADESK-714)', () => {
    expect(statusText(wrap(<PortalVoiceStrip conversation={conversation('listening')} disabled={false} />))).toBe(
      'Hermes is listening…'
    )
    cleanup()
    expect(statusText(wrap(<PortalVoiceStrip conversation={conversation('transcribing')} disabled={false} />))).toBe(
      'Transcribing'
    )
    cleanup()
    expect(statusText(wrap(<PortalVoiceStrip conversation={conversation('thinking')} disabled={false} />))).toBe(
      'Thinking'
    )
    cleanup()
    expect(statusText(wrap(<PortalVoiceStrip conversation={conversation('speaking')} disabled={false} />))).toBe(
      'Hermes is talking…'
    )
  })

  it("shows the remote agent's own avatar, not the same-named local agent's (HADESK-685)", () => {
    $portalAgentAvatars.set({ default: { index: 5 }, 'homelab:default': { index: 77 } })

    const view = wrap(
      <PortalVoiceStrip
        connectionId="homelab"
        conversation={conversation('listening')}
        disabled={false}
        profile="default"
      />
    )

    const orb = view.container.querySelector('[data-slot="portal-voice-strip"] [data-slot="agent-orb"]')
    expect(orb?.getAttribute('data-avatar-index')).toBe('77')
  })
})

describe('PortalComposerHost', () => {
  it('threads endConversation / startConversation into the Portal conversation handlers', async () => {
    const endConversation = vi.fn()
    const startConversation = vi.fn()
    const rawEnd = vi.fn()
    const rawStart = vi.fn()
    const conversation = {
      active: false,
      end: rawEnd,
      levelStore: atom(0),
      micLevelStore: atom(0),
      wordsStore: atom(''),
      muted: false,
      start: rawStart,
      status: 'idle' as const,
      stopTurn: vi.fn(),
      toggleMute: vi.fn()
    }

    render(
      <PortalComposerHost
        announce={() => {}}
        attachments={[]}
        autoSpeak={false}
        busy={false}
        cancelDictation={vi.fn()}
        canSteer={false}
        canSubmit={false}
        cardWaiting={false}
        composing={false}
        conversation={conversation}
        conversationActive={false}
        dictate={vi.fn()}
        disabled={false}
        editorRef={{ current: null }}
        guidedChat={false}
        hasComposerPayload={false}
        input={null}
        model={{ canSwitch: false, model: 'm', provider: 'p' }}
        onEndConversation={endConversation}
        onInsertText={vi.fn()}
        onOpenUrlDialog={vi.fn()}
        onQueue={vi.fn()}
        onStartConversation={startConversation}
        onSteer={vi.fn()}
        onStop={vi.fn()}
        onToggleAutoSpeak={vi.fn()}
        queuedOverlapsDrawer={false}
        queuedPrompts={[]}
        region={null}
        scopeKey="s"
        stopAndSend={vi.fn()}
        voiceActivityState={{ elapsedSeconds: 0, levelStore: atom(0), status: 'idle' }}
        voiceStatus="idle"
      />
    )

    const draft = captured.props?.conversation as { onEnd: () => void; onStart: () => void }

    expect(draft.onEnd).toBe(endConversation)
    expect(draft.onStart).toBe(startConversation)
    expect(rawEnd).not.toHaveBeenCalled()
    expect(rawStart).not.toHaveBeenCalled()
  })
})

describe('Portal tooltips', () => {
  it('render under the app-wide provider with one trigger per control (no per-composer provider)', async () => {
    const view = wrap(
      <RootTooltipProvider>
        <PortalVoiceOptionsMenu autoSpeak={false} disabled={false} onToggleAutoSpeak={() => {}} />
      </RootTooltipProvider>
    )

    const triggers = view.container.querySelectorAll('[data-slot="tooltip-trigger"]')

    expect(triggers).toHaveLength(1)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice options' }))
    await waitFor(() => expect(screen.getAllByRole('menuitemcheckbox').length).toBe(2))
  })
})


/** The same providers as `wrap`, with the keep-alive pane's visibility as the variable. */
function inPane(visible: boolean, ui: React.ReactNode) {
  return (
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        <PaneVisibleContext.Provider value={visible}>{ui}</PaneVisibleContext.Provider>
      </I18nProvider>
    </MemoryRouter>
  )
}

describe('composer menus follow their keep-alive pane', () => {
  it.each([
    [
      'attach',
      (visible: boolean) =>
        inPane(
          visible,
          <PortalAttachMenu
            advanced={false}
            disabled={false}
            onInsertText={() => {}}
            onOpenUrlDialog={() => {}}
            onPickFiles={() => {}}
          />
        ),
      'Add files or links',
      'Files and photos'
    ],
    [
      'voice options',
      (visible: boolean) =>
        inPane(visible, <PortalVoiceOptionsMenu autoSpeak={false} disabled={false} onToggleAutoSpeak={() => {}} />),
      'Voice options',
      'Wake word'
    ]
  ])('closes the %s menu when the pane hides, and keeps it closed', async (_, menu, triggerName, row) => {
    const { rerender } = render(menu(true))
    const trigger = screen.getByRole('button', { name: triggerName })

    fireEvent.pointerDown(trigger, { button: 0 })
    expect(await screen.findByText(row)).toBeTruthy()

    rerender(menu(false))
    await waitFor(() => expect(screen.queryByText(row)).toBeNull())

    // A press cannot reopen it while the pane is hidden: the controlled Root's
    // open prop is false, so the trigger's internal open is never rendered.
    fireEvent.pointerDown(trigger, { button: 0 })
    expect(screen.queryByText(row)).toBeNull()
    expect(screen.queryByRole('menu')).toBeNull()
  })
})
