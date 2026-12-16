// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { I18nProvider } from '@/i18n'
import {
  announceGoneSessionDraft,
  announceNewSessionDraftKey,
  clearSessionDraft,
  dismissRestoredDraftNotice,
  mainComposerScope,
  rotateFreshDraftKey,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { readDraftRetry, writeDraftRetry } from '@/store/composer-draft-retry'
import { $shellChoice } from '@/store/shell-variant'

import { requestVoiceToggle } from './focus'
import { LARGE_PASTE_ATTACHMENT_THRESHOLD } from './large-paste'
import { routeClipboardToComposer } from './paste-to-focus'
import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import { ComposerSurfaceProvider } from './scope'
import type { ChatBarProps, ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(cleanup)

// THE INVARIANT: a pasted URL is never swallowed.
//
// A GitHub PR-comment deep link (`…/pull/1#issuecomment-2`) used to be
// special-cased inside ChatBar's paste handler: it called
// `onAttachPrCommentUrl`, ran `event.preventDefault()`, and returned — so the
// clipboard payload never reached the editor (proven: with this harness the
// editor ends up EMPTY and the hook is called once) and the user saw only an
// attachment pill above the composer. Removing that interception is what makes
// the two URLs behave identically again.
//
// The handler is driven through the REAL ChatBar with a real paste event on the
// contentEditable, focused first (an unfocused ⌘V routes through paste-to-focus,
// which shares this insertion path). jsdom has no clipboard, so the event
// carries the fake DataTransfer shape the sibling paste-to-focus tests use.
//
// `onAttachPrCommentUrl` is spread in under a cast deliberately: the prop was
// deleted along with the interception, and passing it anyway is what proves the
// handler no longer consults it. On the pre-fix tree it is called once and the
// payload is dropped; here it must never be called and the URL must survive.
//
// `composerPlainText` round-trips a `@url:` chip to its directive text, so the
// assertions hold whether the link lands chipped or raw — the chip form is
// url-refs.test.ts's contract, this file's is only that the paste survives.
const PR_COMMENT_URL = 'https://github.com/o/r/pull/1#issuecomment-2'

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ onAttachPrCommentUrl }: { onAttachPrCommentUrl: (url: string) => boolean }) {
  // The adapter's message generic infers to `never` from an empty array, so the
  // empty store is typed explicitly. The runtime itself is only here to satisfy
  // ChatBar's provider; nothing in this test reads it.
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={false}
            disabled={false}
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            state={state}
            {...({ onAttachPrCommentUrl } as Record<string, unknown>)}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

/** Focus `editor` and fire the paste event a ⌘V into the composer produces. */
function pasteInto(editor: HTMLElement, text: string) {
  // jsdom does not implement isContentEditable, so the app's window-level paste
  // router would treat this target as page chrome and insert through the
  // composer bus instead of the editor's own handler. Pin it.
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
  editor.focus()

  const event = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent

  Object.defineProperty(event, 'clipboardData', {
    value: {
      getData: (type: string) => (type === 'text' || type === 'text/plain' ? text : ''),
      files: [],
      items: []
    }
  })

  act(() => {
    fireEvent(editor, event)
  })

  return event
}

describe('a pasted URL survives the paste', () => {
  afterEach(() => {
    mainComposerScope.clear()
  })

  it('keeps a GitHub PR-comment deep link in the composer and attaches nothing', () => {
    const onAttachPrCommentUrl = vi.fn(() => true)

    const { container } = render(<Harness onAttachPrCommentUrl={onAttachPrCommentUrl} />)

    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    const event = pasteInto(editor, PR_COMMENT_URL)

    // The payload reached the editor instead of being consumed by the handler…
    expect(composerPlainText(editor)).toContain(PR_COMMENT_URL)
    // …nothing was attached above the composer…
    expect(mainComposerScope.$attachments.get()).toEqual([])
    // …and the interception hook was never consulted.
    expect(onAttachPrCommentUrl).not.toHaveBeenCalled()
    expect(event.defaultPrevented).toBe(true)
  })
})

function LargePasteHarness({
  freshDraftKey,
  onAttachPastedText,
  onSubmit,
  onTranscribeAudio,
  queueSessionKey
}: {
  freshDraftKey?: string
  onAttachPastedText: (text: string, isCurrent?: () => boolean) => Promise<boolean>
  onSubmit?: ChatBarProps['onSubmit']
  onTranscribeAudio?: ChatBarProps['onTranscribeAudio']
  queueSessionKey: string | null
}) {
  const defaultSubmit = vi.fn(async () => true)
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: false,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={false}
            disabled={false}
            freshDraftKey={freshDraftKey}
            gateway={null}
            onAttachPastedText={onAttachPastedText}
            onCancel={vi.fn()}
            onSubmit={onSubmit ?? defaultSubmit}
            onTranscribeAudio={onTranscribeAudio}
            queueSessionKey={queueSessionKey}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function textClipboard(text: string): DataTransfer {
  return {
    files: { item: () => null, length: 0 },
    getData: (type: string) => (type === 'text' || type === 'text/plain' ? text : ''),
    items: []
  } as unknown as DataTransfer
}

describe('large focused paste handoff and cancellation', () => {
  const HUGE = 'x'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 1)
  const rotatedKeys: string[] = []

  const trackFreshKey = () => {
    const key = rotateFreshDraftKey()
    rotatedKeys.push(key)

    return key
  }

  beforeEach(() => {
    announceNewSessionDraftKey(null)
    announceGoneSessionDraft(null)
    dismissRestoredDraftNotice()
    clearSessionDraft(null)
    clearSessionDraft('stored-1')
    clearSessionDraft('stored-2')
    clearSessionDraft('session-gone')
    clearSessionDraft('hidden-sess')
    mainComposerScope.clear()
  })

  afterEach(() => {
    cleanup()
    announceNewSessionDraftKey(null)
    announceGoneSessionDraft(null)
    dismissRestoredDraftNotice()
    clearSessionDraft(null)
    clearSessionDraft('stored-1')
    clearSessionDraft('stored-2')
    clearSessionDraft('session-gone')
    clearSessionDraft('hidden-sess')
    writeDraftRetry(null, undefined)
    while (rotatedKeys.length > 0) {
      const key = rotatedKeys.pop()
      clearSessionDraft(key)
      writeDraftRetry(key, undefined)
    }
    mainComposerScope.clear()
    $shellChoice.set(null)
  })

  it('keeps focused large paste current across an announced fresh-to-stored handoff and cancels on switching to another chat', async () => {
    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined
    const onAttachPastedText = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    const { container, rerender } = render(
      <LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(editor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(onAttachPastedText).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)
    expect(composerPlainText(editor)).toBe('')

    act(() => {
      announceNewSessionDraftKey('stored-1')
    })
    rerender(<LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="stored-1" />)

    expect(capturedIsCurrent?.()).toBe(true)

    rerender(<LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="stored-2" />)

    expect(capturedIsCurrent?.()).toBe(false)

    await act(async () => {
      resolveAttach(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(editor)).toBe('')
  })

  it('falls back inline into the same chat when focused attach returns false after an announced handoff', async () => {
    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined
    const onAttachPastedText = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    const { container, rerender } = render(
      <LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(editor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    act(() => {
      announceNewSessionDraftKey('stored-1')
    })
    rerender(<LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="stored-1" />)

    expect(capturedIsCurrent?.()).toBe(true)

    await act(async () => {
      resolveAttach(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(editor)).toContain(HUGE)
  })

  it('cancels an in-flight focused large paste when rotating from one fresh chat key to another', async () => {
    const freshKeyA = trackFreshKey()
    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined
    const onAttachPastedText = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    const { container, rerender } = render(
      <LargePasteHarness freshDraftKey={freshKeyA} onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(editor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(onAttachPastedText).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)

    const freshKeyB = trackFreshKey()
    rerender(
      <LargePasteHarness freshDraftKey={freshKeyB} onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    expect(capturedIsCurrent?.()).toBe(false)

    await act(async () => {
      resolveAttach(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(editor)).toBe('')
  })

  it('preserves a pending paste across gone-session recovery onto a rotated fresh key only when draft text is restored', async () => {
    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined
    const onAttachPastedText = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    // Non-empty draft in dead session -> adoptGoneSessionDraft() returns true -> stays current.
    stashSessionDraft('session-gone', 'unsent text', [])
    const { container: firstContainer, rerender, unmount } = render(
      <LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="session-gone" />
    )

    const firstEditor = firstContainer.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(firstEditor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(capturedIsCurrent?.()).toBe(true)

    act(() => {
      announceGoneSessionDraft('session-gone')
    })
    const freshKeyWithText = trackFreshKey()
    rerender(
      <LargePasteHarness
        freshDraftKey={freshKeyWithText}
        onAttachPastedText={onAttachPastedText}
        queueSessionKey={null}
      />
    )

    expect(capturedIsCurrent?.()).toBe(true)

    await act(async () => {
      resolveAttach(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })
    unmount()

    // Empty dead session (pending paste is the only content) -> adoptGoneSessionDraft() returns false -> cancels.
    clearSessionDraft('session-gone')
    const { container: secondContainer, rerender: rerenderSecond } = render(
      <LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="session-gone" />
    )

    const secondEditor = secondContainer.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(secondEditor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(capturedIsCurrent?.()).toBe(true)

    act(() => {
      announceGoneSessionDraft('session-gone')
    })
    const freshKeyEmpty = trackFreshKey()
    rerenderSecond(
      <LargePasteHarness freshDraftKey={freshKeyEmpty} onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    expect(capturedIsCurrent?.()).toBe(false)

    await act(async () => {
      resolveAttach(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(secondEditor)).toBe('')
  })

  it('routes unfocused paste only to the visible ChatBar surface and blocks leaks across immediate or post-start switches', async () => {
    const hiddenAttach = vi.fn(async () => true)
    let resolveVisible!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined
    const visibleAttach = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveVisible = resolve
      })
    })

    function DualSurface({ sessionKey }: { sessionKey: string }) {
      return (
        <>
          <PaneVisibleContext value={false}>
            <ComposerSurfaceProvider value="surf-hidden">
              <div data-pane-hidden="">
                <div data-composer-surface-id="surf-hidden" data-composer-target="main">
                  <LargePasteHarness onAttachPastedText={hiddenAttach} queueSessionKey="hidden-sess" />
                </div>
              </div>
            </ComposerSurfaceProvider>
          </PaneVisibleContext>
          <ComposerSurfaceProvider value="surf-visible">
            <div data-composer-surface-id="surf-visible" data-composer-target="main">
              <LargePasteHarness onAttachPastedText={visibleAttach} queueSessionKey={sessionKey} />
            </div>
          </ComposerSurfaceProvider>
        </>
      )
    }

    const { container, rerender } = render(<DualSurface sessionKey="stored-1" />)

    // 1. Immediate switch in the same tick prevents attach and inline fallback into stored-2.
    act(() => {
      routeClipboardToComposer(textClipboard(HUGE))
    })
    rerender(<DualSurface sessionKey="stored-2" />)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(hiddenAttach).not.toHaveBeenCalled()
    expect(visibleAttach).not.toHaveBeenCalled()
    expect(composerPlainText(container.querySelectorAll<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)[1]!)).toBe('')

    // 2. Post-start mid-flight switch targets visible surface only and cancels cleanly.
    act(() => {
      routeClipboardToComposer(textClipboard(HUGE))
    })

    await act(async () => {
      await Promise.resolve()
    })

    expect(hiddenAttach).not.toHaveBeenCalled()
    expect(visibleAttach).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)

    rerender(<DualSurface sessionKey="stored-1" />)
    expect(capturedIsCurrent?.()).toBe(false)

    await act(async () => {
      resolveVisible(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(container.querySelectorAll<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)[1]!)).toBe('')
  })

  it('clears a stale new-session announcement on fresh rotation so a later chat cannot steal B’s draft or paste', async () => {
    const freshKeyA = trackFreshKey()
    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined
    const onAttachPastedText = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    const { container, rerender } = render(
      <LargePasteHarness freshDraftKey={freshKeyA} onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    // 1. Fresh chat A announces a handoff to stored-1, then user starts fresh chat B before it lands.
    act(() => {
      announceNewSessionDraftKey('stored-1')
    })
    const freshKeyB = trackFreshKey()
    rerender(
      <LargePasteHarness freshDraftKey={freshKeyB} onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    // 2. User drafts private text and starts a large paste in fresh chat B.
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(editor, 'private draft in B')
    pasteInto(editor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(onAttachPastedText).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)

    // 3. Opening stored-1 later must NOT inherit fresh chat B's draft or pending paste.
    rerender(<LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="stored-1" />)

    expect(capturedIsCurrent?.()).toBe(false)
    expect(composerPlainText(editor)).toBe('')

    await act(async () => {
      resolveAttach(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(editor)).toBe('')
    expect(takeSessionDraft('stored-1').text).toBe('')
  })

  it('clears a stale new-session announcement on fresh rotation even across unmount and remount', async () => {
    const freshKeyA = trackFreshKey()
    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined
    const onAttachPastedText = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    const firstRender = render(
      <LargePasteHarness freshDraftKey={freshKeyA} onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    // 1. Fresh chat A announces a handoff to stored-1, unmounts, and user opens fresh chat B before it lands.
    act(() => {
      announceNewSessionDraftKey('stored-1')
    })
    firstRender.unmount()

    const freshKeyB = trackFreshKey()
    const secondRender = render(
      <LargePasteHarness freshDraftKey={freshKeyB} onAttachPastedText={onAttachPastedText} queueSessionKey={null} />
    )

    // 2. User drafts private text and starts a large paste in the remounted fresh chat B.
    const editor = secondRender.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(editor, 'private draft in B')
    pasteInto(editor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(onAttachPastedText).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)

    // 3. Switching fresh chat B to stored-1 must NOT inherit fresh chat B's draft or pending paste.
    secondRender.rerender(<LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="stored-1" />)

    expect(capturedIsCurrent?.()).toBe(false)
    expect(composerPlainText(editor)).toBe('')

    await act(async () => {
      resolveAttach(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(editor)).toBe('')
    expect(takeSessionDraft('stored-1').text).toBe('')
    expect(takeSessionDraft(freshKeyB).text).toBe('private draft in B')
  })

  it('falls back inline when focused onAttachPastedText rejects', async () => {
    const onAttachPastedText = vi.fn(async () => {
      throw new Error('disk full')
    })

    const { container } = render(
      <LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="stored-1" />
    )

    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(editor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(onAttachPastedText).toHaveBeenCalledTimes(1)
    expect(composerPlainText(editor)).toContain(HUGE)
  })

  it('preserves focused large paste in the draft stash when the editor is detached mid-save', async () => {
    let resolveAttach!: (value: boolean) => void
    const onAttachPastedText = vi.fn(
      () =>
        new Promise<boolean>(resolve => {
          resolveAttach = resolve
        })
    )

    const { container, unmount } = render(
      <LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="stored-1" />
    )

    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(editor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    editor.remove()

    await act(async () => {
      resolveAttach(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    unmount()

    expect(takeSessionDraft('stored-1').text).toContain(HUGE)
  })

  it('keeps fresh B’s text and pending paste intact when fresh A’s delayed submit rejects', async () => {
    const freshKeyA = trackFreshKey()
    let resolveSubmit!: (value: boolean) => void
    const onSubmit = vi.fn(
      () =>
        new Promise<boolean>(resolve => {
          resolveSubmit = resolve
        })
    )

    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined
    const onAttachPastedText = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    const { container, rerender } = render(
      <LargePasteHarness
        freshDraftKey={freshKeyA}
        onAttachPastedText={onAttachPastedText}
        onSubmit={onSubmit}
        queueSessionKey={null}
      />
    )

    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    pasteInto(editor, 'hello from A')
    act(() => {
      fireEvent.keyDown(editor, { key: 'Enter' })
    })

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit).toHaveBeenCalledWith('hello from A', expect.objectContaining({ composerScope: null }))

    // User opens fresh chat B while A's submit is in flight, types in B, and starts a large paste.
    const freshKeyB = trackFreshKey()
    rerender(
      <LargePasteHarness
        freshDraftKey={freshKeyB}
        onAttachPastedText={onAttachPastedText}
        onSubmit={onSubmit}
        queueSessionKey={null}
      />
    )

    pasteInto(editor, 'private draft in B')
    pasteInto(editor, HUGE)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(onAttachPastedText).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)

    // A's aborted submit rejects late: must restore only to freshKeyA without overwriting B or cancelling B's paste.
    await act(async () => {
      resolveSubmit(false)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(editor)).toBe('private draft in B')
    expect(capturedIsCurrent?.()).toBe(true)
    expect(takeSessionDraft(freshKeyA).text).toBe('hello from A')
    expect(readDraftRetry(freshKeyA)?.text).toBe('hello from A')
    expect(readDraftRetry(freshKeyB)).toBeUndefined()

    await act(async () => {
      resolveAttach(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(composerPlainText(editor)).toBe('private draft in B')
  })

  function stubAnimationFrames() {
    let nextFrameId = 1
    const pendingFrames = new Map<number, FrameRequestCallback>()
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
      const id = nextFrameId++
      pendingFrames.set(id, callback)

      return id
    })
    const cancelSpy = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(id => {
      pendingFrames.delete(id)
    })

    const flush = () => {
      const batch = [...pendingFrames.entries()]
      pendingFrames.clear()

      for (const [, callback] of batch) {
        callback(0)
      }
    }

    const restore = () => {
      rafSpy.mockRestore()
      cancelSpy.mockRestore()
    }

    return { flush, pendingFrames, restore }
  }

  async function withPortalVoiceMediaStub(run: () => Promise<void>) {
    const previousMediaDevices = Object.getOwnPropertyDescriptor(navigator, 'mediaDevices')
    const previousMediaRecorder = Object.getOwnPropertyDescriptor(globalThis, 'MediaRecorder')

    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn(() => new Promise<MediaStream>(() => undefined)) }
    })
    Object.defineProperty(globalThis, 'MediaRecorder', {
      configurable: true,
      value: vi.fn()
    })
    $shellChoice.set(true)

    try {
      await run()
    } finally {
      $shellChoice.set(null)

      if (previousMediaDevices) {
        Object.defineProperty(navigator, 'mediaDevices', previousMediaDevices)
      } else {
        Reflect.deleteProperty(navigator, 'mediaDevices')
      }

      if (previousMediaRecorder) {
        Object.defineProperty(globalThis, 'MediaRecorder', previousMediaRecorder)
      } else {
        Reflect.deleteProperty(globalThis, 'MediaRecorder')
      }
    }
  }

  it('preserves typing awaiting a requestAnimationFrame flush when an unfocused attach resolves false', async () => {
    const raf = stubAnimationFrames()

    try {
      let resolveAttach!: (value: boolean) => void
      const onAttachPastedText = vi.fn(
        () =>
          new Promise<boolean>(resolve => {
            resolveAttach = resolve
          })
      )

      const { container } = render(
        <ComposerSurfaceProvider value="surf-raf">
          <div data-composer-surface-id="surf-raf" data-composer-target="main">
            <LargePasteHarness onAttachPastedText={onAttachPastedText} queueSessionKey="stored-1" />
          </div>
        </ComposerSurfaceProvider>
      )

      const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

      act(() => {
        editor.textContent = 'draft'
        fireEvent.input(editor)
        raf.flush()
      })

      expect(composerPlainText(editor)).toBe('draft')

      act(() => {
        expect(routeClipboardToComposer(textClipboard(HUGE))).toBe(true)
      })

      await act(async () => {
        await Promise.resolve()
      })

      expect(onAttachPastedText).toHaveBeenCalledTimes(1)

      act(() => {
        editor.textContent = 'draftX'
        fireEvent.input(editor)
      })

      expect(raf.pendingFrames.size).toBeGreaterThan(0)

      await act(async () => {
        resolveAttach(false)
        await new Promise(resolve => setTimeout(resolve, 0))
      })

      expect(composerPlainText(editor)).toBe(`draftX ${HUGE}`)

      act(() => {
        raf.flush()
      })

      expect(composerPlainText(editor)).toBe(`draftX ${HUGE}`)
    } finally {
      raf.restore()
    }
  })

  it.each([
    { mode: 'focused false', outcome: 'false' as const, trigger: 'focused' as const },
    { mode: 'unfocused rejection', outcome: 'reject' as const, trigger: 'unfocused' as const }
  ])(
    'flushes typing and cancels pending animation frames when Portal voice detaches the editor ($mode)',
    async ({ outcome, trigger }) => {
      const raf = stubAnimationFrames()

      try {
        await withPortalVoiceMediaStub(async () => {
          let resolveAttach!: (value: boolean) => void
          let rejectAttach!: (error: Error) => void
          const onAttachPastedText = vi.fn(
            () =>
              new Promise<boolean>((resolve, reject) => {
                resolveAttach = resolve
                rejectAttach = reject
              })
          )

          const { container } = render(
            <ComposerSurfaceProvider value="surf-voice-detach">
              <div data-composer-surface-id="surf-voice-detach" data-composer-target="main">
                <LargePasteHarness
                  onAttachPastedText={onAttachPastedText}
                  onTranscribeAudio={vi.fn(async () => '')}
                  queueSessionKey="stored-1"
                />
              </div>
            </ComposerSurfaceProvider>
          )

          const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

          act(() => {
            editor.textContent = 'draft'
            fireEvent.input(editor)
            raf.flush()
          })

          expect(composerPlainText(editor)).toBe('draft')

          if (trigger === 'focused') {
            pasteInto(editor, HUGE)
            await act(async () => {
              await new Promise(resolve => setTimeout(resolve, 0))
            })
          } else {
            act(() => {
              expect(routeClipboardToComposer(textClipboard(HUGE))).toBe(true)
            })
            await act(async () => {
              await Promise.resolve()
            })
          }

          expect(onAttachPastedText).toHaveBeenCalledTimes(1)

          act(() => {
            editor.textContent = 'draftX'
            fireEvent.input(editor)
          })

          expect(raf.pendingFrames.size).toBeGreaterThan(0)
          const preDetachFrameIds = [...raf.pendingFrames.keys()]
          const staleCallbacks = [...raf.pendingFrames.values()]

          // Start voice conversation: Portal swaps out the contentEditable for the voice strip.
          act(() => {
            requestVoiceToggle('main')
          })
          await act(async () => {
            await new Promise(resolve => setTimeout(resolve, 0))
          })

          expect(container.querySelector(`[data-slot="${RICH_INPUT_SLOT}"]`)).toBeNull()
          for (const id of preDetachFrameIds) {
            expect(raf.pendingFrames.has(id)).toBe(false)
          }

          await act(async () => {
            if (outcome === 'false') {
              resolveAttach(false)
            } else {
              rejectAttach(new Error('disk full'))
            }

            await new Promise(resolve => setTimeout(resolve, 0))
          })

          act(() => {
            raf.flush()
            for (const cb of staleCallbacks) {
              cb(0)
            }
          })

          // End voice conversation so Portal remounts a fresh editor node.
          act(() => {
            requestVoiceToggle('main')
          })
          await act(async () => {
            await new Promise(resolve => setTimeout(resolve, 0))
          })

          const remountedEditor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)
          expect(remountedEditor).not.toBeNull()
          expect(remountedEditor).not.toBe(editor)
          expect(composerPlainText(remountedEditor!)).toBe(`draftX ${HUGE}`)
        })
      } finally {
        raf.restore()
      }
    }
  )
})
