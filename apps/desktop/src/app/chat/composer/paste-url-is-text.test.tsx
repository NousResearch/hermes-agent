// @vitest-environment jsdom
import { AssistantRuntimeProvider, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ThreadMessageLike } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'

import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(cleanup)

// THE INVARIANT: a pasted URL is never swallowed.
//
// A GitHub PR-comment deep link (`…/pull/1#issuecomment-2`) used to be
// special-cased inside ChatBar's paste handler, which attached it and swallowed
// the event, so the payload never reached the editor and the user saw only an
// attachment pill above the composer.
//
// The handler is driven through the REAL ChatBar with a real paste event on the
// contentEditable, focused first (an unfocused ⌘V routes through paste-to-focus,
// which shares this insertion path). jsdom has no clipboard, so the event
// carries the fake DataTransfer shape the sibling paste-to-focus tests use.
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

function Harness({ onAttachPastedText }: { onAttachPastedText?: (text: string) => Promise<boolean> } = {}) {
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
            onAttachPastedText={onAttachPastedText}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

/** Focus `editor` and fire the paste event a ⌘V into the composer produces. */
function pasteInto(editor: HTMLElement, text: string, onRead?: (type: string) => void) {
  // jsdom does not implement isContentEditable, so the app's window-level paste
  // router would treat this target as page chrome and insert through the
  // composer bus instead of the editor's own handler. Pin it.
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
  editor.focus()

  const event = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent

  Object.defineProperty(event, 'clipboardData', {
    value: {
      getData: (type: string) => {
        onRead?.(type)

        return type === 'text' || type === 'text/plain' ? text : ''
      },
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
    const { container } = render(<Harness />)

    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    const event = pasteInto(editor, PR_COMMENT_URL)

    // The payload reached the editor instead of being consumed by the handler…
    expect(composerPlainText(editor)).toContain(PR_COMMENT_URL)
    // …and nothing was attached above the composer.
    expect(mainComposerScope.$attachments.get()).toEqual([])
    expect(event.defaultPrevented).toBe(true)
  })

  it('reads the clipboard text once per paste', () => {
    const { container } = render(<Harness />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    const reads: string[] = []

    pasteInto(editor, `  ${PR_COMMENT_URL}\n`, type => reads.push(type))

    expect(reads).toEqual(['text'])
    expect(composerPlainText(editor)).toContain(`@url:\`${PR_COMMENT_URL}\``)
  })

  it('keeps a 9,900-character paste as text with its links and file refs chipped; 10,100 is attached', () => {
    const attach = vi.fn(async () => true)
    const { container } = render(<Harness onAttachPastedText={attach} />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    const link = 'https://example.com/long-paste'
    const head = `See ${link} and @file:src/app.ts now\n`
    const paste = (length: number) => head + 'plain words '.repeat(1_000).slice(0, length - head.length - 1) + '.'

    pasteInto(editor, paste(9_900))

    expect(attach).not.toHaveBeenCalled()
    expect(composerPlainText(editor)).toContain(paste(9_900).slice(head.length))
    expect([...editor.querySelectorAll('[data-ref-text]')].map(chip => chip.getAttribute('data-ref-text'))).toEqual(
      expect.arrayContaining([`@url:\`${link}\``, '@file:`src/app.ts`'])
    )

    pasteInto(editor, paste(10_100))

    expect(attach).toHaveBeenCalledExactlyOnceWith(paste(10_100))
  })
})
