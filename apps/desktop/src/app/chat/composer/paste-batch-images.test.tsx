// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'

import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
})

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

const image = (name: string, bytes: string) =>
  new File([new Uint8Array([...new TextEncoder().encode(bytes)])], name, { type: 'image/png' })

function Harness({
  onAttachImageBlob,
  sessionId
}: {
  onAttachImageBlob: (blob: Blob, isCurrent?: () => boolean) => Promise<boolean> | boolean
  sessionId?: string
}) {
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
            onAttachImageBlob={onAttachImageBlob}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            sessionId={sessionId}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

/** Paste the given clipboard files into the composer's contentEditable. */
function pasteImages(editor: HTMLElement, files: File[]) {
  Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
  editor.focus()

  const items = files.map(file => ({
    kind: 'file',
    type: file.type,
    getAsFile: () => file
  }))

  const event = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent

  Object.defineProperty(event, 'clipboardData', {
    value: {
      files: {
        length: files.length,
        item: (index: number) => files[index] ?? null
      },
      getData: () => '',
      items
    }
  })

  act(() => {
    fireEvent(editor, event)
  })

  return event
}

describe('multi-image clipboard paste (HADESK-593)', () => {
  it('attaches every pasted image, in clipboard order, without waiting on them in parallel', async () => {
    const first = image('first.png', 'first')
    const second = image('second.png', 'second')
    let releaseFirst!: (value: boolean) => void
    const calls: Blob[] = []
    const onAttachImageBlob = vi.fn((blob: Blob) => {
      calls.push(blob)

      return blob === first
        ? new Promise<boolean>(resolve => {
            releaseFirst = resolve
          })
        : Promise.resolve(true)
    })

    const { container } = render(<Harness onAttachImageBlob={onAttachImageBlob} />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    const event = pasteImages(editor, [first, second])

    await act(async () => {
      await Promise.resolve()
    })

    // The second image waits for the first attach, so chips cannot reorder.
    expect(onAttachImageBlob).toHaveBeenCalledTimes(1)
    expect(calls[0]).toBe(first)
    expect(event.defaultPrevented).toBe(true)

    await act(async () => {
      releaseFirst(true)
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(onAttachImageBlob).toHaveBeenCalledTimes(2)
    expect(calls).toEqual([first, second])
    expect(composerText(editor)).toBe('')
  })

  it('keeps ingesting the rest when one pasted image is refused', async () => {
    const first = image('first.png', 'first')
    const second = image('second.png', 'second')
    const third = image('third.png', 'third')
    const calls: Blob[] = []
    const onAttachImageBlob = vi.fn(async (blob: Blob) => {
      calls.push(blob)

      return blob !== second
    })

    const { container } = render(<Harness onAttachImageBlob={onAttachImageBlob} />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    pasteImages(editor, [first, second, third])

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(calls).toEqual([first, second, third])
  })

  it('stops the remaining paste when the composer switches sessions mid-attach', async () => {
    const first = image('first.png', 'first')
    const second = image('second.png', 'second')
    const calls: Blob[] = []
    let releaseFirst!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const onAttachImageBlob = vi.fn((blob: Blob, isCurrent?: () => boolean) => {
      calls.push(blob)
      capturedIsCurrent = isCurrent

      return blob === first
        ? new Promise<boolean>(resolve => {
            releaseFirst = resolve
          })
        : Promise.resolve(true)
    })

    const view = render(<Harness onAttachImageBlob={onAttachImageBlob} sessionId="session-a" />)
    const editor = view.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    pasteImages(editor, [first, second])

    await act(async () => {
      await Promise.resolve()
    })

    expect(onAttachImageBlob).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)

    view.rerender(<Harness onAttachImageBlob={onAttachImageBlob} sessionId="session-b" />)

    await act(async () => {
      releaseFirst(true)
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(onAttachImageBlob).toHaveBeenCalledTimes(1)
    expect(calls).toEqual([first])
    expect(capturedIsCurrent?.()).toBe(false)
  })

  it('stops the remaining paste when the composer unmounts mid-attach', async () => {
    const first = image('first.png', 'first')
    const second = image('second.png', 'second')
    const calls: Blob[] = []
    let releaseFirst!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const onAttachImageBlob = vi.fn((blob: Blob, isCurrent?: () => boolean) => {
      calls.push(blob)
      capturedIsCurrent = isCurrent

      return blob === first
        ? new Promise<boolean>(resolve => {
            releaseFirst = resolve
          })
        : Promise.resolve(true)
    })

    const view = render(<Harness onAttachImageBlob={onAttachImageBlob} sessionId="session-a" />)
    const editor = view.container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    pasteImages(editor, [first, second])

    await act(async () => {
      await Promise.resolve()
    })

    expect(onAttachImageBlob).toHaveBeenCalledTimes(1)

    view.unmount()
    expect(capturedIsCurrent?.()).toBe(false)

    await act(async () => {
      releaseFirst(true)
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(onAttachImageBlob).toHaveBeenCalledTimes(1)
    expect(calls).toEqual([first])
  })
})

function composerText(editor: HTMLElement): string {
  return composerPlainText(editor).trim()
}
