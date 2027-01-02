// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { mainComposerScope } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt } from '@/store/composer-queue'
import { $notifications, clearNotifications } from '@/store/notifications'

import { useConversationFileDrop } from '../hooks/use-conversation-file-drop'

import { handleWindowPaste } from './paste-to-focus'
import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import { ComposerSurfaceProvider } from './scope'
import type { ChatBarProps, ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  $queuedPromptsBySession.set({})
  clearNotifications()
})

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

const image = (name: string, bytes: string) => new File([new Uint8Array([...new TextEncoder().encode(bytes)])], name, { type: 'image/png' })

function Harness({
  busy = false,
  onAttachDroppedItems,
  onAttachImageBlob,
  sessionId
}: {
  busy?: boolean
  onAttachDroppedItems?: ChatBarProps['onAttachDroppedItems']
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
            busy={busy}
            disabled={false}
            gateway={null}
            onAttachDroppedItems={onAttachDroppedItems}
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

/** Paste files into the editor or onto the transcript outside it. */
function pasteFiles(editor: HTMLElement, files: File[], focused = true, caption = '') {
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
      getData: (type: string) => type === 'text' || type === 'text/plain' ? caption : '',
      items
    }
  })

  act(() => {
    if (focused) {
      Object.defineProperty(editor, 'isContentEditable', { configurable: true, value: true })
      editor.focus()
      fireEvent(editor, event)
    } else {
      editor.blur()
      fireEvent(editor.ownerDocument.body, event)
    }
  })

  return event
}

function DropSurface({ attach, id }: { attach: NonNullable<ChatBarProps['onAttachDroppedItems']>; id: string }) {
  const { dropHandlers } = useConversationFileDrop({ cwd: null, enabled: true, target: 'main' })

  return (
    <div data-testid="conversation" {...dropHandlers}>
      <Harness onAttachDroppedItems={attach} onAttachImageBlob={vi.fn()} sessionId={id} />
    </div>
  )
}

describe('clipboard file paste', () => {
  it.each(['conversation', 'form', 'editor'])('scopes a pending %s drop to its original draft', async target => {
    const staged = Promise.withResolvers<boolean>()
    const attach = vi.fn<NonNullable<ChatBarProps['onAttachDroppedItems']>>(() => staged.promise)
    const surface = (id: string) => (
      <ComposerSurfaceProvider value="drop-surface"><DropSurface attach={attach} id={id} /></ComposerSurfaceProvider>
    )
    const { container, getByTestId, rerender } = render(surface('drop-a'))
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    editor.textContent = 'Still adding files'
    fireEvent.input(editor)
    const file = new File(['clip'], 'sample.mp4', { type: 'video/mp4' })
    const dataTransfer = { types: ['Files'], files: { length: 1, item: () => file }, items: [], getData: () => '' }
    const zone = target === 'conversation' ? getByTestId('conversation') : target === 'form' ? editor.closest('form')! : editor
    fireEvent.drop(zone, { dataTransfer })
    expect(attach).toHaveBeenCalledTimes(1)
    fireEvent.keyDown(editor, { key: 'Enter' })
    expect(composerPlainText(editor)).toBe('Still adding files')
    const current = attach.mock.calls[0]![1]!
    expect(current()).toBe(true)
    rerender(surface('drop-b'))
    expect(current()).toBe(false)
    editor.textContent = 'Send B independently'
    fireEvent.input(editor)
    fireEvent.keyDown(editor, { key: 'Enter' })
    expect(composerPlainText(editor)).toBe('')
    rerender(surface('drop-a'))
    expect(current()).toBe(false)
    await act(async () => staged.resolve(true))
  })

  it.each(['editor', 'form'])('holds Enter while a file dropped on the %s is staging', async target => {
    const staged = Promise.withResolvers<boolean>()
    const attach = vi.fn(() => staged.promise)
    const { container } = render(<Harness onAttachDroppedItems={attach} onAttachImageBlob={vi.fn()} sessionId="a" />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    editor.textContent = 'Review my clip'
    fireEvent.input(editor)
    const file = new File(['clip'], 'sample.mp4', { type: 'video/mp4' })
    const dataTransfer = { types: ['Files'], files: { length: 1, item: () => file }, items: [], getData: () => '' }
    fireEvent.drop(target === 'form' ? editor.closest('form')! : editor, { dataTransfer })
    expect(attach).toHaveBeenCalledTimes(1)
    fireEvent.keyDown(editor, { key: 'Enter' })
    expect(composerPlainText(editor)).toBe('Review my clip')
    await act(async () => staged.resolve(true))
    fireEvent.keyDown(editor, { key: 'Enter' })
    expect(composerPlainText(editor)).toBe('')
  })

  it('keeps a busy draft out of the queue until both pasted files finish staging', async () => {
    const first = Promise.withResolvers<boolean>()
    const second = Promise.withResolvers<boolean>()
    const attach = vi.fn().mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
    const { container } = render(<Harness busy onAttachDroppedItems={attach} onAttachImageBlob={vi.fn()} sessionId="a" />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    editor.textContent = 'Compare the clips'
    fireEvent.input(editor)
    pasteFiles(editor, [new File(['one'], 'one.mp4')])
    pasteFiles(editor, [new File(['two'], 'two.mp4')])
    await act(async () => second.resolve(true))
    fireEvent.keyDown(editor, { key: 'Enter', ctrlKey: true })
    expect(composerPlainText(editor)).toBe('Compare the clips')
    expect($queuedPromptsBySession.get()).toEqual({})

    await act(async () => first.resolve(true))
    fireEvent.keyDown(editor, { key: 'Enter', ctrlKey: true })
    expect(composerPlainText(editor)).toBe('')
    expect($queuedPromptsBySession.get().a).toEqual([expect.objectContaining({ text: 'Compare the clips' })])
  })

  it('discards a slow video paste when switching between the draft and a queued edit', async () => {
    enqueueQueuedPrompt('a', { text: 'queued question', attachments: [] })
    const staged = Promise.withResolvers<void>()
    const stillCurrent: boolean[] = []
    const attach: NonNullable<ChatBarProps['onAttachDroppedItems']> = async (_, isCurrent) => {
      await staged.promise
      stillCurrent.push(isCurrent?.() ?? true)
    }
    const { container } = render(<Harness busy onAttachDroppedItems={attach} onAttachImageBlob={vi.fn()} sessionId="a" />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    const files = [new File(['clip'], 'movie.mp4')]
    expect(pasteFiles(editor, files).defaultPrevented).toBe(true)
    fireEvent.keyDown(editor, { key: 'ArrowUp' })
    expect(composerPlainText(editor)).toBe('queued question')
    expect(pasteFiles(editor, files).defaultPrevented).toBe(true)
    fireEvent.keyDown(editor, { key: 'ArrowDown' })
    expect(composerPlainText(editor)).toBe('')
    await act(async () => staged.resolve())
    expect(stillCurrent).toEqual([false, false])
  })

  it('points to the file picker when the clipboard provides a video without bytes', () => {
    const attach = vi.fn()
    const { container } = render(<Harness onAttachDroppedItems={attach} onAttachImageBlob={vi.fn()} />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    const event = pasteFiles(editor, [new File([], 'blocked.mp4', { type: 'video/mp4' })])

    expect(event.defaultPrevented).toBe(true)
    expect(attach).not.toHaveBeenCalled()
    expect($notifications.get()).toContainEqual(expect.objectContaining({ kind: 'warning', message: expect.stringContaining('Files') }))
  })

  it.each([
    ['editor', 'plan.svg', 'image/svg+xml'],
    ['transcript', 'plan.svg', 'image/svg+xml'],
    ['editor', 'photo.png', ''],
    ['transcript', 'photo.heic', '']
  ])('keeps the caption from the %s for %s', async (target, name, type) => {
    const attach = vi.fn<NonNullable<ChatBarProps['onAttachDroppedItems']>>().mockResolvedValue(true)
    const images = vi.fn()
    const { container } = render(
      <div data-composer-surface-id="caption" data-composer-target="main">
        <ComposerSurfaceProvider value="caption">
          <Harness onAttachDroppedItems={attach} onAttachImageBlob={images} sessionId="caption" />
        </ComposerSurfaceProvider>
      </div>
    )
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    window.addEventListener('paste', handleWindowPaste)
    try {
      const drawing = new File(['image data'], name, { type })
      const caption = `describe ${name} from the ${target}`
      pasteFiles(editor, [drawing], target === 'editor', caption)
      await vi.waitFor(() => expect(editor.textContent).toContain(caption))
      expect(attach.mock.calls[0]?.[0][0]?.file).toBe(drawing)
      expect(images).not.toHaveBeenCalled()
    } finally {
      window.removeEventListener('paste', handleWindowPaste)
    }
  })

  it.each(['editor', 'transcript'])('attaches one ordered image and clip batch from the %s', async target => {
    const attach = vi.fn<NonNullable<ChatBarProps['onAttachDroppedItems']>>()
    const files = [image('frame.png', 'frame'), new File(['clip'], 'movie.mp4'), new File(['sound'], 'voice.wav')]
    const chat = (sessionId: string) => (
      <div data-composer-surface-id="chat-a" data-composer-target="main">
        <ComposerSurfaceProvider value="chat-a">
          <Harness onAttachDroppedItems={attach} onAttachImageBlob={vi.fn()} sessionId={sessionId} />
        </ComposerSurfaceProvider>
      </div>
    )
    const { container, rerender } = render(chat('a'))
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!

    window.addEventListener('paste', handleWindowPaste)
    try {
      const event = pasteFiles(editor, files, target === 'editor')

      expect(event.defaultPrevented).toBe(true)
      expect(attach).toHaveBeenCalledTimes(1)
      const [batch, isCurrent] = attach.mock.calls[0]!
      expect(batch.map(item => item.file?.name)).toEqual(files.map(file => file.name))
      expect(isCurrent?.()).toBe(true)
      rerender(chat('b'))
      rerender(chat('a'))
      await act(async () => {
        await Promise.resolve()
      })
      expect(isCurrent?.()).toBe(false)
    } finally {
      window.removeEventListener('paste', handleWindowPaste)
    }
  })
})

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

    const event = pasteFiles(editor, [first, second])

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

    pasteFiles(editor, [first, second, third])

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

    pasteFiles(editor, [first, second])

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

    pasteFiles(editor, [first, second])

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
