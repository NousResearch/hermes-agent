import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'

import { MarkdownTextContent, MessageTextContent } from './markdown-text'

const original = window.hermesDesktop
const PIXEL = 'data:image/png;base64,AAAA'
let readFileDataUrl: ReturnType<typeof vi.fn>
let openExternal: ReturnType<typeof vi.fn>

const chat = (cwd: string, paintedId: null | string = 'chat-a'): SessionView => ({
  ...PRIMARY_SESSION_VIEW,
  $cwd: atom(cwd),
  $storedId: atom('chat-a'),
  $transcriptStoredId: atom(paintedId)
})

const show = (view: SessionView, text: string) =>
  render(
    <SessionViewProvider value={view}>
      <MarkdownTextContent isRunning={false} text={text} />
    </SessionViewProvider>
  )

beforeEach(() => {
  readFileDataUrl = vi.fn(async () => PIXEL)
  openExternal = vi.fn(async () => ({ ok: true }))
  window.hermesDesktop = { openExternal, readFileDataUrl } as unknown as Window['hermesDesktop']
})

afterEach(() => {
  cleanup()
  window.hermesDesktop = original
})

describe('relative image paths in a reply', () => {
  it.each([
    ['MEDIA line', '[shot.png](#media:shots%2Fshot.png)'],
    ['Markdown image', '![Shot](shots/shot.png)'],
    ['Markdown image with ./', '![Shot](./shots/shot.png)']
  ])('%s: reads the file in the folder of the chat that wrote it', async (_name, text) => {
    show(chat('/work/project-a'), text)

    await waitFor(() => expect(screen.getByRole('img').getAttribute('src')).toBe(PIXEL))
    expect(readFileDataUrl.mock.calls.map(call => call[0])).toEqual(['/work/project-a/shots/shot.png'])
  })

  it('never reads the previous chat folder while the chat is still opening', async () => {
    show(chat('/work/previous-chat', null), '![Shot](shots/shot.png)')

    await new Promise(resolve => setTimeout(resolve, 50))
    expect(readFileDataUrl).not.toHaveBeenCalled()
  })

  it('never reads the main chat folder for text shown outside a chat (group room, Kanban card)', async () => {
    render(
      <SessionViewProvider value={chat('/work/main-chat')}>
        <MessageTextContent text="![Shot](shots/shot.png)" />
      </SessionViewProvider>
    )

    await new Promise(resolve => setTimeout(resolve, 50))
    expect(readFileDataUrl).not.toHaveBeenCalled()
  })

  it('opens the resolved file from the fallback of an image that did not load', async () => {
    readFileDataUrl.mockRejectedValue(new Error('missing'))
    show(chat('/work/project-a'), '![Shot](shots/gone.png)')

    fireEvent.click(await screen.findByRole('button', { name: 'Open image' }))
    expect(openExternal).toHaveBeenCalledWith('file:///work/project-a/shots/gone.png')
  })
})
