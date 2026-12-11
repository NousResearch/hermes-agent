import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import type { HermesConnection } from '@/global'
import { queryClient } from '@/lib/query-client'
import { $connection, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'

import { MarkdownTextContent } from './markdown-text'
import { assistantMessage, stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from './test-utils'
import { Thread } from './thread'

const descriptor: HermesConnection = {
  baseUrl: 'http://localhost', connectionId: 'local', isFullscreen: false, logs: [], mode: 'local',
  nativeOverlayWidth: 0, token: 'test', windowButtonPosition: null, wsUrl: 'ws://localhost'
}
const plain = '```\nOne.\nTwo.\nThree.\n```'
const listing = '- **Keep**\nPrint $x$ and _x_.\n  Keep indent.\n'
const copy = { name: 'Copy code' }

function Transcript({ id, text, running = false }: { id: string; text: string; running?: boolean }) {
  const message = assistantMessage()
  return <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $transcriptStoredId: atom(id) }}>
    <ThreadRuntime messages={[{ ...message, content: [{ type: 'text', text }], ...(running ? { status: { type: 'running' as const } } : {}) }]}>
      <Thread sessionId={id} />
    </ThreadRuntime>
  </SessionViewProvider>
}

beforeEach(() => {
  stubThreadEnvironment()
  stubThreadViewportSize()
  $connection.set(descriptor)
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  $connection.set(null)
  _resetSessionOwnerHintsForTests()
  vi.unstubAllGlobals()
})

it('keeps Copy in the opted-out transcript across fullscreen and reconnect, without changing its neighbor', async () => {
  let finish!: () => void
  const pending = new Promise<void>(resolve => { finish = resolve })
  const writeClipboard = vi.fn(async () => true)
  vi.stubGlobal('hermesDesktop', { writeClipboard, api: async ({ profile }: { profile?: string }) => {
    if (profile === 'work') { await pending }
    return { display: { rescue_prose_fences: profile !== 'work' } }
  } })
  setSessionOwnerHint('home-chat', { connectionId: 'local', profile: 'default' })
  setSessionOwnerHint('work-chat', { connectionId: 'local', profile: 'work' })
  const text = `${plain}\n\n\`\`\`\n${listing}\`\`\``
  const home = render(<Transcript id="home-chat" text={text} />)
  const work = render(<Transcript id="work-chat" text={text} />)
  act(() => $connection.set({ ...descriptor, isFullscreen: true }))
  await act(async () => finish())
  const buttons = await within(work.container).findAllByRole('button', copy)
  expect(buttons).toHaveLength(2)
  fireEvent.click(buttons[1])
  await waitFor(() => expect(writeClipboard).toHaveBeenCalledWith(listing))
  act(() => $connection.set(null))
  act(() => $connection.set({ ...descriptor }))
  expect(work.container.querySelectorAll('[data-slot="code-card"]')).toHaveLength(2)
  expect(within(home.container).queryByRole('button', copy)).toBeNull()
})

it('ignores a late config from a different gateway with the same profile name', async () => {
  let finish!: () => void
  const pending = new Promise<void>(resolve => { finish = resolve })
  vi.stubGlobal('hermesDesktop', { api: async ({ connectionId }: { connectionId?: string }) => {
    if (connectionId === 'gateway-a') { await pending }
    return { display: { rescue_prose_fences: connectionId !== 'gateway-b' } }
  } })
  setSessionOwnerHint('chat-a', { connectionId: 'gateway-a', profile: 'work' })
  setSessionOwnerHint('chat-b', { connectionId: 'gateway-b', profile: 'work' })
  const view = render(<Transcript id="chat-a" text={plain} />)
  view.rerender(<Transcript id="chat-b" text={plain} />)
  await within(view.container).findByRole('button', copy)
  await act(async () => finish())
  expect(within(view.container).getByRole('button', copy)).toBeTruthy()
})

it('keeps rich fences and suppresses empty streaming cards in an opted-out chat', async () => {
  vi.stubGlobal('hermesDesktop', { api: async () => ({ display: { rescue_prose_fences: false } }) })
  setSessionOwnerHint('rich-chat', { connectionId: 'local', profile: 'work' })
  const body = `${plain}\n\n\`\`\`mermaid\ngraph TD\nA-->B\n\`\`\`\n\n\`\`\`math\nx^2\n\`\`\``
  const view = render(<Transcript id="rich-chat" text={body} />)
  await waitFor(() => expect(view.container.querySelector('.katex')).not.toBeNull())
  await waitFor(() => expect(view.container.textContent).toContain('Three.'))
  await waitFor(() => expect(view.container.querySelector('[data-slot="code-card"] pre')?.textContent).toContain('Three.'))
  await waitFor(() => expect(view.container.querySelectorAll('[data-slot="code-card"]')).toHaveLength(1))
  await within(view.container).findByRole('button', { name: 'Open diagram' })
  for (const frame of ['```ba', '```bash', '```bash\n', '```\n```']) {
    view.rerender(<Transcript id="rich-chat" key="stream" running text={frame} />)
    await waitFor(() => expect(view.container.querySelector('[data-slot="code-card"]')).toBeNull())
  }
})

it('still rescues the dangling bunny fence by default', () => {
  const text = ['```Heads up - a bunny got added', '- Pure white (`#ffffff`)', '- Ambient dropped to 0.18'].join('\n')
  const { container } = render(<MarkdownTextContent isRunning text={text} />)
  expect(within(container).getAllByRole('listitem')).toHaveLength(2)
  expect(within(container).queryByRole('button', { name: 'Copy code' })).toBeNull()
})
