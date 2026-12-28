import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { PreviewAttachment } from '@/components/chat/preview-attachment'
import { $previewTabs, closeRightRail } from '@/store/preview'
import { $connection, $selectedStoredSessionId, setSessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

const previousDesktop = window.hermesDesktop
const PATH = '/srv/reports/example.md'

afterEach(() => {
  cleanup()
  closeRightRail()
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  setSessions([])
  window.hermesDesktop = previousDesktop
})

async function openFrom(connectionId: string) {
  const api = vi.fn(async (_request: { connectionId?: string; path: string }) => ({
    binary: false,
    byteSize: 8,
    mimeType: 'text/markdown',
    text: '# Report'
  }))
  // This computer has no such file.
  const normalizePreviewTarget = vi.fn(async () => ({
    kind: 'file',
    label: 'example.md',
    path: PATH,
    previewKind: 'missing',
    source: PATH,
    url: `file://${PATH}`
  }))
  window.hermesDesktop = { api, normalizePreviewTarget } as never
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  setSessions([{ connection_id: connectionId, id: 'chat-1', profile: 'default' } as SessionInfo])
  $selectedStoredSessionId.set('chat-1')

  render(<PreviewAttachment target={PATH} />)
  await act(async () => {})
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: /^(Open preview|Preview unavailable)$/ }))
  })

  return {
    opened: $previewTabs.get().map(tab => tab.target.path),
    readFrom: api.mock.calls.map(([r]) => r.connectionId)
  }
}

it("opens another machine's file through that machine from a local window (#170532)", async () => {
  expect(await openFrom('box')).toEqual({ opened: [PATH], readFrom: ['box'] })
})

it('still reports a file missing from this computer in a local chat', async () => {
  expect(await openFrom('local')).toEqual({ opened: [], readFrom: [] })
})
