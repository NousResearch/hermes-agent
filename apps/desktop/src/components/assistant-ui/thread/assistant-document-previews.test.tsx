import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { LocalFilePreview } from '@/app/chat/right-rail/preview-file'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import type { HermesApiRequest, HermesConnection } from '@/global'
import { toChatMessages, upsertToolPart } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import { $previewTabs } from '@/store/preview'
import { $connection, $sessions } from '@/store/session'
import { recordSessionEventScope } from '@/store/session-states'
import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime, userMessage } from '../test-utils'

import { Thread } from '.'

const path = 'C:/workspace/field notes/architecture.md'
const firstWrite = { bytes_written: 14, files_modified: [path], resolved_path: path }
const secondWrite = { ...firstWrite, bytes_written: 22 }
const call = {
  name: 'write_file',
  tool_id: 'write-1',
  args: { path: 'field notes/architecture.md', content: '# Draft' }
}

stubThreadEnvironment()
stubThreadViewportSize()

afterEach(() => {
  cleanup()
  $previewTabs.set([])
})

function history(): SessionMessage[] {
  return [
    { role: 'user', content: 'Write the report' },
    { role: 'tool', name: 'write_file', args: call.args, content: JSON.stringify(firstWrite), tool_call_id: 'write-1' },
    {
      role: 'tool',
      name: 'write_file',
      args: call.args,
      content: JSON.stringify(secondWrite),
      tool_call_id: 'write-2'
    },
    { role: 'assistant', content: 'First report complete.' },
    { role: 'user', content: 'Check the report' },
    {
      role: 'tool',
      name: 'patch',
      tool_call_id: 'no-change',
      content: JSON.stringify({ success: true, no_change: true, files_modified: [path] })
    },
    {
      role: 'tool',
      name: 'write_file',
      tool_call_id: 'rejected',
      content: JSON.stringify({ error: 'Permission denied', resolved_path: path, bytes_written: 0 })
    },
    {
      role: 'tool',
      name: 'terminal',
      tool_call_id: 'terminal',
      content: JSON.stringify({ exit_code: 0, output: JSON.stringify(firstWrite) })
    },
    {
      role: 'tool',
      name: 'patch',
      args: {
        mode: 'patch',
        path,
        patch: '*** Begin Patch\n*** Add File: C:/workspace/todo.txt\n+todo\n*** End Patch'
      },
      tool_call_id: 'v4a',
      content: JSON.stringify({
        success: true,
        files_created: ['C:/workspace/todo.txt'],
        files_modified: [path, 'C:/workspace/todo.txt']
      })
    },
    { role: 'assistant', content: 'Read without edits.' }
  ]
}

it('offers one clickable document card in its own turn after a second turn and history reload', async () => {
  let parts = upsertToolPart([], call, 'running')
  parts = upsertToolPart(parts, { ...call, result: firstWrite }, 'complete')
  const rewrite = { ...call, tool_id: 'write-2' }
  parts = upsertToolPart(parts, rewrite, 'running')
  parts = upsertToolPart(parts, { ...rewrite, result: secondWrite }, 'complete')
  const first = toRuntimeMessage({
    id: 'run-1',
    role: 'assistant',
    parts: [...parts, { type: 'text', text: 'First report complete.' }]
  })
  const { unmount } = render(
    <ThreadRuntime messages={[userMessage('p1', 'Write the report'), first]}>
      <Thread />
    </ThreadRuntime>
  )
  expect(await screen.findAllByRole('button', { name: 'Open preview' })).toHaveLength(1)
  expect($previewTabs.get()).toEqual([])
  unmount()

  const { container } = render(
    <ThreadRuntime messages={toChatMessages(history()).map(toRuntimeMessage)}>
      <Thread />
    </ThreadRuntime>
  )
  const firstTurn = (await screen.findByText('First report complete.')).closest<HTMLElement>(
    '[data-slot="aui_response-group"]'
  )!
  expect(container.querySelectorAll('[data-slot="aui_response-group"]')).toHaveLength(2)
  expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(1)
  fireEvent.click(within(firstTurn).getByRole('button', { name: 'Open preview' }))
  await waitFor(() => expect($previewTabs.get()[0]?.target).toMatchObject({ kind: 'file', path }))
})

it('opens a single-file HTML edit from its saved destination', async () => {
  const htmlPath = 'C:/workspace/field notes/report.html'
  const messages = toChatMessages([
    { role: 'user', content: 'Update the report' },
    {
      role: 'tool',
      name: 'patch',
      args: { path: 'report.html', old_string: '<h1>Draft</h1>', new_string: '<h1>Report</h1>' },
      content: JSON.stringify({ success: true, resolved_path: htmlPath, files_modified: [htmlPath] }),
      tool_call_id: 'patch-html'
    },
    { role: 'assistant', content: 'Updated the report.' }
  ])
  render(
    <ThreadRuntime messages={messages.map(toRuntimeMessage)}>
      <Thread />
    </ThreadRuntime>
  )
  fireEvent.click(await screen.findByRole('button', { name: 'Open preview' }))
  await waitFor(() =>
    expect($previewTabs.get()[0]?.target).toMatchObject({ path: htmlPath, previewKind: 'html', renderMode: 'preview' })
  )
})

it('keeps rendered Markdown visible when an edited document has a Git diff', async () => {
  const desktop = window.hermesDesktop
  const diff =
    'diff --git a/architecture.md b/architecture.md\n--- a/architecture.md\n+++ b/architecture.md\n@@ -1 +1 @@\n-# Draft\n+# Current report\n'
  window.hermesDesktop = {
    ...desktop,
    git: { ...desktop?.git, fileDiff: async () => diff },
    gitRoot: async () => 'C:/workspace',
    readFileText: async () => ({ path, text: '# Current report', language: 'markdown', byteSize: 16 })
  } as typeof desktop
  try {
    render(
      <LocalFilePreview
        reloadKey={0}
        target={{
          documentScope: {},
          kind: 'file',
          label: 'architecture.md',
          path,
          previewKind: 'text',
          source: path,
          url: path
        }}
      />
    )
    const diffButton = await screen.findByRole('button', { name: 'DIFF' })
    expect(screen.getByRole('heading', { name: 'Current report' })).toBeTruthy()
    fireEvent.click(diffButton)
    expect(screen.queryByRole('heading', { name: 'Current report' })).toBeNull()
  } finally {
    window.hermesDesktop = desktop
  }
})

it('opens a document on the connection and profile that own the displayed turn', async () => {
  const sid = 'document-owner'
  const runtimeId = 'document-runtime'
  const origin = 'gateway-docs'
  const profile = 'writer'
  const desktop = window.hermesDesktop
  const connection = $connection.get()
  const sessions = $sessions.get()
  const normalizePreviewTarget = vi.fn(() => null)
  let text = '# Owned report'
  const api = vi.fn(async (request: HermesApiRequest) => {
    if (request.path.startsWith('/api/fs/read-text?')) {
      return { path, text, language: 'markdown', byteSize: text.length }
    }
    if (request.path.startsWith('/api/git/file-diff?')) {
      return {
        diff: 'diff --git a/architecture.md b/architecture.md\n--- a/architecture.md\n+++ b/architecture.md\n@@ -1 +1 @@\n-# Draft\n+# Updated owned report\n'
      }
    }
    return { root: 'C:/workspace' }
  })
  window.hermesDesktop = { ...desktop, api, normalizePreviewTarget } as unknown as typeof desktop
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as HermesConnection)
  setApiRequestConnection('local')
  setApiRequestProfile('default')
  $sessions.set([{ id: sid, profile } as SessionInfo])
  recordSessionEventScope({ connectionId: origin, profile, session_id: runtimeId })

  try {
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $cwd: atom('C:/workspace'),
          $runtimeId: atom(runtimeId),
          $storedId: atom(sid),
          $transcriptStoredId: atom(sid)
        }}
      >
        <ThreadRuntime messages={toChatMessages(history()).map(toRuntimeMessage)}>
          <Thread />
        </ThreadRuntime>
      </SessionViewProvider>
    )
    const preview = await screen.findByRole('button', { name: 'Open preview' })
    expect(normalizePreviewTarget).not.toHaveBeenCalled()
    fireEvent.click(preview)
    await waitFor(() => expect($previewTabs.get()[0]).toMatchObject({ connectionId: origin, sessionId: sid }))
    const tab = $previewTabs.get()[0]!
    const pane = render(<LocalFilePreview reloadKey={0} sessionId={tab.sessionId} target={tab.target} />)
    expect(await screen.findByRole('heading', { name: 'Owned report' })).toBeTruthy()
    text = '# Updated owned report'
    pane.rerender(<LocalFilePreview reloadKey={1} sessionId={tab.sessionId} target={tab.target} />)
    expect(await screen.findByRole('heading', { name: 'Updated owned report' })).toBeTruthy()
    const reads = api.mock.calls.map(([request]) => request).filter(request => request.path.startsWith('/api/fs/'))
    expect(reads).toHaveLength(3)
    for (const request of reads) {
      expect(request).toMatchObject({ connectionId: origin, profile })
      expect(request.path).toBe(`/api/fs/read-text?path=${encodeURIComponent(path)}&session_id=${sid}`)
    }
    expect(screen.queryByRole('button', { name: 'DIFF' })).toBeNull()
    expect(normalizePreviewTarget).not.toHaveBeenCalled()

    $sessions.set([{ id: sid, profile, connection_id: origin } as SessionInfo])
    api.mockClear()
    pane.rerender(
      <LocalFilePreview reloadKey={2} sessionId={sid} target={{ ...tab.target, documentScope: undefined }} />
    )
    expect(await screen.findByRole('button', { name: 'DIFF' })).toBeTruthy()
    const attachmentRequests = api.mock.calls.map(([request]) => request)
    expect(attachmentRequests.map(request => request.path.split('?')[0])).toEqual([
      '/api/fs/read-text',
      '/api/fs/git-root',
      '/api/git/file-diff'
    ])
    for (const request of attachmentRequests) {
      expect(request).toMatchObject({ connectionId: origin, profile })
    }
  } finally {
    cleanup()
    window.hermesDesktop = desktop
    $connection.set(connection)
    $sessions.set(sessions)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
  }
})
