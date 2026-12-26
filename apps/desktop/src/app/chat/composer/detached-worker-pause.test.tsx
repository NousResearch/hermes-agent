// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import * as sessions from '@/api/sessions'
import type { HermesGateway } from '@/hermes'

import { DetachedWorkerPause } from './detached-worker-pause'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

test('Inspect progress distinguishes stored failures from finished and unanswered calls', async () => {
  const names = ['terminal', 'read_file', 'search_files', 'web_search', 'write_file']
  const results = [{ exit_code: 2 }, { error: 'Forbidden' }, { success: false }, { success: true }]
  const messages = [
    { role: 'user', content: 'Prepare a report', timestamp: 1 },
    {
      role: 'assistant',
      content: '',
      timestamp: 2,
      tool_calls: names.map(name => ({ id: name, function: { name, arguments: '{}' } }))
    },
    ...results.map((result, i) => ({
      role: 'tool',
      tool_call_id: names[i],
      tool_name: names[i],
      content: JSON.stringify(result),
      timestamp: i + 3
    }))
  ]
  vi.spyOn(sessions, 'getOlderSessionMessages').mockResolvedValue({ messages } as Awaited<
    ReturnType<typeof sessions.getOlderSessionMessages>
  >)
  render(
    <DetachedWorkerPause
      admissionId="one"
      gateway={{} as HermesGateway}
      hold={{ firstDetectedAt: 1, duration: 30000, deadline: 31000 }}
      queueKey="s"
      sessionId="s"
    />
  )
  fireEvent.click(screen.getByRole('button', { name: 'Inspect progress' }))
  await screen.findByText('Prepare a report')
  expect(screen.getByRole('dialog').textContent).toContain('terminal · Failed')
  expect(screen.getByText('read_file · Failed')).toBeTruthy()
  expect(screen.getByText('search_files · Failed')).toBeTruthy()
  expect(screen.getByText('web_search · Done')).toBeTruthy()
  expect(screen.getByText('write_file · …')).toBeTruthy()
})
