import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import type { Run, Workflow } from './model'
import { WorkflowPage } from './page'

const { request } = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock('@/api/client', async importOriginal => ({ ...(await importOriginal<typeof import('@/api/client')>()), hermesApi: request }))

it('tests an unsaved graph through the selected approval, then saves it', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockClear()
  let saved: Workflow | undefined
  let state: Run | undefined
  request.mockImplementation(async ({ path, method, body }) => {
    const route = path.split('?')[0]
    if (route === '/api/workflows') {
      if (method === 'PUT') saved = body
      return method === 'PUT' ? saved : saved ? [saved] : []
    }
    if (method === 'POST' && route.endsWith('/test-runs')) {
      state = { id: 'run', status: 'waiting', source: 'test', definition: body.document, created: 1, payload: body.payload,
        test: { through: body.through, pins: body.pins },
        nodes: { trigger: { status: 'done', parents: [], output: body.payload },
          [body.through]: { status: 'approval', parents: ['trigger'] } } }
      return state
    }
    if (route.endsWith('/control')) {
      expect(body).toEqual({ action: 'approve', step: state!.definition.scenario.steps[1].id })
      state = { ...state!, status: 'completed', nodes: { ...state!.nodes,
        [body.step]: { status: 'done', output: { decision: 'approved' } } } }
      return state
    }
    return route.endsWith('/runs') ? (state ? [state] : []) : state
  })
  const view = render(<QueryClientProvider client={query}><WorkflowPage profile="career" connection="local" /></QueryClientProvider>)
  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    fireEvent.change(screen.getByLabelText('Workflow name'), { target: { value: 'Daily intake' } })
    fireEvent.change(screen.getByLabelText('Step type'), { target: { value: 'approval' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add step' }))
    fireEvent.change(screen.getByLabelText('Approval question'), { target: { value: 'Continue intake?' } })
    fireEvent.click(screen.getByRole('button', { name: /trigger · trigger/i }))
    const select = screen.getByLabelText('Target step') as HTMLSelectElement
    fireEvent.change(select, { target: { value: select.options[1].value } })
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    fireEvent.click(screen.getByRole('button', { name: /approval · approval-/i }))
    fireEvent.change(screen.getByLabelText('Test payload (JSON)'), { target: { value: '{"kind":"job"}' } })
    fireEvent.click(screen.getByRole('button', { name: 'Test through step' }))
    await screen.findByText('Continue intake?')
    const draft = state!.definition
    const approval = draft.scenario.steps[1].id
    expect(request).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'local', profile: 'career',
      path: `/api/workflows/${draft.id}/test-runs?profile=career`,
      body: { document: draft, payload: { kind: 'job' }, through: approval, pins: {} } }))
    expect(saved).toBeUndefined()
    fireEvent.click(await screen.findByRole('button', { name: 'Approve' }))
    await waitFor(() => expect(screen.getByText('completed', { exact: true, selector: 'strong' })).toBeTruthy())
    expect(screen.queryByRole('button', { name: 'Approve' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await screen.findByRole('button', { name: 'Daily intake' })
    expect(saved?.scenario.edges).toEqual([{ source: 'trigger', target: approval, sourceHandle: 'out' }])
  } finally {
    view.unmount()
    query.clear()
  }
})
