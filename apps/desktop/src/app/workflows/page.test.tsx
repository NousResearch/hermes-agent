import { syntaxTree } from '@codemirror/language'
import { EditorView } from '@codemirror/view'
import { WorkflowPage as SdkWorkflowPage } from '@hermes/plugin-sdk'
import type { Run, Workflow } from '@hermes/shared/workflows/model'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { stubMenuDomApis } from '@/test/jsdom'

import { WorkflowPage } from './page'

const { request } = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock(import('@/api/client'), async importOriginal => ({
  ...(await importOriginal()),
  hermesApi: request
}))

stubMenuDomApis()

/** Open the desktop select and choose a visible option through the normal keyboard path. */
async function chooseOption(label: string, name: string | RegExp) {
  fireEvent.keyDown(screen.getByRole('combobox', { name: label }), { key: 'ArrowDown' })
  fireEvent.click(await screen.findByRole('option', { name }))
}

it('tests an unsaved graph through the selected approval, then saves it', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockClear()
  let saved: Workflow | undefined
  let state: Run | undefined
  request.mockImplementation(async ({ path, method, body }) => {
    const route = path.split('?')[0]
    if (route === '/api/workflows') {
      if (method === 'PUT') {
        saved = body
      }
      return method === 'PUT' ? saved : saved ? [saved] : []
    }
    if (method === 'POST' && route.endsWith('/test-runs')) {
      state = {
        id: 'run',
        status: 'waiting',
        source: 'test',
        definition: body.document,
        created: 1,
        payload: body.payload,
        test: { through: body.through, pins: body.pins },
        nodes: {
          trigger: { status: 'done', parents: [], output: body.payload },
          [body.through]: { status: 'approval', parents: ['trigger'] }
        }
      }
      return state
    }
    if (route.endsWith('/control')) {
      expect(body).toEqual({ action: 'approve', step: state!.definition.scenario.steps[1].id })
      state = {
        ...state!,
        status: 'completed',
        nodes: { ...state!.nodes, [body.step]: { status: 'done', output: { decision: 'approved' } } }
      }
      return state
    }
    return route.endsWith('/runs') ? (state ? [state] : []) : state
  })
  const view = render(
    <QueryClientProvider client={query}>
      <SdkWorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    fireEvent.click(await screen.findByRole('button', { name: 'New workflow' }))
    fireEvent.change(screen.getByLabelText('Workflow name'), { target: { value: 'Daily intake' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add Approval step' }))
    fireEvent.change(screen.getByLabelText('Approval question'), { target: { value: 'Continue intake?' } })
    fireEvent.click(screen.getByRole('button', { name: /trigger · trigger/i }))
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'Connections' }), { button: 0 })
    await chooseOption('Target step', /Approval · approval-/i)
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    fireEvent.click(screen.getByRole('button', { name: 'Test workflow' }))
    fireEvent.change(screen.getByLabelText('Test payload (JSON)'), { target: { value: '{"kind":"job"}' } })
    fireEvent.click(screen.getByRole('button', { name: /approval · approval-/i }))
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'Test' }), { button: 0 })
    fireEvent.click(screen.getByRole('button', { name: 'Test through step' }))
    fireEvent.click(screen.getByRole('button', { name: 'Run history' }))
    await screen.findByText('Continue intake?')
    const draft = state!.definition
    const approval = draft.scenario.steps[1].id
    expect(request).toHaveBeenCalledWith(
      expect.objectContaining({
        connectionId: 'local',
        profile: 'career',
        path: `/api/workflows/${draft.id}/test-runs?profile=career`,
        body: { document: draft, payload: { kind: 'job' }, through: approval, pins: {} }
      })
    )
    expect(saved).toBeUndefined()
    fireEvent.click(await screen.findByRole('button', { name: 'Approve' }))
    await waitFor(() => expect(screen.getByText('completed', { exact: true, selector: 'strong' })).toBeTruthy())
    expect(screen.queryByRole('button', { name: 'Approve' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() =>
      expect(screen.getByRole('combobox', { name: 'Saved workflows' }).textContent).toBe('Daily intake')
    )
    expect(saved?.scenario.edges).toEqual([{ source: 'trigger', target: approval, sourceHandle: 'out' }])
  } finally {
    view.unmount()
    query.clear()
  }
})

it('offers captured upstream fields in If and Switch without selecting the run in history', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const rule = { path: 'payload.old', op: 'eq' as const, value: true }
  const graph: Workflow = {
    id: 'workflow',
    name: 'Example workflow',
    scenario: {
      version: 1,
      steps: [
        { id: 'trigger', kind: 'trigger', config: {} },
        { id: 'enrich', kind: 'script', config: { title: 'Enrich' } },
        { id: 'filter', kind: 'if', config: { ...rule, title: 'Filter' } },
        { id: 'route', kind: 'switch', config: { title: 'Route', cases: [{ ...rule, id: 'match' }] } }
      ],
      edges: [
        { source: 'trigger', target: 'enrich', sourceHandle: 'out' },
        { source: 'enrich', target: 'filter', sourceHandle: 'out' },
        { source: 'filter', target: 'route', sourceHandle: 'true' }
      ]
    }
  }
  const run: Run = {
    id: 'captured',
    status: 'completed',
    source: 'webhook',
    definition: graph,
    created: 1,
    payload: { kind: 'job' },
    nodes: { enrich: { status: 'done', output: { isApplication: true } } }
  }
  request.mockImplementation(async ({ path }) => {
    const route = path.split('?')[0]
    if (route === '/api/workflows') {
      return [graph]
    }
    return route.endsWith(`/${run.id}`) ? run : [run]
  })
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    await chooseOption('Saved workflows', 'Example workflow')
    fireEvent.click(screen.getByRole('button', { name: /Filter\s*If/i }))
    const field = screen.getByRole('combobox', { name: 'Data path' })
    fireEvent.focus(field)
    expect(await screen.findByRole('option', { name: /inputs\.enrich\.isApplication/ })).toBeTruthy()
    fireEvent.click(screen.getByRole('option', { name: /inputs\.enrich\.isApplication/ }))
    expect((field as HTMLInputElement).value).toBe('inputs.enrich.isApplication')
    fireEvent.click(screen.getByRole('button', { name: 'Run history' }))
    expect(screen.getByRole('combobox', { name: 'Run to inspect' }).textContent).toBe('Select a run')

    fireEvent.click(screen.getByRole('button', { name: /Route\s*Switch/i }))
    const switchField = screen.getByRole('combobox', { name: 'Data path' })
    fireEvent.focus(switchField)
    expect(await screen.findByRole('option', { name: /outputs\.enrich\.isApplication/ })).toBeTruthy()
    expect(screen.queryByRole('option', { name: /inputs\.enrich\.isApplication/ })).toBeNull()
    fireEvent.change(switchField, { target: { value: 'outputs.enrich.custom' } })
    expect((switchField as HTMLInputElement).value).toBe('outputs.enrich.custom')
  } finally {
    view.unmount()
    query.clear()
  }
})

it('offers keyboard undo and redo while leaving focused text fields to native editing', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const graph: Workflow = {
    id: 'layout',
    name: 'Layout workflow',
    scenario: {
      version: 1,
      steps: [
        { id: 'trigger', kind: 'trigger', config: {}, position: { x: -120, y: 160 } },
        { id: 'wait', kind: 'wait', config: { seconds: 1 }, position: { x: 440, y: 720 } }
      ],
      edges: [{ source: 'trigger', target: 'wait', sourceHandle: 'out' }]
    }
  }
  request.mockImplementation(async ({ path }) => (path.split('?')[0] === '/api/workflows' ? [graph] : []))
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    await chooseOption('Saved workflows', 'Layout workflow')
    const canvas = screen.getByLabelText('Workflow canvas')
    const card = screen.getByRole('button', { name: /wait · wait/i })
    const position = () => card.parentElement!.style.left
    const initial = position()
    fireEvent.click(screen.getByRole('button', { name: 'Format' }))
    const formatted = position()
    expect(formatted).not.toBe(initial)
    expect((screen.getByRole('button', { name: 'Undo' }) as HTMLButtonElement).disabled).toBe(false)

    const name = screen.getByRole('textbox', { name: 'Workflow name' })
    expect(fireEvent.keyDown(name, { key: 'z', ctrlKey: true })).toBe(true)
    expect(position()).toBe(formatted)
    expect(fireEvent.keyDown(canvas, { key: 'z', ctrlKey: true })).toBe(false)
    expect(position()).toBe(initial)
    expect((screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.keyDown(canvas, { key: 'Z', metaKey: true, shiftKey: true })
    expect(position()).toBe(formatted)
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    expect(position()).toBe(initial)
    fireEvent.keyDown(canvas, { key: 'y', ctrlKey: true })
    expect(position()).toBe(formatted)
  } finally {
    view.unmount()
    query.clear()
  }
})

it('configures triggers from their nodes and starts a test at the requested entry', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  let saved: Workflow | undefined
  request.mockClear()
  request.mockImplementation(async ({ path, method, body }) => {
    const route = path.split('?')[0]
    if (route === '/api/workflows') {
      if (method === 'PUT') {
        saved = body
      }
      return method === 'PUT' ? saved : saved ? [saved] : []
    }
    if (route.includes('/schedule/')) {
      return null
    }
    return route.endsWith('/test-runs') ? { id: 'test-run' } : []
  })
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add Schedule trigger step' }))
    fireEvent.change(screen.getByLabelText('Cron schedule'), { target: { value: '0 12 * * *' } })
    expect((screen.getByRole('button', { name: 'Apply schedule' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Add Webhook trigger step' }))
    fireEvent.change(screen.getByLabelText('Webhook route'), { target: { value: 'application-intake' } })
    expect(screen.getByText('/p/career/webhooks/application-intake')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Schedule workflow' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() =>
      expect(saved?.scenario.steps.map(step => step.kind)).toEqual(['trigger', 'schedule', 'webhook'])
    )
    const webhook = saved!.scenario.steps[2]
    fireEvent.click(screen.getByRole('button', { name: 'Test workflow' }))
    await chooseOption('Start at', 'Webhook trigger')
    fireEvent.click(screen.getByRole('button', { name: 'Run workflow test' }))
    await waitFor(() =>
      expect(request).toHaveBeenCalledWith(
        expect.objectContaining({
          path: `/api/workflows/${saved!.id}/test-runs?profile=career`,
          body: expect.objectContaining({ trigger: webhook.id })
        })
      )
    )
  } finally {
    view.unmount()
    query.clear()
  }
})

it('distinguishes the archived and cancelled items of a loop in run history', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const graph: Workflow = {
    id: 'intake',
    name: 'Intake',
    scenario: {
      version: 1,
      steps: [
        { id: 'trigger', kind: 'trigger', config: {} },
        { id: 'each', kind: 'loop', config: { path: 'payload.items' } },
        {
          id: 'agent',
          kind: 'agent',
          config: { title: 'Check request', profile: 'career', prompt: 'Check this request' }
        },
        { id: 'summary', kind: 'wait', config: { title: 'Publish summary', seconds: 1 } }
      ],
      edges: [
        { source: 'trigger', target: 'each', sourceHandle: 'out' },
        { source: 'each', target: 'agent', sourceHandle: 'item' },
        { source: 'each', target: 'summary', sourceHandle: 'done' }
      ]
    }
  }
  const run: Run = {
    id: 'cancelled-run',
    status: 'cancelled',
    source: 'manual',
    definition: graph,
    created: 1,
    payload: {},
    nodes: {
      agent: {
        status: 'cancelled',
        execution_outcome: 'completed_before_settlement',
        iteration: 1,
        session_id: 'second-session',
        profile: 'career'
      }
    },
    loops: {
      each: {
        iterations: [
          {
            input: { item: 'First request', index: 0, count: 3 },
            nodes: {
              agent: {
                status: 'done',
                iteration: 0,
                session_id: 'first-session',
                profile: 'career',
                output: { response: 'First result' }
              }
            }
          }
        ]
      }
    }
  }
  request.mockImplementation(async ({ path }) => {
    const route = path.split('?')[0]
    if (route === '/api/workflows') {
      return [graph]
    }
    return route.endsWith(`/runs/${run.id}`) ? run : [run]
  })
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    await chooseOption('Saved workflows', 'Intake')
    fireEvent.click(screen.getByRole('button', { name: 'Run history' }))
    const history = within(screen.getByRole('region', { name: 'Run history' }))
    await chooseOption('Run to inspect', /cancelled/)
    const current = (await history.findByText('Cancelled · execution completed')).closest('li')!
    expect(within(current).getByText('Item 2')).toBeTruthy()
    expect(within(current).getByRole('button', { name: 'Open session' })).toBeTruthy()
    expect(within(current).queryByText('Output', { exact: true })).toBeNull()
    fireEvent.click(history.getByText('Completed items (1)'))
    const archived = history.getByText('Succeeded').closest('li')!
    expect(within(archived).getByText('Item 1')).toBeTruthy()
    expect(within(archived).getByRole('button', { name: 'Open session' })).toBeTruthy()
    expect(within(archived).getByText(/First result/)).toBeTruthy()
    expect(history.queryByText('Item 3', { exact: true })).toBeNull()
  } finally {
    view.unmount()
    query.clear()
  }
})

it('adds an item loop and suggests array paths from the test payload', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockResolvedValue([])
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    fireEvent.click(screen.getByRole('button', { name: 'Test workflow' }))
    fireEvent.change(screen.getByLabelText('Test payload (JSON)'), {
      target: { value: '{"jobs":[{"title":"Engineer"}],"channel":"test"}' }
    })
    fireEvent.click(screen.getByRole('button', { name: 'Add Loop step' }))
    expect(screen.getByRole('button', { name: 'Output item of Loop over items' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Output done of Loop over items' })).toBeTruthy()
    const array = screen.getByRole('combobox', { name: 'Array path' })
    fireEvent.focus(array)
    const option = await screen.findByRole('option', { name: /payload\.jobs/ })
    expect(screen.queryByRole('option', { name: /payload\.channel/ })).toBeNull()
    fireEvent.click(option)
    expect((array as HTMLInputElement).value).toBe('payload.jobs')
    expect((screen.getByLabelText('Maximum items') as HTMLInputElement).value).toBe('100')
  } finally {
    view.unmount()
    query.clear()
  }
})

it('configures a bounded retry without an array and shows its completion ports', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockResolvedValue([])
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add Loop step' }))
    await chooseOption('Loop mode', 'Count or retry')
    expect(screen.queryByRole('combobox', { name: 'Array path' })).toBeNull()
    expect(screen.getByLabelText<HTMLInputElement>('Maximum attempts').value).toBe('5')
    expect(screen.getByRole('button', { name: 'Output done of Count loop' })).toBeTruthy()

    await chooseOption('Finish when', 'Success condition matches')
    await chooseOption('Operator', 'Greater than')
    fireEvent.change(screen.getByLabelText('JSON value'), { target: { value: '90' } })
    expect(screen.getByRole('button', { name: 'Output success of Retry loop' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Output exhausted of Retry loop' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Output done of Retry loop' })).toBeNull()

    await chooseOption('Loop mode', 'While condition is true')
    expect(screen.getByRole('group', { name: 'Continue condition' })).toBeTruthy()
    expect(screen.queryByRole('combobox', { name: 'Finish when' })).toBeNull()
    await chooseOption('Loop mode', 'For each item')
    expect(screen.getByRole('combobox', { name: 'Array path' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Output done of Loop over items' })).toBeTruthy()
  } finally {
    view.unmount()
    query.clear()
  }
})

it('formats the unsaved editor buffer and lets the user undo it without saving', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockClear()
  request.mockResolvedValue([])
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )

  // jsdom has no text geometry. CodeMirror measures the selection when format restores focus.
  const descriptors = Object.getOwnPropertyDescriptors(Range.prototype)
  Object.defineProperties(Range.prototype, {
    getClientRects: { configurable: true, value: () => [] },
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
  })

  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add Script step' }))
    await chooseOption('Language', 'JavaScript')
    const input = await screen.findByLabelText('Script source')
    const editor = EditorView.findFromDOM(input.closest<HTMLElement>('.cm-editor')!)!
    const replace = (insert: string) =>
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert } }))
    const format = () => fireEvent.click(screen.getByRole('button', { name: 'Format code' }))

    replace('const x={a:1}')
    format()
    await waitFor(() => expect(editor.state.doc.toString()).toContain('const x = { a: 1 };'))
    fireEvent.keyDown(input, { key: 'z', ctrlKey: true })
    expect(editor.state.doc.toString()).toBe('const x={a:1}')
    replace('const x = {')
    format()
    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(editor.state.doc.toString()).toBe('const x = {')
    expect(request.mock.calls.some(([call]) => call.method === 'PUT')).toBe(false)
  } finally {
    view.unmount()
    query.clear()
    for (const key of ['getClientRects', 'getBoundingClientRect']) {
      if (descriptors[key]) {
        Object.defineProperty(Range.prototype, key, descriptors[key])
      } else {
        Reflect.deleteProperty(Range.prototype, key)
      }
    }
  }
})

it('expands the same script editor and restores the inspector on Escape', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockResolvedValue([])
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add Script step' }))
    const panel = screen.getByRole('dialog', { name: 'Script editor' }) as HTMLDialogElement
    const editor = await screen.findByLabelText('Script source')
    panel.close = vi.fn(() => {
      panel.open = false
    })
    panel.showModal = vi.fn(() => {
      panel.open = true
    })
    panel.show = vi.fn(() => {
      panel.open = true
    })
    const expand = screen.getByRole('button', { name: 'Full-screen script editor' })
    fireEvent.click(expand)
    expect(panel.showModal).toHaveBeenCalledOnce()
    expect(within(panel).getByRole('button', { name: 'Format code' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Exit full-screen script editor' })).toBe(expand)
    expect(screen.getByLabelText('Script source')).toBe(editor)
    fireEvent.keyDown(editor, { key: 'Escape' })
    fireEvent(panel, new Event('cancel', { cancelable: true }))
    expect(panel.show).toHaveBeenCalledOnce()
    expect(screen.getByLabelText('Script source')).toBe(editor)
    expect(screen.getByRole('button', { name: 'Full-screen script editor' })).toBe(
      view.container.ownerDocument.activeElement
    )
  } finally {
    view.unmount()
    query.clear()
  }
})

it('highlights a Markdown prompt and preserves edits across full screen and workflow undo', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockClear()
  request.mockImplementation(async ({ method, body }) => (method === 'PUT' ? body : []))
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add Agent step' }))
    const panel = screen.getByRole<HTMLDialogElement>('dialog', { name: 'Prompt editor' })
    panel.close = vi.fn(() => {
      panel.open = false
    })
    panel.showModal = vi.fn(() => {
      panel.open = true
    })
    panel.show = vi.fn(() => {
      panel.open = true
    })

    const prompt = '# Review jobs\n\nUse `score` and [the tracker](https://example.com).'
    const input = await screen.findByRole('textbox', { name: 'Prompt' })
    const editor = EditorView.findFromDOM(input.closest<HTMLElement>('.cm-editor')!)!
    fireEvent.click(screen.getByRole('button', { name: 'Full-screen prompt editor' }))
    expect(panel.showModal).toHaveBeenCalledOnce()
    act(() => {
      editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: prompt } })
    })
    await waitFor(() => expect(syntaxTree(editor.state).toString()).toContain('ATXHeading1'))
    expect(within(input).getByText('Review jobs', { exact: false, selector: 'span' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Exit full-screen prompt editor' }))
    expect(screen.getByRole('textbox', { name: 'Prompt' })).toBe(input)
    expect(editor.state.doc.toString()).toBe(prompt)

    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    expect(screen.getByRole('textbox', { name: 'Prompt' }).textContent).not.toContain('Review jobs')
    fireEvent.click(screen.getByRole('button', { name: 'Redo' }))
    expect(screen.getByRole('textbox', { name: 'Prompt' }).textContent).toContain('Review jobs')
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() =>
      expect(request).toHaveBeenCalledWith(
        expect.objectContaining({
          method: 'PUT',
          body: expect.objectContaining({
            scenario: expect.objectContaining({
              steps: expect.arrayContaining([
                expect.objectContaining({ kind: 'agent', config: expect.objectContaining({ prompt }) })
              ])
            })
          })
        })
      )
    )
  } finally {
    view.unmount()
    query.clear()
  }
})

it('adds a trigger by click and a node by drag using only the current plugin catalog', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  let saved: Workflow | undefined
  request.mockImplementation(async ({ path, method, body }) => {
    if (path === '/api/workflows/blocks?profile=career') {
      return [
        {
          block: 'mail:new',
          version: 2,
          kind: 'plugin_trigger',
          title: 'New email',
          icon: 'mail',
          fields: { subject: 'string' }
        },
        { block: 'mail:flag', version: 1, kind: 'plugin_action', title: 'Flag', fields: {} },
        { block: 'mail:check', version: 1, kind: 'plugin_condition', title: 'Has subject', fields: {} }
      ]
    }

    if (method === 'PUT') {
      saved = body

      return saved
    }

    return saved ? [saved] : []
  })
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )

  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    const triggers = within(screen.getByRole('group', { name: 'Triggers' }))
    const nodes = within(screen.getByRole('group', { name: 'Nodes' }))
    const email = await triggers.findByRole('button', { name: /New email.*mail/ })
    const flag = nodes.getByRole('button', { name: /Flag.*mail/ })
    expect(nodes.getByRole('button', { name: /Has subject.*mail/ })).toBeTruthy()
    fireEvent.click(email)
    expect(screen.getByText('payload.subject')).toBeTruthy()

    const canvas = screen.getByLabelText('Workflow canvas')
    const data = new Map<string, string>()
    const dataTransfer = {
      setData: (key: string, value: string) => data.set(key, value),
      getData: (key: string) => data.get(key) ?? ''
    }
    fireEvent.dragStart(flag, { dataTransfer })
    fireEvent.drop(canvas, { dataTransfer, clientX: 210, clientY: 120 })
    fireEvent.drop(canvas, { dataTransfer: { getData: () => JSON.stringify(['mail:flag', 2, 'plugin_action']) } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() =>
      expect(saved?.scenario.steps[1]).toMatchObject({
        kind: 'plugin_trigger',
        config: { block: 'mail:new', version: 2, title: 'New email' }
      })
    )
    expect(saved?.scenario.steps).toHaveLength(3)
    expect(saved?.scenario.steps[2]).toMatchObject({
      kind: 'plugin_action',
      config: { block: 'mail:flag', version: 1 }
    })
  } finally {
    view.unmount()
    query.clear()
  }
})

it('configures fixed and upstream Channel inputs without carrying email destinations into SMS', async () => {
  const query = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  let saved: Workflow | undefined
  request.mockImplementation(async ({ path, method, body }) => {
    if (path === '/api/workflows/channels?profile=career') {
      return [
        { value: 'email', label: 'Email' },
        { value: 'sms', label: 'SMS (Twilio)' }
      ]
    }
    if (method === 'PUT') {
      saved = body
      return saved
    }
    return saved && path === '/api/workflows?profile=career' ? [saved] : []
  })
  const view = render(
    <QueryClientProvider client={query}>
      <WorkflowPage connection="local" profile="career" />
    </QueryClientProvider>
  )
  try {
    fireEvent.click(screen.getByRole('button', { name: 'New workflow' }))
    fireEvent.change(screen.getByLabelText('Workflow name'), { target: { value: 'Send report' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add Channel step' }))
    await waitFor(() => expect(screen.getByRole('combobox', { name: 'Channel' }).hasAttribute('disabled')).toBe(false))
    await chooseOption('Channel', 'Email')
    fireEvent.change(screen.getByLabelText('Email address'), { target: { value: 'reader@example.org' } })
    fireEvent.change(screen.getByLabelText('Subject'), { target: { value: 'Summary' } })
    await chooseOption('Message source', 'From workflow')
    fireEvent.change(screen.getByLabelText('Message path'), { target: { value: 'outputs.trigger.report' } })
    await chooseOption('Channel', 'SMS (Twilio)')
    expect(screen.queryByLabelText('Subject')).toBeNull()
    expect((screen.getByLabelText('Phone number') as HTMLInputElement).value).toBe('')
    await chooseOption('Phone number source', 'From workflow')
    fireEvent.change(screen.getByLabelText('Phone number path'), { target: { value: 'inputs.trigger.number' } })
    fireEvent.click(screen.getByRole('button', { name: /trigger · trigger/i }))
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'Connections' }), { button: 0 })
    await chooseOption('Target step', /Channel · channel-/i)
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() =>
      expect(saved?.scenario.steps[1].config).toEqual({
        platform: 'sms',
        recipient: { path: 'inputs.trigger.number' },
        body: { path: 'outputs.trigger.report' }
      })
    )
  } finally {
    view.unmount()
    query.clear()
  }
})
