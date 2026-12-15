// @vitest-environment jsdom
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $currentCwd } from '@/store/session'

import { PreviewServersButton } from './preview-servers-button'

const calls: Array<{ method: string; params: Record<string, unknown> }> = []
const recipe = { approved: false, command: 'npm run dev', cwd: 'web', id: 'r1', source: 'package.json scripts.dev' }
let servers: unknown[] = []
// Answers a list call itself when set (a delayed or per-folder reply); otherwise the shared rows.
let listReply: ((params: Record<string, unknown>) => Promise<unknown> | undefined) | null = null

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<object>()),
  requestGatewayForAgent: async (_connection: unknown, _profile: unknown, method: string, params: Record<string, unknown>) => {
    calls.push({ method, params })

    if (method === 'preview.servers.start') {
      if (!params.approve) {
        return { approval_required: true, recipe }
      }

      servers = [{ command: recipe.command, cwd: 'web', error: '', exit_code: null, id: 's1', lane: 'app-1a2b3c',
        log_tail: '', port: 41234, process_id: 'proc_1', recipe_id: 'r1', state: 'ready', url: 'http://127.0.0.1:41234' }]

      return { server: servers[0] }
    }

    if (method === 'preview.servers.restart') {
      return params.approve ? { server: servers[0] } : { approval_required: true, recipe }
    }

    if (method === 'preview.servers.stop') {
      return { stopped: 1 }
    }

    return (await listReply?.(params)) ?? { checkout: '/w/app', lane: 'app-1a2b3c', recipes: [recipe], servers }
  }
}))

vi.mock('@/i18n', () => ({ useI18n: () => ({ t: en }) }))

beforeEach(() => {
  calls.length = 0
  servers = []
  listReply = null
  $currentCwd.set('/w/app/web')
})

afterEach(cleanup)

describe('PreviewServersButton', () => {
  it('runs a never-approved command only after the user approves that exact command', async () => {
    const onNavigate = vi.fn()
    const view = render(<PreviewServersButton onNavigate={onNavigate} />)
    const copy = en.preview.web.servers

    fireEvent.click(view.getByRole('button', { name: copy.button }))
    fireEvent.click(await view.findByRole('button', { name: copy.run }))

    // The first click asks; it never sends an approval on the user's behalf.
    await view.findByText(copy.approveTitle)
    expect(calls.filter(c => c.method === 'preview.servers.start').map(c => c.params.approve)).toEqual([false])
    expect(view.getByText('npm run dev', { selector: 'pre' })).toBeTruthy()

    fireEvent.click(view.getByRole('button', { name: copy.approveRun }))
    await waitFor(() => expect(view.getByText('http://127.0.0.1:41234')).toBeTruthy())
    expect(calls.filter(c => c.method === 'preview.servers.start').map(c => c.params)).toEqual([
      { approve: false, cwd: '/w/app/web', recipe_id: 'r1' },
      { approve: true, cwd: '/w/app/web', recipe_id: 'r1' }
    ])

    fireEvent.click(view.getByText('http://127.0.0.1:41234'))
    expect(onNavigate).toHaveBeenCalledWith('http://127.0.0.1:41234')
  })

  it('approving a failed server again relaunches it in one call, and offers its address only once Ready', async () => {
    servers = [{ command: recipe.command, cwd: 'web', error: 'no answer on http://127.0.0.1:41234 after 60s',
      exit_code: null, id: 's1', lane: 'app-1a2b3c', log_tail: 'compiling', port: 41234, process_id: 'proc_1',
      recipe_id: 'r1', state: 'failed', url: 'http://127.0.0.1:41234' }]
    const onNavigate = vi.fn()
    const view = render(<PreviewServersButton onNavigate={onNavigate} />)
    const copy = en.preview.web.servers

    fireEvent.click(view.getByRole('button', { name: copy.button }))
    const address = await view.findByText('http://127.0.0.1:41234')
    expect(address.closest('button')).toBeNull()
    fireEvent.click(address)
    expect(onNavigate).not.toHaveBeenCalled()

    fireEvent.click(view.getByRole('button', { name: copy.restart }))
    fireEvent.click(await view.findByRole('button', { name: copy.approveRun }))
    await waitFor(() => expect(view.queryByText(copy.approveTitle)).toBeNull())
    expect(calls.filter(c => c.method !== 'preview.servers.list').map(c => [c.method, c.params.approve])).toEqual([
      ['preview.servers.restart', false],
      ['preview.servers.restart', true]
    ])
  })

  it('a late reply for the previous folder never shows, and every action targets the folder shown', async () => {
    const row = (id: string, command: string, port: number) => ({ command, cwd: '.', error: '', exit_code: null, id,
      lane: id, log_tail: '', port, process_id: `proc_${id}`, recipe_id: id, state: 'ready',
      url: `http://127.0.0.1:${port}` })
    let answerA: (value: unknown) => void = () => {}
    const lateA = new Promise(resolve => (answerA = resolve))
    listReply = params => params.cwd === '/w/app' ? lateA : Promise.resolve({ checkout: '/w/lane-b', lane: 'lane-b',
      recipes: [], servers: [row('b1', 'npm run dev (lane b)', 41309)] })
    $currentCwd.set('/w/app')
    const view = render(<PreviewServersButton onNavigate={vi.fn()} />)
    const copy = en.preview.web.servers

    // The popover stays open (a pinned Browser) while the chat moves to lane B, before A's list answers.
    fireEvent.click(view.getByRole('button', { name: copy.button }))
    $currentCwd.set('/w/lane-b')
    await view.findByText('npm run dev (lane b)')
    answerA({ checkout: '/w/app', lane: 'app', recipes: [], servers: [row('a1', 'npm run dev (app)', 41593)] })
    await lateA
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(view.queryByText('npm run dev (app)')).toBeNull()

    fireEvent.click(view.getByRole('button', { name: copy.stopAll }))
    await waitFor(() => expect(calls.some(c => c.method === 'preview.servers.stop')).toBe(true))
    expect(calls.filter(c => c.method === 'preview.servers.stop').map(c => c.params.cwd)).toEqual(['/w/lane-b'])
  })

  it("a pending approval belongs to its folder and closes when the folder changes", async () => {
    const view = render(<PreviewServersButton onNavigate={vi.fn()} />)
    const copy = en.preview.web.servers

    fireEvent.click(view.getByRole('button', { name: copy.button }))
    fireEvent.click(await view.findByRole('button', { name: copy.run }))
    await view.findByText(copy.approveTitle)
    $currentCwd.set('/w/lane-b/web')
    await waitFor(() => expect(view.queryByText(copy.approveTitle)).toBeNull())
    expect(calls.filter(c => c.method === 'preview.servers.start').map(c => c.params.approve)).toEqual([false])
  })

  it('Escape closes the popover without reaching the Browser pane (where Escape means Back)', async () => {
    const paneKeys = vi.fn()
    const view = render(
      <div onKeyDown={event => paneKeys(event.key)}>
        <PreviewServersButton onNavigate={vi.fn()} />
      </div>
    )
    const copy = en.preview.web.servers

    fireEvent.click(view.getByRole('button', { name: copy.button }))
    const run = await view.findByRole('button', { name: copy.run })
    fireEvent.keyDown(run, { key: 'Escape' })
    await waitFor(() => expect(view.queryByRole('button', { name: copy.run })).toBeNull())
    expect(paneKeys).not.toHaveBeenCalledWith('Escape')
  })
})
