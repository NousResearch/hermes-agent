// @vitest-environment jsdom
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $currentCwd } from '@/store/session'

import { PreviewServersButton } from './preview-servers-button'

const calls: Array<{ method: string; params: Record<string, unknown> }> = []
const recipe = { approved: false, command: 'npm run dev', cwd: 'web', id: 'r1', source: 'package.json scripts.dev' }
let servers: unknown[] = []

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

    return { checkout: '/w/app', lane: 'app-1a2b3c', recipes: [recipe], servers }
  }
}))

vi.mock('@/i18n', () => ({ useI18n: () => ({ t: en }) }))

beforeEach(() => {
  calls.length = 0
  servers = []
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
})
