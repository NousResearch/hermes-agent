import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { normalizeImageBrief, restErrorDetail, targetChanged } from './image-brief'
import { ImageBriefDialog } from './image-brief-dialog'

const api = vi.hoisted(() => ({ calls: [] as { body?: unknown; method?: string; path: string }[], reply: vi.fn() }))

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApi: (request: { body?: unknown; method?: string; path: string }) => {
    api.calls.push(request)

    return api.reply(request)
  }
}))

const SQUARE_ONLY = { model: 'square-1', provider: 'Square fixture', shapes: { square: '1024x1024' } }
const PORTRAIT_BRIEF = { preserve_text: 'SUMMER SALE', reference: '', shape: 'portrait', starter: 'poster' }

function state(overrides: Record<string, unknown> = {}) {
  return {
    backend: SQUARE_ONLY,
    brief: PORTRAIT_BRIEF,
    choices: { shapes: ['landscape', 'square', 'portrait'], starters: ['poster', 'banner'] },
    confirmed: null,
    exists: true,
    plan: {
      converted: true,
      intent: 'portrait',
      status: 'draft',
      target: { model: 'square-1', provider: 'Square fixture', shape: 'square', size: '1024x1024' }
    },
    ...overrides
  }
}

afterEach(() => {
  cleanup()
  api.calls.length = 0
  api.reply.mockReset()
})

describe('image brief dialog', () => {
  it('shows the active backend and the conversion, saves only edited fields, and never generates', async () => {
    api.reply.mockResolvedValue(state())
    render(<ImageBriefDialog onOpenChange={() => {}} open scope={{ profile: 'work' }} />)

    await waitFor(() => expect(screen.getByTestId('image-brief-converted').textContent).toContain('Portrait'))
    expect(screen.getByTestId('image-brief-backend').textContent).toContain('Square fixture · square-1')
    expect(screen.getByTestId('image-brief-converted').textContent).toContain('Square (1024x1024)')
    expect((screen.getByLabelText(/Text to keep exactly/) as HTMLTextAreaElement).value).toBe('SUMMER SALE')
    // Text, reference and starter are notes: the dialog never claims they reach the image.
    expect(screen.getByTestId('image-brief-draft-only').textContent).toContain('not sent')
    expect(screen.getByTestId('image-brief-dialog').textContent).not.toContain('word for word')
    expect(screen.getByTestId('image-brief-resolved').textContent).toBe('Will render: Square (1024x1024)')

    fireEvent.change(screen.getByLabelText(/Reference image/), { target: { value: '~/ref.png' } })
    // Unsaved edits cannot be confirmed: the user confirms what is saved.
    expect((screen.getByTestId('image-brief-confirm') as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(screen.getByTestId('image-brief-save'))

    await waitFor(() => expect(api.calls.some(c => c.method === 'PATCH')).toBe(true))
    expect(api.calls.find(c => c.method === 'PATCH')).toMatchObject({
      body: { reference: '~/ref.png' },
      path: '/api/image-brief?profile=work'
    })
    // Every request stays on the brief routes: nothing sends a turn or renders an image.
    expect(api.calls.every(c => c.path.startsWith('/api/image-brief'))).toBe(true)
  })

  it('names a changed target and confirms exactly what was shown, re-rendering on a stale refusal', async () => {
    const pinned = { model: 'portrait-1', provider: 'Old backend', shape: 'portrait', size: '768x1344' }
    api.reply.mockImplementation(async (request: { method?: string }) => {
      if (request.method === 'POST') {
        throw new Error(
          `409: ${JSON.stringify({ detail: { code: 'stale', message: 'moved', state: state({ confirmed: null }) } })}`
        )
      }

      return state({ confirmed: pinned, plan: { ...state().plan, status: 'needs_reconfirm' } })
    })
    render(<ImageBriefDialog onOpenChange={() => {}} open scope={{ profile: 'work' }} />)

    await waitFor(() => expect(screen.getByTestId('image-brief-changed').textContent).toContain('Old backend'))
    expect(screen.getByTestId('image-brief-changed').textContent).toContain('Square fixture · square-1')
    const confirm = screen.getByTestId('image-brief-confirm')
    expect(confirm.textContent).toBe('Confirm new target')

    expect(screen.queryByTestId('image-brief-stale')).toBeNull()

    fireEvent.click(confirm)
    await waitFor(() => expect(screen.getByTestId('image-brief-status').textContent).toBe('Draft, not confirmed'))
    // The refusal is visible, not a silent re-render: nothing was confirmed and the user must review.
    const stale = screen.getByTestId('image-brief-stale')
    expect(stale.getAttribute('role')).toBe('alert')
    expect(stale.textContent).toContain('Nothing was confirmed')
    expect(api.calls.find(c => c.method === 'POST')).toMatchObject({
      body: { brief: PORTRAIT_BRIEF, target: { provider: 'Square fixture', shape: 'square', size: '1024x1024' } },
      path: '/api/image-brief/confirm?profile=work'
    })
  })

  it('always names the resolved shape and size, including when no shape is set', async () => {
    api.reply.mockResolvedValue(
      state({
        brief: { ...PORTRAIT_BRIEF, shape: '' },
        plan: { ...state().plan, converted: false, intent: '' }
      })
    )
    render(<ImageBriefDialog onOpenChange={() => {}} open scope={{ profile: 'work' }} />)

    await waitFor(() =>
      expect(screen.getByTestId('image-brief-resolved').textContent).toBe(
        'Shape not set: will render Square (1024x1024)'
      )
    )
    expect(screen.queryByTestId('image-brief-converted')).toBeNull()
  })

  it('recovers a damaged brief: explains it, and clears only after an explicit confirmation', async () => {
    let damaged = true
    api.reply.mockImplementation(async (request: { method?: string }) => {
      if (request.method === 'DELETE') {
        damaged = false

        return state({ brief: { preserve_text: '', reference: '', shape: '', starter: '' }, exists: false })
      }

      if (damaged) {
        throw new Error(`409: ${JSON.stringify({ detail: { code: 'brief_unreadable', message: 'bad json' } })}`)
      }

      return state()
    })
    render(<ImageBriefDialog onOpenChange={() => {}} open scope={{ profile: 'work' }} />)

    await waitFor(() => expect(screen.getByTestId('image-brief-unreadable').textContent).toContain('damaged'))
    expect(screen.queryByText('Could not load the image brief from this backend.')).toBeNull()
    expect((screen.getByTestId('image-brief-save') as HTMLButtonElement).disabled).toBe(true)
    expect((screen.getByTestId('image-brief-confirm') as HTMLButtonElement).disabled).toBe(true)

    // Clear is reachable without a loaded state, but asks first; Cancel deletes nothing.
    fireEvent.click(screen.getByTestId('image-brief-clear'))
    expect(screen.getByTestId('image-brief-clear-confirm').textContent).toContain('can’t be recovered')
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(api.calls.some(c => c.method === 'DELETE')).toBe(false)

    fireEvent.click(screen.getByTestId('image-brief-clear'))
    fireEvent.click(screen.getByTestId('image-brief-clear-yes'))
    await waitFor(() => expect(screen.getByTestId('image-brief-status').textContent).toBe('Draft, not confirmed'))
    expect(api.calls.filter(c => c.method === 'DELETE')).toEqual([
      expect.objectContaining({ path: '/api/image-brief?profile=work' })
    ])
    expect(screen.queryByTestId('image-brief-unreadable')).toBeNull()
  })
})

describe('image brief wire', () => {
  it('distinguishes providers with identical labels and ignores label-only renames', () => {
    const pinned = { ...state().plan.target, provider_id: 'square-a' }
    const changed = (overrides: Record<string, string>) =>
      normalizeImageBrief({
        confirmed: pinned,
        plan: { target: { ...pinned, ...overrides } }
      })
    expect(targetChanged(changed({ provider_id: 'square-b' }))).toBe(true)
    expect(targetChanged(changed({ provider: 'New label' }))).toBe(false)
  })

  it('reads a partial payload with defaults and parses the bridge error envelope', () => {
    const read = normalizeImageBrief({ brief: { shape: 'square' } })

    expect(read.brief).toEqual({ preserve_text: '', reference: '', shape: 'square', starter: '' })
    expect(read.status).toBe('draft')
    expect(read.shapes).toEqual(['landscape', 'square', 'portrait'])
    expect(
      restErrorDetail(
        new Error(`Error invoking remote method 'hermes:api': Error: 404: {"detail":{"code":"no_brief"}}`)
      )
    ).toEqual({ detail: { code: 'no_brief' }, status: 404 })
  })
})
