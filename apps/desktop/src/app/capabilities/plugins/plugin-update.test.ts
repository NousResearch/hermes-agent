// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { $notifications } from '@/store/notifications'

import { runPluginUpdate } from './plugin-update'

const p = en.skills.plugins
const tern = { catalog_name: undefined, name: 'hermes-tern' }

const caution = {
  ok: false,
  scan_blocked: true,
  scan_verdict: 'caution',
  scan_findings: [{ category: 'execution', description: 'eval', file: 'helper.py', line: 1, severity: 'high' }]
}

const review = (revision: string, python_dependencies: string[] = ['httpx-sse==0.4.0']) => ({
  ok: false,
  consent_required: true,
  sha: revision,
  delta: {},
  delta_lines: ['Python packages it installs'],
  update_review: {
    revision,
    delta: { tools: ['alerts'] },
    delta_lines: ['tools: alerts'],
    python_dependencies,
    packaging_only: python_dependencies.length === 0,
    activation_required: true
  }
})

const FIRST = 'a'.repeat(40)
const SECOND = 'b'.repeat(40)

/** Answer the open dialog, returning what it said. */
async function answer(yes: boolean): Promise<string> {
  await vi.waitFor(() => expect($confirmRequest.get()).not.toBeNull())
  const text = String($confirmRequest.get()?.description ?? '')

  settleConfirm(yes)

  return text
}

const sent = (request: ReturnType<typeof vi.fn>, call: number) => request.mock.calls[call][1]

afterEach(() => {
  settleConfirm(false)
  $notifications.set([])
})

describe('runPluginUpdate review', () => {
  it('lists everything in one dialog and approves exactly what it showed, by its full commit', async () => {
    const request = vi.fn().mockResolvedValueOnce(review(FIRST)).mockResolvedValueOnce({ ok: true })
    const done = runPluginUpdate(request, tern, null, p)
    const shown = await answer(true)

    expect(await done).toEqual({ kind: 'applied' })
    expect(shown.split('\n')).toEqual([
      p.updateReviewBody('hermes-tern', 'a'.repeat(8)),
      'tools: alerts',
      p.updateReviewPackages('httpx-sse==0.4.0'),
      p.updateReviewTurnsOn('hermes-tern')
    ])
    // A backend that sent no review yet may reject the field, so the first request never carries it.
    expect(sent(request, 0)).toEqual({ action: 'update', name: 'hermes-tern' })
    expect(sent(request, 1)).toEqual({
      action: 'update',
      name: 'hermes-tern',
      update_approval: {
        revision: FIRST,
        delta: { tools: ['alerts'] },
        python_dependencies: ['httpx-sse==0.4.0'],
        packaging_only: false,
        activation_required: true
      }
    })
  })

  it('asks again when the source moved, saying so, and stops on cancel', async () => {
    const request = vi.fn().mockResolvedValueOnce(review(FIRST)).mockResolvedValueOnce(review(SECOND, []))
    const done = runPluginUpdate(request, tern, null, p)

    await answer(true)
    await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(2))
    const again = await answer(false)

    expect(again).toContain(p.updateReviewChanged)
    expect(again).toContain('b'.repeat(8))
    expect(again).toContain(p.updateReviewPackaging)
    expect((await done).kind).toBe('consent')
    expect(request).toHaveBeenCalledTimes(2)
  })

  it('holds an accepted caution scan to the commit it was shown for', async () => {
    const request = vi
      .fn()
      .mockResolvedValueOnce({ ...caution, sha: FIRST })
      .mockResolvedValueOnce({ ...caution, sha: SECOND })
      .mockResolvedValueOnce(review(SECOND))
      .mockResolvedValueOnce({ ok: true })

    const done = runPluginUpdate(request, tern, null, p)

    const dialogs: string[] = []

    for (const calls of [1, 2, 3]) {
      await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(calls))
      dialogs.push(await answer(true))
    }

    expect(await done).toEqual({ kind: 'applied' })
    // The review of the commit whose scan was just accepted is a first question, not a changed update.
    expect(dialogs[2]).not.toContain(p.updateReviewChanged)
    expect(sent(request, 1)).toMatchObject({ force: true, update_approval: { revision: FIRST } })
    expect(sent(request, 2)).toMatchObject({ force: true, update_approval: { revision: SECOND } })
    expect(sent(request, 3)).toMatchObject({
      force: true,
      update_approval: { revision: SECOND, python_dependencies: ['httpx-sse==0.4.0'] }
    })
  })

  it('an older backend that keeps asking is reported, never sent the new field or treated as done', async () => {
    const request = vi
      .fn()
      .mockResolvedValue({ consent_required: true, sha: FIRST, delta_lines: ['tools: alerts'] })

    const done = runPluginUpdate(request, { ...tern, catalog_name: 'tern' }, null, p)

    await answer(true)

    expect((await done).kind).toBe('consent')
    expect(sent(request, 1)).toEqual({ action: 'update', name: 'hermes-tern', accept_capabilities: true })
    expect(request).toHaveBeenCalledTimes(2)
    expect($notifications.get().some(n => n.kind === 'error')).toBe(true)
  })
})

describe('runPluginUpdate scan override', () => {
  it('shows a caution finding, and only "Update anyway" retries the update with force', async () => {
    const request = vi.fn().mockResolvedValueOnce(caution).mockResolvedValueOnce({ ok: true, unchanged: false })

    const done = runPluginUpdate(request, tern, null, p)

    await vi.waitFor(() => expect($confirmRequest.get()?.title).toBe(p.updateScanTitle('hermes-tern')))
    expect($confirmRequest.get()?.description).toContain('HIGH  helper.py:1  eval')
    expect($confirmRequest.get()?.destructive).toBe(true)
    expect(request).toHaveBeenCalledTimes(1)

    settleConfirm(true)

    expect(await done).toEqual({ kind: 'applied' })
    expect(request).toHaveBeenNthCalledWith(
      2,
      'plugins.manage',
      expect.objectContaining({ action: 'update', force: true, name: 'hermes-tern' }),
      expect.any(Number)
    )
  })

  it('cancel leaves the plugin alone, and a dangerous verdict never offers the override', async () => {
    const cancelled = vi.fn().mockResolvedValue(caution)
    const done = runPluginUpdate(cancelled, tern, null, p)

    await vi.waitFor(() => expect($confirmRequest.get()).not.toBeNull())
    settleConfirm(false)
    expect((await done).kind).toBe('scan')
    expect(cancelled).toHaveBeenCalledTimes(1)

    const dangerous = vi.fn().mockResolvedValue({ ...caution, scan_verdict: 'dangerous' })

    expect((await runPluginUpdate(dangerous, tern, null, p)).kind).toBe('scan')
    expect($confirmRequest.get()).toBeNull()
    expect(dangerous).toHaveBeenCalledTimes(1)
  })
})
