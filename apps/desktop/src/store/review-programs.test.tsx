// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestProfile } from '@/api/client'
import { ConfirmHost } from '@/components/confirm-host'
import { I18nProvider } from '@/i18n'

import { withRepoPrograms } from './review-programs'
import { $shellChoice } from './shell-variant'

// The two shapes a refusal arrives in: Electron keeps only the message, REST answers with a body.
const refusals = {
  electron: (found: object) =>
    new Error(
      `Error invoking remote method 'hermes:git:review:commit': Error: review_programs: ${JSON.stringify({ code: 'review_programs', ...found })}`
    ),
  rest: (found: object) => new Error(`409: ${JSON.stringify({ detail: { code: 'review_programs', message: 'm', ...found } })}`)
}

const HOOKS = { hooks: ['pre-commit', 'pre-push'], settings: [] }
const CHAT = { backend: 'docker', sessionId: 's' }
const RUN = 'Run them (I trust this repository)'
const SKIP = 'Continue without them'

// A write that refuses until it gets an answer, like both git paths.
function guarded(error: Error) {
  return vi.fn(async ({ programs }: { programs?: string }) => {
    if (!programs) {
      throw error
    }

    return programs
  })
}

beforeEach(() => {
  render(
    <I18nProvider>
      <ConfirmHost />
    </I18nProvider>
  )
})

afterEach(() => {
  cleanup()
  setApiRequestProfile(null)
  $shellChoice.set(null)
})

describe('withRepoPrograms', () => {
  it.each(Object.entries(refusals))('sends the clicked answer with that one write (%s)', async (_path, refusal) => {
    for (const [button, answer] of [
      [RUN, 'run'],
      [SKIP, 'skip']
    ]) {
      const write = guarded(refusal(HOOKS))
      const done = withRepoPrograms(CHAT, write)

      expect(await screen.findByRole('dialog')).toHaveProperty('textContent', expect.stringContaining('on this computer, outside any sandbox'))
      expect(screen.getByText(/pre-commit\s+pre-push/)).toBeTruthy()
      expect(write).toHaveBeenCalledTimes(1)
      fireEvent.click(screen.getByRole('button', { name: button }))
      expect(await done).toBe(answer)
      expect(write.mock.calls.map(([options]) => options)).toEqual([
        { ...CHAT, programs: undefined },
        { ...CHAT, programs: answer }
      ])
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    }
  })

  it.each([true, false])('opens on Cancel, and every way out of it writes nothing (redesign: %s)', async redesign => {
    $shellChoice.set(redesign)

    for (const dismiss of [
      () => fireEvent.click(screen.getByRole('button', { name: 'Cancel' })),
      () => fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' }),
      ...(redesign ? [] : [() => fireEvent.click(screen.getByRole('button', { name: 'Close' }))])
    ]) {
      const write = guarded(refusals.electron(HOOKS))
      const done = withRepoPrograms(CHAT, write)

      await screen.findByRole('dialog')

      const cancel = screen.getByRole('button', { name: 'Cancel' })

      await waitFor(() => expect(cancel.ownerDocument.activeElement).toBe(cancel))
      fireEvent.keyDown(cancel, { key: 'Enter' })
      expect(write).toHaveBeenCalledTimes(1)
      dismiss()
      expect(await done).toBeNull()
      expect(write).toHaveBeenCalledTimes(1)
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    }
  })

  it('offers only run or cancel when a git setting names a program', async () => {
    const done = withRepoPrograms(CHAT, guarded(refusals.rest({ hooks: ['pre-commit'], settings: ['filter.a\n\u202eb.clean'] })))

    expect(await screen.findByText('filter.a b.clean')).toBeTruthy()
    expect(screen.queryByRole('button', { name: SKIP })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(await done).toBeNull()
  })

  it('drops the answer when the window moved to another profile meanwhile', async () => {
    const write = guarded(refusals.rest(HOOKS))
    const done = withRepoPrograms(CHAT, write)

    await screen.findByRole('dialog')
    setApiRequestProfile('other')
    fireEvent.click(screen.getByRole('button', { name: SKIP }))
    expect(await done).toBeNull()
    expect(write).toHaveBeenCalledTimes(1)
  })

  it('asks nothing when the write goes through, and passes other failures on', async () => {
    expect(await withRepoPrograms(CHAT, async () => 'ok')).toBe('ok')
    await expect(withRepoPrograms(CHAT, () => Promise.reject(new Error('nothing to commit')))).rejects.toThrow('nothing to commit')
    expect(screen.queryByRole('dialog')).toBeNull()
  })
})
