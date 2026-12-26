import { beforeEach, describe, expect, it, vi } from 'vitest'

const revealTreePane = vi.hoisted(() => vi.fn())

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  revealTreePane: (...args: unknown[]) => revealTreePane(...args)
}))

import { revealWorkspaceOnFreshDraft } from './fresh-draft-options'

beforeEach(() => {
  revealTreePane.mockReset()
})

describe('revealWorkspaceOnFreshDraft', () => {
  it('reveals workspace by default and skips revealing on cold restore (revealWorkspace: false)', () => {
    revealWorkspaceOnFreshDraft({ preserveRoute: true })
    expect(revealTreePane).toHaveBeenCalledExactlyOnceWith('workspace')

    revealTreePane.mockReset()
    revealWorkspaceOnFreshDraft({ preserveRoute: true, revealWorkspace: false })
    expect(revealTreePane).not.toHaveBeenCalled()
  })
})
