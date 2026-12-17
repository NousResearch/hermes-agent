// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const preview = vi.hoisted(() => ({
  normalize: vi.fn(async (path: string) => ({ kind: 'file', path, source: path })),
  open: vi.fn()
}))

vi.mock('@/lib/local-preview', () => ({ normalizeOrLocalPreviewTarget: preview.normalize }))
vi.mock('@/store/preview', () => ({ openPreview: preview.open }))

import { PortalPathResults } from './portal-path-results'
import type { AgentProjectPathHit } from './use-project-path-search'

const hit = (kind: AgentProjectPathHit['kind'], display: string, path: null | string, profile = 'default') => ({
  connectionId: 'machine-b',
  display,
  kind,
  path,
  profile,
  project_id: `p_${display}`,
  project_name: display.split('/')[0]
})

afterEach(() => {
  cleanup()
  preview.normalize.mockClear()
  preview.open.mockClear()
})

describe('project and file answers in sidebar search', () => {
  it('steps into a project or folder, and opens a file in the preview', async () => {
    const onQuery = vi.fn()

    render(
      <PortalPathResults
        hits={[
          hit('project', 'Project A', null),
          hit('directory', 'Project A/docs', '/w/a/docs'),
          hit('file', 'Project A/Notes.md', '/w/a/Notes.md')
        ]}
        onQuery={onQuery}
      />
    )

    fireEvent.click(screen.getByRole('button', { name: /^Project A$/ }))
    fireEvent.click(screen.getByRole('button', { name: /Project A\/docs/ }))
    expect(onQuery.mock.calls).toEqual([['Project A/'], ['Project A/docs/']])
    expect(preview.open).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: /Notes\.md/ }))
    await waitFor(() => expect(preview.open).toHaveBeenCalledTimes(1))
    // Read and kept under the agent that answered (machine B's `default`), not the chat on screen.
    expect(preview.normalize).toHaveBeenCalledWith('/w/a/Notes.md', null, {
      owner: { connectionId: 'machine-b', profile: 'default' }
    })
    expect(preview.open.mock.calls[0].slice(3)).toEqual(['default', 'machine-b'])
    expect(onQuery).toHaveBeenCalledTimes(2)
  })

  it('names the agent only when two agents answered, and shows nothing without answers', () => {
    const { container, rerender } = render(<PortalPathResults hits={[]} onQuery={() => undefined} />)
    expect(container.innerHTML).toBe('')

    rerender(
      <PortalPathResults
        hits={[
          hit('file', 'Project A/Notes.md', '/w/a/Notes.md'),
          hit('file', 'Project A/Notes.md', '/x/a/Notes.md', 'work')
        ]}
        onQuery={() => undefined}
      />
    )
    const rows = screen.getAllByRole('button', { name: /Notes\.md/ })
    expect(rows.map(row => row.textContent)).toEqual(['Project A/Notes.mddefault', 'Project A/Notes.mdwork'])
  })
})
