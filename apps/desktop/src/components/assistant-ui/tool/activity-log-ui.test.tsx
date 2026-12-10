import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $customMcpIcons, setCustomMcpIcon } from '../../../store/custom-mcp-icons'
import { reasoningSnippet } from '../thread/message-parts'
import { TurnWorkSummary } from '../thread/turn-work-fold'

import { CustomMcpIconPicker, McpServerIcon } from './mcp-tool-icon'

afterEach(() => {
  cleanup()
  $customMcpIcons.set({})
})

describe('TurnWorkSummary (inline Activity Log header)', () => {
  it('renders stage pills, failure badge, and toggles aria-expanded', () => {
    const onToggle = vi.fn()
    const { getByRole, getByText } = render(
      <TurnWorkSummary
        durationS={12}
        onToggle={onToggle}
        open={false}
        overview={{
          failedCount: 1,
          pills: [
            { count: 3, label: '3 read', stage: 'explore' },
            { count: 2, label: '2 edited', stage: 'edit' },
            { count: 1, label: '1 memory', stage: 'memory' }
          ],
          totalTools: 6
        }}
        userDevice={false}
      />
    )

    const toggle = getByRole('button')
    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    expect(getByText('Worked for 12s')).toBeTruthy()
    expect(getByText('3 read')).toBeTruthy()
    expect(getByText('2 edited')).toBeTruthy()
    expect(getByText('1 memory')).toBeTruthy()
    expect(getByText('1 failed')).toBeTruthy()
    expect(toggle.querySelectorAll('.activity-log-pill-icon').length).toBe(3)

    fireEvent.click(toggle)
    expect(onToggle).toHaveBeenCalledTimes(1)
  })

  it('renders interactive stage and error filter pills when open', () => {
    const onFilterChange = vi.fn()
    const { getByRole } = render(
      <TurnWorkSummary
        activeFilter="mcp"
        durationS={48}
        onFilterChange={onFilterChange}
        onToggle={vi.fn()}
        open={true}
        overview={{
          failedCount: 1,
          pills: [
            { count: 3, label: '3 connected', stage: 'mcp' },
            { count: 2, label: '2 memory', stage: 'memory' }
          ],
          totalTools: 5
        }}
        userDevice={false}
      />
    )

    const mcpFilter = getByRole('button', { name: '3 connected' })
    const failedFilter = getByRole('button', { name: '1 failed' })
    const clearBtn = getByRole('button', { name: 'All' })

    expect(mcpFilter.getAttribute('aria-pressed')).toBe('true')
    expect(failedFilter.getAttribute('aria-pressed')).toBe('false')

    fireEvent.click(mcpFilter)
    expect(onFilterChange).toHaveBeenCalledWith(null)

    fireEvent.click(failedFilter)
    expect(onFilterChange).toHaveBeenCalledWith('failed')

    fireEvent.click(clearBtn)
    expect(onFilterChange).toHaveBeenCalledWith(null)
  })

  it('renders inline search with match count, stage filters, collapse-all, and copy trace when open', () => {
    const onFilterChange = vi.fn()
    const onSearchChange = vi.fn()
    const onToggleAllStages = vi.fn()
    const onCopyTrace = vi.fn()

    const { getByLabelText, getByRole, getByText } = render(
      <TurnWorkSummary
        activeFilter={null}
        allStagesCollapsed={false}
        durationS={48}
        onCopyTrace={onCopyTrace}
        onFilterChange={onFilterChange}
        onSearchChange={onSearchChange}
        onToggle={vi.fn()}
        onToggleAllStages={onToggleAllStages}
        open={true}
        overview={{
          failedCount: 1,
          pills: [
            { count: 3, label: '3 connected', stage: 'mcp' },
            { count: 2, label: '2 memory', stage: 'memory' }
          ],
          totalTools: 5
        }}
        searchMatchCount={2}
        searchQuery="INF-412"
        userDevice={false}
      />
    )

    expect(getByText('2/5')).toBeTruthy()
    fireEvent.click(getByRole('button', { name: '3 connected' }))
    expect(onFilterChange).toHaveBeenCalledWith('mcp')

    fireEvent.change(getByLabelText('Filter activity steps'), { target: { value: 'github' } })
    expect(onSearchChange).toHaveBeenCalledWith('github')

    fireEvent.click(getByRole('button', { name: 'Collapse all stages' }))
    expect(onToggleAllStages).toHaveBeenCalledTimes(1)

    fireEvent.click(getByRole('button', { name: 'Copy activity trace' }))
    expect(onCopyTrace).toHaveBeenCalledTimes(1)
  })

  it('marks copy copied only after an async trace copy resolves', async () => {
    let resolveCopy!: () => void
    const onCopyTrace = vi.fn(
      () =>
        new Promise<void>(resolve => {
          resolveCopy = resolve
        })
    )
    const { getByRole } = render(
      <TurnWorkSummary
        durationS={4}
        onCopyTrace={onCopyTrace}
        onFilterChange={vi.fn()}
        onToggle={vi.fn()}
        open={true}
        overview={{ failedCount: 0, pills: [], totalTools: 1 }}
        userDevice={false}
      />
    )

    fireEvent.click(getByRole('button', { name: 'Copy activity trace' }))
    expect(onCopyTrace).toHaveBeenCalledTimes(1)
    expect(getByRole('button', { name: 'Copy activity trace' })).toBeTruthy()

    resolveCopy()
    await waitFor(() => expect(getByRole('button', { name: 'Copied activity trace' })).toBeTruthy())
  })

  it('shows copy error rather than copied when the clipboard write rejects', async () => {
    const onCopyTrace = vi.fn().mockRejectedValue(new Error('denied'))
    const { container, getByRole } = render(
      <TurnWorkSummary
        durationS={4}
        onCopyTrace={onCopyTrace}
        onFilterChange={vi.fn()}
        onToggle={vi.fn()}
        open={true}
        overview={{ failedCount: 0, pills: [], totalTools: 1 }}
        userDevice={false}
      />
    )

    fireEvent.click(getByRole('button', { name: 'Copy activity trace' }))
    await waitFor(() => expect(getByRole('button', { name: 'Copy activity trace failed' })).toBeTruthy())
    expect(container.querySelector('.activity-log-util-btn-copied')).toBeNull()
  })

  it('renders collapse-all only when provided and no native button titles', () => {
    const { container, queryByRole } = render(
      <TurnWorkSummary
        durationS={4}
        onFilterChange={vi.fn()}
        onToggle={vi.fn()}
        open={true}
        overview={{ failedCount: 0, pills: [], totalTools: 1 }}
        userDevice={false}
      />
    )

    expect(queryByRole('button', { name: 'Collapse all stages' })).toBeNull()
    for (const button of container.querySelectorAll('button')) {
      expect(button.hasAttribute('title')).toBe(false)
    }
  })

  it('renders and toggles the thinking filter chip when thoughts are counted', () => {
    const onFilterChange = vi.fn()
    const { getByRole } = render(
      <TurnWorkSummary
        activeFilter={null}
        durationS={4}
        onFilterChange={onFilterChange}
        onToggle={vi.fn()}
        open={true}
        overview={{ failedCount: 0, pills: [], thoughtCount: 2, totalTools: 1 }}
        userDevice={false}
      />
    )

    const chip = getByRole('button', { name: '2 thoughts' })
    expect(chip.getAttribute('data-stage')).toBe('thinking')
    fireEvent.click(chip)
    expect(onFilterChange).toHaveBeenCalledWith('thinking')
  })
})

describe('McpServerIcon', () => {
  it('renders custom emoji override when set in store', () => {
    setCustomMcpIcon('my-mcp', { kind: 'emoji', value: '⚡' })

    const { getByText } = render(<McpServerIcon identity={{ displayName: 'My MCP', kind: 'mcp', server: 'my-mcp' }} />)

    expect(getByText('⚡')).toBeTruthy()
  })

  it('renders curated brand icon for known connector servers', () => {
    const { container } = render(<McpServerIcon identity={{ displayName: 'GitHub', kind: 'mcp', server: 'github' }} />)

    expect(container.querySelector('[data-mcp-icon="brand"] svg')).toBeTruthy()
  })

  it('renders fallback monogram for unknown MCP server without custom icon', () => {
    const { getByText } = render(
      <McpServerIcon identity={{ displayName: 'Acme Corp', kind: 'mcp', server: 'acme-corp' }} />
    )

    expect(getByText('A')).toBeTruthy()
  })
})


describe('reasoningSnippet', () => {
  it('drops raw markdown fences and horizontal rules while unwrapping links', () => {
    expect(reasoningSnippet('```json\n---\n[link](https://example.com)', false)).toBe('link')
  })
})

describe('CustomMcpIconPicker', () => {
  it('uses accessible labels without native button tooltips', () => {
    const { container, getByLabelText } = render(
      <CustomMcpIconPicker identity={{ displayName: 'Linear', kind: 'mcp', server: 'linear' }} />
    )

    expect(getByLabelText('Customize icon for Linear')).toBeTruthy()
    for (const button of container.querySelectorAll('button')) {
      expect(button.hasAttribute('title')).toBe(false)
    }
  })
})
