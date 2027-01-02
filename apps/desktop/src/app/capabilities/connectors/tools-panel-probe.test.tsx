import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { Probe } from '../mcp/mcp-status'
import type { McpServersController } from '../mcp/use-mcp-servers'

import type { ToolsListProps } from './tools-list'
import { LocalToolsPanel } from './tools-panel'
import type { ConnectorCardModel } from './types'

vi.mock('./tools-list', () => ({
  ToolsList: ({ editor }: ToolsListProps) => (
    <button aria-pressed={editor.isOn('lookup')} onClick={() => editor.toggle('lookup')}>
      {editor.dirty ? 'edited' : 'saved'}
    </button>
  )
}))

afterEach(cleanup)

it('keeps unsaved switches during a probe refresh but not when the server changes', () => {
  const card = { slug: 'notes', ways: {} } as ConnectorCardModel
  const ready = { ok: true, tools: [{ name: 'lookup', description: 'Lookup' }] }
  const panel = (probe: Probe, command = 'old') => {
    const controller = {
      probes: { notes: probe },
      servers: { notes: { command, tools: { exclude: ['lookup'] } } }
    } as unknown as McpServersController
    return <LocalToolsPanel card={card} controller={controller} onRemove={vi.fn()} />
  }
  const view = render(panel(ready))
  fireEvent.click(view.getByText('saved'))
  expect(view.getByText('edited').getAttribute('aria-pressed')).toBe('true')
  view.rerender(panel('probing'))
  view.rerender(panel(ready))
  expect(view.getByText('edited').getAttribute('aria-pressed')).toBe('true')
  view.rerender(panel(ready, 'replacement'))
  expect(view.getByText('saved').getAttribute('aria-pressed')).toBe('false')
})
