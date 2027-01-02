import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'

import { useMcpDraft } from '../mcp/use-mcp-draft'
import type { McpServersController } from '../mcp/use-mcp-servers'

import { AddServerDialog } from './add-dialog'

vi.mock('@/components/chat/code-editor', () => ({
  CodeEditor: ({ initialValue, onChange }: { initialValue: string; onChange: (value: string) => void }) => (
    <textarea aria-label="mcp.json" defaultValue={initialValue} onChange={event => onChange(event.target.value)} />
  )
}))

afterEach(cleanup)

const config = {}
const names: string[] = []
const servers = {}

function Dialog() {
  const draft = useMcpDraft({ config, names, profilePending: false, servers, writable: true })
  const controller = { ...draft, profilePending: false, saving: false, servers } as unknown as McpServersController

  return <AddServerDialog controller={controller} onOpenChange={() => undefined} open profile={null} />
}

it('asks before Back drops edited mcp.json text, but not for the untouched starter server', async () => {
  render(<Dialog />)
  const openJson = async () =>
    fireEvent.click(await screen.findByRole('button', { name: en.connectorsPage.add.editJson }))
  const back = () => fireEvent.click(screen.getByRole('button', { name: en.common.back }))

  await openJson()
  back()
  expect(screen.queryByRole('dialog', { name: en.previewDraft.discardTitle })).toBeNull()
  await openJson()
  fireEvent.change(screen.getByLabelText('mcp.json'), { target: { value: '{"typed": 1}' } })
  back()
  fireEvent.click(await screen.findByRole('button', { name: en.previewDraft.discardConfirm }))
  await screen.findByRole('button', { name: en.connectorsPage.add.editJson })
})
