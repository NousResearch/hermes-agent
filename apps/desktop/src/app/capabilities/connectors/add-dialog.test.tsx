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

function Dialog({ onOpenChange = () => undefined }: { onOpenChange?: (open: boolean) => void }) {
  const draft = useMcpDraft({ config, names, profilePending: false, servers, writable: true })
  const controller = { ...draft, profilePending: false, saving: false, servers } as unknown as McpServersController

  return <AddServerDialog controller={controller} onOpenChange={onOpenChange} open profile={null} />
}

it('asks before Back drops edited mcp.json text, but not for the untouched starter server', async () => {
  render(<Dialog />)
  const openJson = async () => fireEvent.click(await screen.findByRole('button', { name: en.connectorsPage.add.editJson }))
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

it('asks before closing drops a filled-in form, but not an empty one', async () => {
  const onOpenChange = vi.fn()
  render(<Dialog onOpenChange={onOpenChange} />)
  const escape = () => fireEvent.keyDown(screen.getAllByRole('dialog').at(-1)!, { key: 'Escape' })
  const nameField = () => screen.getByLabelText<HTMLInputElement>(en.connectorsPage.add.name)

  escape()
  expect(onOpenChange).toHaveBeenCalledTimes(1)

  // Text the paste box could not read counts too: it is in no field, so closing would lose it unseen.
  fireEvent.change(screen.getByRole('textbox', { name: en.connectorsPage.add.pasteLabel }), { target: { value: 'my notes' } })
  escape()
  await screen.findByRole('dialog', { name: en.previewDraft.discardTitle })
  fireEvent.click(screen.getByRole('button', { name: en.common.cancel }))
  fireEvent.change(screen.getByRole('textbox', { name: en.connectorsPage.add.pasteLabel }), { target: { value: '' } })

  fireEvent.change(nameField(), { target: { value: 'weather' } })
  escape()
  await screen.findByRole('dialog', { name: en.previewDraft.discardTitle })
  fireEvent.click(screen.getByRole('button', { name: en.common.cancel }))
  expect(nameField().value).toBe('weather')
  expect(onOpenChange).toHaveBeenCalledTimes(1)

  escape()
  fireEvent.click(await screen.findByRole('button', { name: en.previewDraft.discardConfirm }))
  expect(onOpenChange).toHaveBeenLastCalledWith(false)
})
