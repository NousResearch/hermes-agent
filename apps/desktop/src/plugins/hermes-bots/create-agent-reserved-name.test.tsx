/**
 * profiles.create refuses the reserved names (hermes_cli.profiles._RESERVED_NAMES). New Bot has to
 * say so while the name is typed, and never send the create (or mint a Capabilities draft) for one:
 * the person used to learn it only from a toast after pressing Create.
 */

import { fireEvent, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { createAgentHarness } from './create-agent-test-utils'
import { translateBots } from './i18n-test-helper'

const mocks = await vi.hoisted(async () => (await import('./create-agent-test-utils')).createMocks())

vi.mock('@hermes/plugin-sdk', async importOriginal =>
  (await import('./create-agent-test-utils')).sdkMock(await importOriginal(), mocks, () => translateBots)
)
vi.mock('./canonical-chat', () => ({ createCanonicalChat: mocks.createCanonicalChat }))
vi.mock('./profile-ops', () => ({ deleteBot: mocks.deleteBot }))
vi.mock('./data', async importOriginal => ({ ...(await importOriginal<object>()), saveBotMeta: mocks.saveBotMeta }))

const { createCalls, renderDialog } = createAgentHarness(mocks)

describe('a reserved agent name', () => {
  it.each(['Test', 'hermes', 'sudo'])('%s is flagged inline and never sent to profiles.create', async name => {
    await renderDialog(true)
    fireEvent.change(screen.getByPlaceholderText('inbox-triage'), { target: { value: name } })

    const slug = name.toLowerCase()

    expect(screen.getByText(translateBots('editor.nameReserved', slug))).toBeTruthy()

    const create = screen.getByRole('button', { name: translateBots('editor.createBot') }) as HTMLButtonElement

    expect(create.disabled).toBe(true)
    fireEvent.click(create)
    // Nor does opening Capabilities mint a draft under it.
    fireEvent.click(screen.getByRole('button', { name: 'Capabilities' }))
    await new Promise(resolve => setTimeout(resolve, 1000))
    await waitFor(() => expect(createCalls()).toHaveLength(0))
  })

  it('an ordinary name that only starts with one is not flagged', async () => {
    await renderDialog(true)
    fireEvent.change(screen.getByPlaceholderText('inbox-triage'), { target: { value: 'tester' } })

    expect(screen.queryByText(translateBots('editor.nameReserved', 'tester'))).toBeNull()
    expect(
      (screen.getByRole('button', { name: translateBots('editor.createBot') }) as HTMLButtonElement).disabled
    ).toBe(false)
  })
})
