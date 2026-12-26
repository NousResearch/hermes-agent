import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { getStatus } from '@/hermes'
import type { HermesConfigRecord, StatusResponse } from '@/types/hermes'

import { withResponseStyleReset } from './response-style'
import { ResponseStyleField } from './response-style-field'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getStatus: vi.fn()
}))

const statusWith = (fields: Partial<StatusResponse>) => fields as StatusResponse

beforeEach(() => {
  vi.mocked(getStatus).mockResolvedValue(
    statusWith({ response_style_traits: ['warmth', 'enthusiasm', 'formatting', 'emoji'] })
  )
})

function renderField(config: HermesConfigRecord, profileName = 'work') {
  const onConfigChange = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ResponseStyleField config={config} onConfigChange={onConfigChange} profileName={profileName} />
    </QueryClientProvider>
  )

  return onConfigChange
}

describe('ResponseStyleField', () => {
  it('shows four independent labelled Less / Default / More groups and the profile scope', async () => {
    renderField({ display: { response_style: { emoji: 'less', warmth: 'more' } } })

    expect(await screen.findByText('Applies to work · new chats only')).toBeTruthy()

    const expected = { Warmth: 'More', Enthusiasm: 'Default', Formatting: 'Default', Emoji: 'Less' }

    for (const [label, pressed] of Object.entries(expected)) {
      const group = screen.getByRole('group', { name: label })
      const buttons = within(group).getAllByRole('button')

      expect(buttons.map(b => b.textContent)).toEqual(['Less', 'Default', 'More'])
      expect(within(group).getByRole('button', { pressed: true }).textContent).toBe(pressed)
    }
  })

  it('offers no control on a runtime that does not apply it, and says an update is needed', async () => {
    // An older runtime saves `display.response_style` like any key but never puts it in a prompt,
    // even when the config already holds a value: a stored key is no proof of support.
    vi.mocked(getStatus).mockResolvedValue(statusWith({ config_unset: [] }))
    renderField({ display: { response_style: { warmth: 'more' } } })

    expect(await screen.findByText(/Update Hermes to use response styles/)).toBeTruthy()
    expect(screen.queryAllByRole('group')).toHaveLength(0)
    expect(screen.queryByRole('button', { name: 'Reset response style to default' })).toBeNull()
  })

  it('offers only the traits the runtime advertises', async () => {
    vi.mocked(getStatus).mockResolvedValue(statusWith({ response_style_traits: ['warmth', 'formatting', 'tone'] }))
    renderField({})

    await screen.findByRole('group', { name: 'Warmth' })
    expect(screen.getAllByRole('group').map(group => group.closest('[data-trait]')?.getAttribute('data-trait'))).toEqual(
      ['warmth', 'formatting']
    )
  })

  it('writes only the picked trait under display.response_style and leaves persona, SOUL and model alone', async () => {
    const config: HermesConfigRecord = {
      agent: { system_prompt: 'keep me' },
      display: { personality: 'poet', response_style: { warmth: 'more' } },
      model: { default: 'some-model' }
    }

    const onConfigChange = renderField(config)
    const group = await screen.findByRole('group', { name: 'Formatting' })
    fireEvent.click(within(group).getByRole('button', { name: 'Less' }))

    expect(onConfigChange).toHaveBeenCalledWith({
      agent: { system_prompt: 'keep me' },
      display: { personality: 'poet', response_style: { formatting: 'less', warmth: 'more' } },
      model: { default: 'some-model' }
    })
  })

  it('offers reset only when a trait differs from default, writing default for stored traits only', async () => {
    renderField({ display: { response_style: { emoji: 'default' } } })
    const reset = await screen.findByRole('button', { name: 'Reset response style to default' })
    expect(reset.hasAttribute('disabled')).toBe(true)

    const config: HermesConfigRecord = { display: { response_style: { emoji: 'more', warmth: 'LESS' } } }
    expect(withResponseStyleReset(config)).toEqual({ display: { response_style: { emoji: 'default', warmth: 'default' } } })
    expect(withResponseStyleReset({ display: {} })).toEqual({ display: {} })
  })
})
