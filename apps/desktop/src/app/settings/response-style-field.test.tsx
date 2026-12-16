import { fireEvent, render, screen, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { HermesConfigRecord } from '@/types/hermes'

import { withResponseStyleReset } from './response-style'
import { ResponseStyleField } from './response-style-field'

function renderField(config: HermesConfigRecord, profileName = 'work') {
  const onConfigChange = vi.fn()
  render(<ResponseStyleField config={config} onConfigChange={onConfigChange} profileName={profileName} />)

  return onConfigChange
}

describe('ResponseStyleField', () => {
  it('shows four independent labelled Less / Default / More groups and the profile scope', () => {
    renderField({ display: { response_style: { emoji: 'less', warmth: 'more' } } })

    expect(screen.getByText('Applies to work · new chats only')).toBeTruthy()

    const expected = { Warmth: 'More', Enthusiasm: 'Default', Formatting: 'Default', Emoji: 'Less' }

    for (const [label, pressed] of Object.entries(expected)) {
      const group = screen.getByRole('group', { name: label })
      const buttons = within(group).getAllByRole('button')

      expect(buttons.map(b => b.textContent)).toEqual(['Less', 'Default', 'More'])
      expect(within(group).getByRole('button', { pressed: true }).textContent).toBe(pressed)
    }
  })

  it('writes only the picked trait under display.response_style and leaves persona, SOUL and model alone', () => {
    const config: HermesConfigRecord = {
      agent: { system_prompt: 'keep me' },
      display: { personality: 'poet', response_style: { warmth: 'more' } },
      model: { default: 'some-model' }
    }

    const onConfigChange = renderField(config)
    fireEvent.click(within(screen.getByRole('group', { name: 'Formatting' })).getByRole('button', { name: 'Less' }))

    expect(onConfigChange).toHaveBeenCalledWith({
      agent: { system_prompt: 'keep me' },
      display: { personality: 'poet', response_style: { formatting: 'less', warmth: 'more' } },
      model: { default: 'some-model' }
    })
  })

  it('offers reset only when a trait differs from default, writing default for stored traits only', () => {
    renderField({ display: { response_style: { emoji: 'default' } } })
    expect(screen.getByRole('button', { name: 'Reset response style to default' }).hasAttribute('disabled')).toBe(true)

    const config: HermesConfigRecord = { display: { response_style: { emoji: 'more', warmth: 'LESS' } } }
    expect(withResponseStyleReset(config)).toEqual({ display: { response_style: { emoji: 'default', warmth: 'default' } } })
    expect(withResponseStyleReset({ display: {} })).toEqual({ display: {} })
  })
})
