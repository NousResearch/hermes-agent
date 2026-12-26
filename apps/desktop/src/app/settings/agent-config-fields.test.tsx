import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'
import type { ConfigFieldSchema } from '@/types/hermes'

import { AgentConfigFields } from './agent-config-fields'

const field = (key: string): [string, ConfigFieldSchema] => [key, { type: 'string' }]

function renderFields(sectionId: string, keys: string[]) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <AgentConfigFields
        fields={keys.map(field)}
        renderField={([key]) => <div data-setting>{key}</div>}
        sectionId={sectionId}
      />
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

it('keeps chat timezone and all attachment modes on the page with no empty Advanced left behind', () => {
  $shellChoice.set(true)
  const { container } = renderFields('chat', [
    'display.personality',
    'display.show_reasoning',
    'timezone',
    'agent.image_input_mode',
    'agent.pdf_input_mode',
    'agent.audio_input_mode',
    'agent.video_input_mode'
  ])

  for (const key of [
    'timezone',
    'agent.image_input_mode',
    'agent.pdf_input_mode',
    'agent.audio_input_mode',
    'agent.video_input_mode'
  ]) {
    const row = [...container.querySelectorAll('[data-setting]')].find(element => element.textContent === key)
    expect(row).toBeTruthy()
    expect(row!.closest('details')).toBeNull()
  }
  expect(container.querySelector('details')).toBeNull()
})

it('keeps voice greeting and instructions visible while low-level tuning stays folded', () => {
  $shellChoice.set(true)
  const { container } = renderFields('voice', [
    'voice.voice_chat_mode',
    'voice.greeting',
    'voice.instructions',
    'voice.max_recording_seconds'
  ])

  for (const key of ['voice.greeting', 'voice.instructions']) {
    const row = [...container.querySelectorAll('[data-setting]')].find(element => element.textContent === key)
    expect(row).toBeTruthy()
    expect(row!.closest('details')).toBeNull()
  }
  const advanced = container.querySelector('details')!
  expect(advanced.textContent).toContain('voice.max_recording_seconds')
})
