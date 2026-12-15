// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $meetInventory, $meetNotes } from '@/store/meet'
import { $activeProfile } from '@/store/profile'

import { MeetDialog } from './meet-dialog'

async function renderDialog() {
  const view = render(
    <I18nProvider configClient={null} initialLocale="en">
      <MeetDialog onOpenChange={() => undefined} open />
    </I18nProvider>
  )

  // The open-time inventory fetch has no backend here and settles to null;
  // then report a private local STT + an installed bot plugin.
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 0))
  })
  act(() =>
    $meetInventory.set({
      localTranscription: { guaranteed: true, provider: 'local' },
      plugins: [{ id: 'google-meet', name: 'Google Meet', installed: true, modes: ['joining-bot'] }]
    })
  )

  return view
}

beforeEach(() => {
  $activeProfile.set('work')
  $meetNotes.set(null)
})

afterEach(() => {
  cleanup()
  $meetNotes.set(null)
  $meetInventory.set(null)
  $activeProfile.set('default')
})

describe('MeetDialog', () => {
  it('starts typed notes only after in-room + fresh consent, and never for another profile', async () => {
    const { baseElement } = await renderDialog()
    const q = (selector: string) => baseElement.querySelector(selector)
    const radio = (mode: string) => screen.getByDisplayValue(mode) as HTMLInputElement

    expect(radio('typed-notes').disabled).toBe(false)

    for (const off of ['local-mic', 'local-call', 'cloud-transcription', 'joining-bot']) {
      expect(radio(off).disabled).toBe(true)
    }

    // Private STT is not a recorder: the mic row stays off and says why.
    expect(q('[data-meet-reason="no-local-recorder"]')).not.toBeNull()
    expect(q('[data-meet-reason="bot-off-by-default"]')).not.toBeNull()
    // The mic test is offered but never opened for the user.
    expect(screen.getByRole('button', { name: 'Test microphone' })).toBeTruthy()
    expect(q('[aria-label="Meeting audio"]')).toBeNull()

    const start = () => screen.getByRole('button', { name: 'Start notes' }) as HTMLButtonElement

    expect(start().disabled).toBe(true)

    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(screen.getByLabelText('Someone joins remotely'))
    expect(q('[data-meet-refusal="not-in-room"]')).not.toBeNull()
    expect(start().disabled).toBe(true)

    fireEvent.click(screen.getByLabelText('Everyone is here in the room'))
    expect(start().disabled).toBe(false)

    // A profile switch remounts setup: consent and setting are gone.
    act(() => $activeProfile.set('home'))
    expect((screen.getByRole('checkbox') as HTMLButtonElement).getAttribute('data-state')).toBe('unchecked')
    expect(start().disabled).toBe(true)

    act(() => $activeProfile.set('work'))
    fireEvent.click(screen.getByLabelText('Everyone is here in the room'))
    fireEvent.click(screen.getByRole('checkbox'))
    expect($meetNotes.get()).toBeNull()
    fireEvent.click(start())
    expect($meetNotes.get()).toEqual({ owner: 'work', text: '' })

    fireEvent.change(screen.getByRole('textbox', { name: 'Notes' }), { target: { value: 'decided: ship' } })
    expect($meetNotes.get()?.text).toBe('decided: ship')

    act(() => $activeProfile.set('home'))
    expect(screen.queryByRole('textbox', { name: 'Notes' })).toBeNull()
    expect(q('[data-meet-owner-locked]')).not.toBeNull()
  })
})
