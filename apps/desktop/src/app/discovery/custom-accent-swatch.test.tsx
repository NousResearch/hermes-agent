// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $accentPreview, $portalAccent, installPortalAccentAttribute, pickPortalAccent } from '@/store/portal-accent'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { CustomAccentSwatch } from './custom-accent-swatch'

stubResizeObserver()
stubMenuDomApis()

let stop: (() => void) | undefined

beforeEach(() => {
  window.localStorage.clear()
  $accentPreview.set(null)
  pickPortalAccent('blue')
  stop = installPortalAccentAttribute()
})

afterEach(() => {
  cleanup()
  stop?.()
  $accentPreview.set(null)
  window.localStorage.clear()
})

describe('CustomAccentSwatch', () => {
  it('keeps the saved accent when a valid preview is shortened and the picker closes', async () => {
    render(
      <I18nProvider configClient={null}>
        <CustomAccentSwatch />
      </I18nProvider>
    )

    fireEvent.click(screen.getByRole('button', { name: 'Custom color' }))
    const input = await screen.findByLabelText('Custom color (HEX)')

    fireEvent.change(input, { target: { value: '#ae77ff' } })
    expect($accentPreview.get()).toBe('#ae77ff')

    fireEvent.change(input, { target: { value: '#ae77f' } })
    expect($accentPreview.get()).toBeNull()

    // An Enter that confirms IME candidate text leaves the picker open.
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 })
    expect(input.closest('[data-state]')?.getAttribute('data-state')).toBe('open')

    fireEvent.keyDown(input, { key: 'Enter' })
    await waitFor(() => expect(screen.queryByLabelText('Custom color (HEX)')).toBeNull())
    expect($portalAccent.get()).toBe('blue')
  })
})
