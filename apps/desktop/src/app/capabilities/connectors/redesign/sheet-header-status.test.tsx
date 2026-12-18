// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { Sheet, SheetContent } from '@/components/ui/sheet'
import { I18nProvider } from '@/i18n'

import type { ConnectorCardModel } from '../types'

import { SheetHeader } from './connection-sheet-parts'

afterEach(cleanup)

const status = (state: 'connected' | 'off', stateWord: 'serverOff' | 'serverOn') => {
  const card = { name: 'GitHub', slug: 'github', residency: 'local', state, stateWord } as unknown as ConnectorCardModel

  const { baseElement } = render(
    <I18nProvider configClient={null} initialLocale="en">
      <Sheet open>
        <SheetContent>
          <SheetHeader card={card} connected onClose={() => undefined} />
        </SheetContent>
      </Sheet>
    </I18nProvider>
  )

  return baseElement.querySelector('.status-label')?.textContent
}

it('a turned-off app reads Off in its sheet header, never Connected, while it stays installed', () => {
  expect(status('off', 'serverOff')).toBe('Off')
})

it('an app that is on and installed still reads Connected', () => {
  expect(status('connected', 'serverOn')).toBe('Connected')
})
