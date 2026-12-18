// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $starterDraftNotices } from '@/store/composer-seed'

import { StarterDraftNotice } from './starter-draft-notice'

afterEach(() => {
  cleanup()
  $starterDraftNotices.set({})
})

const shown = (scopeKey: string) =>
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <StarterDraftNotice scopeKey={scopeKey} />
    </I18nProvider>
  ).container.querySelector('[data-slot="composer-starter-disabled"]')?.textContent ?? null

it('says the app is off above the draft it was seeded into, and nowhere else', () => {
  $starterDraftNotices.set({ '__new__:seeded': { name: 'GitHub' } })

  expect(shown('__new__:seeded')).toContain('GitHub is turned off for this agent.')
  cleanup()
  // Once the chat is sent its composer reads the session's key: no notice.
  expect(shown('session-1')).toBeNull()
})
