import { cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SessionDraftTitle } from './session-draft-title'

const shell = vi.hoisted(() => ({ portal: true }))
const drafts = vi.hoisted(() => ({ value: {} as Record<string, string> }))

vi.mock('@/store/shell-variant', () => ({ usePortalShell: () => shell.portal }))
vi.mock('@/i18n', () => ({
  // Classic's placeholder is localized (`commandCenter.nav.newChat.title`); English here.
  translateNow: (key: string) => (key === 'commandCenter.nav.newChat.title' ? 'New session' : key),
  useI18n: () => ({ t: { sidebar: { row: { untitledPlaceholder: 'Untitled chat' } } } })
}))
vi.mock('@/store/composer', () => {
  const $draftTitles = atom<Record<string, string>>({})
  $draftTitles.listen(value => {
    drafts.value = value
  })

  return {
    $draftTitles,
    draftTitleIn: (titles: Record<string, string>, scope: null | string) => drafts.value[scope ?? 'main'] ?? ''
  }
})

afterEach(() => {
  cleanup()
  shell.portal = true
  drafts.value = {}
})

describe('the unsent chat tab label (HADESK-587)', () => {
  it('names the redesign draft "Untitled chat"', () => {
    render(<SessionDraftTitle scope={null} />)

    expect(screen.getByText('Untitled chat')).toBeTruthy()
  })

  it('keeps the classic placeholder', () => {
    shell.portal = false
    render(<SessionDraftTitle scope={null} />)

    expect(screen.getByText('New session')).toBeTruthy()
  })

  it('shows a typed prompt while its tab is open without confirming the chat', () => {
    drafts.value = { 'draft-1': 'Hello there' }
    render(<SessionDraftTitle scope="draft-1" />)

    expect(screen.getByText('Hello there')).toBeTruthy()
    expect(screen.queryByText('Untitled chat')).toBeNull()
  })
})
