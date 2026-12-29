/**
 * ⌘F / Ctrl+F scopes the find bar to a focused file preview (#174650).
 *
 * End-to-end through the real keybind registry, store, scoped walker, and
 * FindBar: the preview pane's content root (`data-find-scope="preview"`) is the
 * search scope while the preview owns focus; the chat is untouched. Focus in
 * the chat keeps searching the chat, and Escape closes the preview search and
 * hands focus back to the pane.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type KeybindRuntimeDeps, useKeybinds } from '@/app/hooks/use-keybinds'
import { FindBar } from '@/components/find-bar'
import { $activeTreeGroup } from '@/components/pane-shell/tree/store'
import { I18nProvider } from '@/i18n'
import { isMacPlatform } from '@/lib/platform'
import { $findInPage, closeFindBar, openFindBar } from '@/store/find-in-page'
import { resetBinding, setBinding } from '@/store/keybinds'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark', setMode: vi.fn() })
}))

const deps: KeybindRuntimeDeps = {
  archiveSelectedSession: vi.fn(),
  openNewSessionTab: vi.fn(),
  requestGateway: vi.fn(),
  startFreshSession: vi.fn(),
  toggleCommandCenter: vi.fn(),
  toggleSelectedPin: vi.fn()
}

function KeybindHarness() {
  useKeybinds(deps)

  return null
}

function renderShell() {
  return render(
    <MemoryRouter initialEntries={['/session/a']}>
      <I18nProvider configClient={null} initialLocale="en">
        <KeybindHarness />
        <FindBar />
      </I18nProvider>
    </MemoryRouter>
  )
}

/** Chat zone + preview zone, laid out like the pane tree renders them. */
function plantPanes() {
  const chatZone = window.document.createElement('div')
  chatZone.setAttribute('data-tree-group', 'main')
  chatZone.innerHTML =
    '<div data-chat-surface=""><p>needle in the chat</p><textarea aria-label="Composer"></textarea></div>'

  const previewZone = window.document.createElement('div')
  previewZone.setAttribute('data-tree-group', 'preview-zone')
  previewZone.innerHTML =
    '<div role="tablist"><button>Rendered</button></div>' +
    '<div data-find-scope="preview" tabindex="-1"><h1>Notes</h1><p>needle one</p><p>needle two</p></div>'

  window.document.body.append(chatZone, previewZone)

  return {
    chat: chatZone.querySelector<HTMLElement>('[data-chat-surface]')!,
    composer: chatZone.querySelector<HTMLTextAreaElement>('textarea')!,
    preview: previewZone.querySelector<HTMLElement>('[data-find-scope="preview"]')!
  }
}

function pressFind(target: Element) {
  fireEvent.keyDown(target, {
    code: 'KeyF',
    ctrlKey: !isMacPlatform(),
    key: 'f',
    metaKey: isMacPlatform()
  })
}

async function typeQuery(query: string) {
  const input = await screen.findByRole('searchbox')
  await waitFor(() => expect(window.document.activeElement).toBe(input))
  fireEvent.change(input, { target: { value: query } })
  // The bar debounces the search by 200ms.
  await waitFor(() => expect($findInPage.get().query).toBe(query))

  return input
}

beforeEach(() => {
  setBinding('view.findInPage', ['mod+f'])
  $activeTreeGroup.set(null)
  $findInPage.set({ active: false, focusRequest: 0, matchCount: 0, matchOrdinal: 0, query: '' })
})

afterEach(() => {
  closeFindBar()
  cleanup()
  resetBinding('view.findInPage')
  $activeTreeGroup.set(null)
  window.document.body.innerHTML = ''
})

describe('⌘F in a focused file preview', () => {
  it('searches the preview content and never the chat', async () => {
    const { chat, preview } = plantPanes()
    renderShell()

    preview.focus()
    pressFind(preview)

    expect($findInPage.get().active).toBe(true)
    await typeQuery('needle')

    expect($findInPage.get().matchCount).toBe(2)
    expect($findInPage.get().matchOrdinal).toBe(1)
    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(2)
    expect(chat.querySelectorAll('mark.find-hit')).toHaveLength(0)
    expect(chat.querySelector('[data-find-active]')).toBeNull()

    // ⌘G / ⌘⇧G step through the preview's matches.
    fireEvent.keyDown(window, { key: 'g', metaKey: true })
    expect($findInPage.get().matchOrdinal).toBe(2)
    expect(preview.querySelectorAll('mark.find-hit')[1]?.hasAttribute('data-find-active')).toBe(true)
    fireEvent.keyDown(window, { key: 'G', metaKey: true, shiftKey: true })
    expect($findInPage.get().matchOrdinal).toBe(1)
  })

  it('scopes to the preview the user last clicked even when nothing holds DOM focus', async () => {
    const { chat, preview } = plantPanes()
    renderShell()

    // A click on a preview zone records it as the active tree group.
    $activeTreeGroup.set('preview-zone')
    pressFind(window.document.body)
    await typeQuery('needle')

    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(2)
    expect(chat.querySelectorAll('mark.find-hit')).toHaveLength(0)
  })

  it('Escape closes the preview search, unwraps highlights, and returns focus to the pane', async () => {
    const { preview } = plantPanes()
    renderShell()

    preview.focus()
    pressFind(preview)
    await typeQuery('needle')
    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(2)

    fireEvent.keyDown(window, { key: 'Escape' })

    expect($findInPage.get().active).toBe(false)
    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(0)
    expect(preview.textContent).toBe('Notesneedle oneneedle two')
    expect(window.document.activeElement).toBe(preview)
    await waitFor(() => expect(screen.queryByRole('search')).toBeNull())
  })
})

describe('⌘F in the chat', () => {
  it('still searches the chat, even when a preview zone was clicked earlier', async () => {
    const { chat, composer, preview } = plantPanes()
    renderShell()

    // A stale active zone must not beat real DOM focus in the chat.
    $activeTreeGroup.set('preview-zone')
    composer.focus()
    pressFind(composer)
    await typeQuery('needle')

    expect($findInPage.get().matchCount).toBe(1)
    expect(chat.querySelectorAll('mark.find-hit')).toHaveLength(1)
    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(0)

    fireEvent.keyDown(window, { key: 'Escape' })
    expect(window.document.activeElement).toBe(composer)
  })
})

describe('repeat ⌘F while the bar is open moves the search with focus', () => {
  it('chat → preview: searches the preview and Escape returns to it', async () => {
    const { chat, composer, preview } = plantPanes()
    renderShell()

    composer.focus()
    pressFind(composer)
    await typeQuery('needle')
    expect(chat.querySelectorAll('mark.find-hit')).toHaveLength(1)

    // The user clicks into the preview and presses ⌘F again.
    preview.focus()
    pressFind(preview)

    expect($findInPage.get().query).toBe('needle')
    expect($findInPage.get().matchCount).toBe(2)
    expect($findInPage.get().matchOrdinal).toBe(1)
    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(2)
    expect(chat.querySelectorAll('mark.find-hit')).toHaveLength(0)
    expect(chat.hasAttribute('data-find-root')).toBe(false)

    const input = await screen.findByRole('searchbox')
    await waitFor(() => expect(window.document.activeElement).toBe(input))
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(window.document.activeElement).toBe(preview)
  })

  it('preview → chat: searches the chat and Escape returns to the composer', async () => {
    const { chat, composer, preview } = plantPanes()
    renderShell()

    preview.focus()
    pressFind(preview)
    await typeQuery('needle')
    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(2)

    composer.focus()
    pressFind(composer)

    expect($findInPage.get().matchCount).toBe(1)
    expect(chat.querySelectorAll('mark.find-hit')).toHaveLength(1)
    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(0)

    const input = await screen.findByRole('searchbox')
    await waitFor(() => expect(window.document.activeElement).toBe(input))
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(window.document.activeElement).toBe(composer)
  })

  it('keeps the scope when ⌘F repeats from inside the bar, even with a stale active zone', async () => {
    const { chat, composer, preview } = plantPanes()
    renderShell()

    composer.focus()
    pressFind(composer)
    const input = await typeQuery('needle')

    // Focus is in the bar's own input; the active zone names the preview.
    $activeTreeGroup.set('preview-zone')
    expect(window.document.activeElement).toBe(input)
    openFindBar()

    expect(chat.querySelectorAll('mark.find-hit')).toHaveLength(1)
    expect(preview.querySelectorAll('mark.find-hit')).toHaveLength(0)
    expect($findInPage.get().matchCount).toBe(1)

    fireEvent.keyDown(window, { key: 'Escape' })
    expect(window.document.activeElement).toBe(composer)
  })

  it('Escape follows the search to the preview tab it re-targeted to', async () => {
    const previewZone = window.document.createElement('div')
    previewZone.setAttribute('data-tree-group', 'preview-zone')
    previewZone.innerHTML =
      '<div role="tablist"><button>Tab A</button><button>Tab B</button></div>' +
      '<div id="a" data-find-scope="preview" tabindex="-1"><p>needle in A</p></div>' +
      '<div id="b" data-find-scope="preview" tabindex="-1" data-pane-hidden=""><p>needle in B</p><p>needle</p></div>'
    window.document.body.append(previewZone)
    const [tabA] = previewZone.querySelectorAll('button')
    const a = previewZone.querySelector<HTMLElement>('#a')!
    const b = previewZone.querySelector<HTMLElement>('#b')!
    renderShell()

    // ⌘F from tab A's header: the active zone scopes the search to A.
    $activeTreeGroup.set('preview-zone')
    tabA!.focus()
    pressFind(tabA!)
    const input = await typeQuery('needle')
    expect(a.querySelectorAll('mark.find-hit')).toHaveLength(1)

    // Switch to tab B (kept alive): the open search follows it on its own.
    a.setAttribute('data-pane-hidden', '')
    b.removeAttribute('data-pane-hidden')
    await waitFor(() => expect($findInPage.get().matchCount).toBe(2))
    expect(b.querySelectorAll('mark.find-hit')).toHaveLength(2)
    expect(a.querySelectorAll('mark.find-hit')).toHaveLength(0)

    input.focus()
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(window.document.activeElement).toBe(b)
  })
})
