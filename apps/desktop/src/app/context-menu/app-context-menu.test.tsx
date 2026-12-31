import { act, cleanup, createEvent, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setSessionOwnerResolver } from '@/api/client'
import { FileEntryContextMenu, InlineRenameInput } from '@/app/right-sidebar/file-actions'
import { registerTerminalContextMenu } from '@/app/right-sidebar/terminal/terminal-context-menu'
import { $workspaceIsPage } from '@/app/routes'
import { DirectiveContent } from '@/components/assistant-ui/directive-content'
import { $layoutEditMode } from '@/components/pane-shell/edit-mode'
import { group, type GroupNode } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $hiddenTreePanes, $hoveredTreeGroup, $layoutTree } from '@/components/pane-shell/tree/store'
import { ContextMenu, ContextMenuTrigger, HERMES_CONTEXT_MENU_TRIGGER_ATTR } from '@/components/ui/context-menu'
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { registry } from '@/contrib/registry'
import { setInterfaceMode } from '@/store/interface-mode'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $previewTabs, closeRightRail } from '@/store/preview'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { AppContextMenu } from './app-context-menu'
import {
  $contextMenu,
  augmentSpellcheck,
  type GuestMenuHandle,
  type GuestMenuParams,
  openGuestContextMenu
} from './store'
import { resolveDomTarget } from './target'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

function installBridge(partial: Partial<Window['hermesDesktop']> = {}) {
  desktopWindow.hermesDesktop = {
    openExternal: vi.fn().mockResolvedValue(undefined),
    writeClipboard: vi.fn().mockResolvedValue(true),
    ...partial
  } as unknown as Window['hermesDesktop']
}

function mountMenu(initialEntries: string[] = ['/']) {
  return render(
    <MemoryRouter initialEntries={initialEntries}>
      <AppContextMenu />
    </MemoryRouter>
  )
}

function attach(html: string): HTMLElement {
  const host = document.createElement('div')

  host.innerHTML = html
  document.body.appendChild(host)

  return host
}

afterEach(() => {
  $contextMenu.set(null)
  $connection.set(null)
  $shellChoice.set(null)
  $workspaceIsPage.set(false)
  $layoutTree.set(null)
  $activeTreeGroup.set(null)
  $hoveredTreeGroup.set(null)
  closeRightRail()
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  window.document.body.innerHTML = ''
  delete window.document.documentElement.dataset.hermesDesktopHost
  delete desktopWindow.hermesDesktop
})

describe('resolveDomTarget', () => {
  it('ignores hash-only placeholder anchors', () => {
    const host = attach('<a href="#">stub</a>')

    expect(resolveDomTarget(host.querySelector('a')).linkUrl).toBe('')
  })

  it('resolves an image, and the anchor wrapping it', () => {
    const host = attach('<a href="https://example.com/page"><img src="https://example.com/pic.png"></a>')
    const target = resolveDomTarget(host.querySelector('img'))

    expect(target.onImage).toBe(true)
    expect(target.imageUrl).toContain('pic.png')
    expect(target.linkUrl).toBe('https://example.com/page')
  })

  it('resolves editables, skipping disabled and readonly fields', () => {
    const host = attach('<textarea></textarea><input readonly><div contenteditable="true"><span>x</span></div>')

    expect(resolveDomTarget(host.querySelector('textarea')).editable).toBeTruthy()
    expect(resolveDomTarget(host.querySelector('input')).editable).toBeNull()
  })

  it('quotes only the marked prose of an assistant message, truncated like the Reply action', () => {
    const prose = 'word '.repeat(80).trim()
    const host = attach(`
      <div data-reply-message-id="assistant-1" data-reply-role="assistant" data-reply-row-id="12" data-reply-session-key="chat-1">
        <div data-slot="aui_reasoning-text">checked carefully</div>
        <div data-slot="aui_tool-fallback">tool output</div>
        <div data-reply-content="">first paragraph</div>
        <div data-reply-content="">${prose}</div>
        <div data-slot="aui_stopped-notice">Stopped</div>
      </div>`)

    const target = resolveDomTarget(host.querySelector('[data-slot="aui_tool-fallback"]'))

    expect(target.reply?.reply.author).toBe('assistant')
    // Prose parts join in transcript order; tool/reasoning/notice chrome is never scraped in.
    expect(target.reply?.reply.excerpt.startsWith('first paragraph word word')).toBe(true)
    expect(target.reply?.reply.excerpt.endsWith('…')).toBe(true)
    expect(target.reply?.reply.excerpt).toHaveLength(240)
    expect(target.reply?.reply.excerpt).not.toContain('checked carefully')
    expect(target.reply?.reply.excerpt).not.toContain('tool output')
    expect(target.reply?.reply).toMatchObject({ messageId: 'assistant-1', rowId: 12 })
  })

  it('refuses a tool/reasoning-only assistant message as a quote target', () => {
    const host = attach(`
      <div data-reply-message-id="assistant-2" data-reply-role="assistant" data-reply-session-key="chat-1">
        <div data-slot="aui_reasoning-text">checked carefully</div>
        <div data-slot="aui_tool-fallback">tool output</div>
      </div>`)

    expect(resolveDomTarget(host.querySelector('[data-slot="aui_tool-fallback"]')).reply).toBeUndefined()
  })
})

describe('AppContextMenu', () => {
  it('leaves explicit row menus available on touch devices', () => {
    installBridge()
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    vi.stubGlobal('matchMedia', vi.fn().mockReturnValue({ matches: true }))
    mountMenu()
    const host = attach('<div data-slot="context-menu-trigger">Profile row</div>')
    const rowMenu = vi.fn()
    host.addEventListener('contextmenu', rowMenu)
    fireEvent.contextMenu(host.firstElementChild!)
    expect(rowMenu).toHaveBeenCalledTimes(1)
    expect($contextMenu.get()).toBeNull()
  })
  it.each([
    ['message text', '<div data-slot="aui_assistant-message-content"><p>selectable content</p></div>', 'p'],
    ['a link', '<a href="https://example.com">selectable content</a>', 'a'],
    ['an editable', '<textarea>selectable content</textarea>', 'textarea']
  ])('preserves native touch long-press on %s before text selection exists', (_name, content, tag) => {
    installBridge()
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    vi.stubGlobal('matchMedia', vi.fn().mockReturnValue({ matches: true }))
    mountMenu()

    const host = attach(`<div data-zone-body="test" data-slot="context-menu-trigger">${content}</div>`)

    const fallback = vi.fn()
    host.addEventListener('contextmenu', fallback)
    const event = createEvent.contextMenu(host.querySelector(tag)!, { bubbles: true, cancelable: true })
    fireEvent(host.querySelector(tag)!, event)
    expect(event.defaultPrevented).toBe(false)
    expect(fallback).not.toHaveBeenCalled()
    expect($contextMenu.get()).toBeNull()
  })
  describe.each(['browser', 'electron'])('%s host gesture ownership', hostKind => {
    it.each([
      ['chrome', '<p>plain chrome</p>', 'Settings'],
      ['terminal', '<div data-terminal=""><canvas></canvas></div>', 'Select all']
    ])('opens only the app menu for %s, preserving Electron native facts', async (_kind, html, label) => {
      installBridge()
      window.document.documentElement.dataset.hermesDesktopHost = hostKind
      mountMenu()
      const host = attach(html)
      const terminal = host.querySelector('[data-terminal]')

      const unregister = terminal
        ? registerTerminalContextMenu(terminal, {
            getSelection: () => '',
            paste: null,
            reload: vi.fn(),
            selectAll: vi.fn(),
            wordErase: null
          })
        : undefined

      const target = host.querySelector('canvas') ?? host.firstElementChild!
      const onTarget = vi.fn()

      target.addEventListener('contextmenu', onTarget)
      const event = createEvent.contextMenu(target)

      try {
        fireEvent(target, event)

        expect(await screen.findByText(label)).toBeTruthy()
        expect(onTarget).not.toHaveBeenCalled()
        expect(event.defaultPrevented).toBe(hostKind === 'browser')
      } finally {
        unregister?.()
      }
    })
  })

  // The skip-marked and radix-surface tests below cover these markers in
  // Electron; in the Webapp a late marker check would also cancel the native menu.
  it.each([HERMES_CONTEXT_MENU_TRIGGER_ATTR, 'data-slot="context-menu-trigger"', 'data-context-menu-skip'])(
    'leaves the gesture untouched in the browser Webapp for a surface owning %s',
    marker => {
      installBridge()
      window.document.documentElement.dataset.hermesDesktopHost = 'browser'
      mountMenu()
      const host = attach(`<div ${marker}><span>owned surface</span></div>`)
      const target = host.querySelector('span')!
      const onTarget = vi.fn()

      target.addEventListener('contextmenu', onTarget)
      const event = createEvent.contextMenu(target)

      fireEvent(target, event)

      expect($contextMenu.get()).toBeNull()
      expect(onTarget).toHaveBeenCalledOnce()
      expect(event.defaultPrevented).toBe(false)
    }
  )

  it('leaves native media context menus untouched in the browser Webapp', () => {
    installBridge()
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    mountMenu()
    const host = attach('<audio controls></audio>')
    const target = host.firstElementChild!
    const onTarget = vi.fn()

    target.addEventListener('contextmenu', onTarget)
    const event = createEvent.contextMenu(target)

    fireEvent(target, event)

    expect($contextMenu.get()).toBeNull()
    expect(onTarget).toHaveBeenCalledOnce()
    expect(event.defaultPrevented).toBe(false)
  })

  it('detects native media through the composed path', () => {
    installBridge()
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    mountMenu()
    const host = attach('<div><video controls></video></div>')
    const target = host.firstElementChild!
    const video = target.firstElementChild!
    const event = createEvent.contextMenu(target)

    Object.defineProperty(event, 'composedPath', { value: () => [video, target, host, document.body, document] })
    fireEvent(target, event)

    expect($contextMenu.get()).toBeNull()
    expect(event.defaultPrevented).toBe(false)
  })

  // The browser bridge has no contextMenuEdit (our Cut/Copy/Paste) and no spellcheck feed:
  // only the browser's own menu has working edit verbs and spelling suggestions there.
  it.each([
    [
      'a field in a pane body',
      '<div data-zone-body="t" data-slot="context-menu-trigger"><textarea>teh</textarea></div>',
      'textarea'
    ],
    ['the rich composer', '<div contenteditable="true" data-slot="composer-rich-input"><span>teh</span></div>', 'span'],
    ['a link inside an editable', '<div contenteditable="true"><a href="https://example.com">link</a></div>', 'a']
  ])('leaves the native menu on %s in the browser Webapp', (_name, html, selector) => {
    installBridge()
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    mountMenu()
    const host = attach(html)
    // jsdom lacks the browser's isContentEditable.
    host
      .querySelectorAll('[contenteditable]')
      .forEach(node => Object.defineProperty(node, 'isContentEditable', { value: true }))
    const fallback = vi.fn()
    host.addEventListener('contextmenu', fallback)
    const field = host.querySelector(selector)!
    const event = createEvent.contextMenu(field, { bubbles: true, cancelable: true })

    fireEvent(field, event)

    expect(event.defaultPrevented).toBe(false)
    expect(fallback).not.toHaveBeenCalled()
    expect($contextMenu.get()).toBeNull()
  })

  it('leaves the native menu on an inline file rename in the browser Webapp', () => {
    installBridge()
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    render(
      <MemoryRouter>
        <AppContextMenu />
        <FileEntryContextMenu isDirectory={false} name="notes.txt" path="/work/notes.txt">
          <div>
            <InlineRenameInput name="notes.txt" path="/work/notes.txt" />
          </div>
        </FileEntryContextMenu>
      </MemoryRouter>
    )
    const input = screen.getByRole('textbox', { name: 'New name' })
    const event = createEvent.contextMenu(input, { bubbles: true, cancelable: true })

    fireEvent(input, event)

    expect(event.defaultPrevented).toBe(false)
    expect(screen.queryByText('Copy path')).toBeNull()
  })

  // Only a field the user types in keeps the browser's menu; Electron resolves nothing for a row.
  it.each([
    ['browser', 'checkbox'],
    ['electron', 'text']
  ])('%s: a %s input inside a row still opens the row menu', async (hostKind, type) => {
    installBridge()
    window.document.documentElement.dataset.hermesDesktopHost = hostKind
    render(
      <MemoryRouter>
        <AppContextMenu />
        <FileEntryContextMenu isDirectory={false} name="notes.txt" path="/work/notes.txt">
          <div>
            <input aria-label="Pick" type={type} />
          </div>
        </FileEntryContextMenu>
      </MemoryRouter>
    )
    const input = screen.getByLabelText('Pick')
    const selectionText = vi.spyOn(Selection.prototype, 'toString')
    const event = createEvent.contextMenu(input, { bubbles: true, cancelable: true })

    fireEvent(input, event)

    expect(event.defaultPrevented).toBe(true)
    expect(await screen.findByText('Copy path')).toBeTruthy()
    expect(selectionText).not.toHaveBeenCalled()
  })

  it('keeps native media gestures unprevented in Electron', async () => {
    installBridge()
    window.document.documentElement.dataset.hermesDesktopHost = 'electron'
    mountMenu()
    const electronHost = attach('<video controls></video>')
    const electronEvent = createEvent.contextMenu(electronHost.firstElementChild!)

    fireEvent(electronHost.firstElementChild!, electronEvent)

    expect(await screen.findByText('Settings')).toBeTruthy()
    expect(electronEvent.defaultPrevented).toBe(false)
  })

  // The profile rail is the classic sidebar's: the redesign lists agents in its sidebar and has none to toggle.
  it('offers the agent rail toggle on bare chrome in classic only', async () => {
    installBridge()
    $shellChoice.set(false)
    mountMenu()
    const host = attach('<p>plain chrome</p>')

    fireEvent.contextMenu(host.querySelector('p')!)
    expect(await screen.findByText('Toggle profile rail')).toBeTruthy()

    act(() => {
      $contextMenu.set(null)
      $shellChoice.set(true)
    })
    fireEvent.contextMenu(host.querySelector('p')!)
    expect(await screen.findByText('Settings')).toBeTruthy()
    expect(screen.queryByText(/rail/i)).toBeNull()
  })

  // HADESK-331 / #163615: Full pages in the redesign have no tab strip to toggle,
  // so the window-wide fallback menu must omit "Toggle tabs" there while keeping
  // it in Classic and whenever a redesign zone actually honors tabStrip mode.
  it('omits Toggle tabs on bare chrome for a Portal full page while keeping it in Classic', async () => {
    installBridge()
    $shellChoice.set(true)
    mountMenu(['/agents'])
    const host = attach('<p>page body</p>')

    fireEvent.contextMenu(host.querySelector('p')!)
    expect(await screen.findByText('Settings')).toBeTruthy()
    expect(screen.queryByText('Toggle tabs')).toBeNull()

    act(() => {
      $contextMenu.set(null)
      $shellChoice.set(false)
    })
    fireEvent.contextMenu(host.querySelector('p')!)
    expect(await screen.findByText('Toggle tabs')).toBeTruthy()
  })

  it('offers Toggle tabs in Portal only when the target zone honors tabStrip mode and is not covered by an overlay', async () => {
    installBridge()
    $shellChoice.set(true)

    const disposers = [
      registry.register({ area: 'panes', data: { placement: 'main', uncloseable: true }, id: 'workspace', render: () => null, title: 'Chat' }),
      registry.register({ area: 'panes', data: { uncloseable: true }, id: OVERVIEW_PANE_ID, render: () => null, title: 'Overview' }),
      registry.register({ area: 'panes', data: { placement: 'main' }, id: 'plugin-a', render: () => null, title: 'Plugin A' }),
      registry.register({ area: 'panes', data: { placement: 'main' }, id: 'plugin-b', render: () => null, title: 'Plugin B' })
    ]

    try {
      // Standard Portal stripless zones (chat column, overview side panel) never show a dead Toggle tabs row.
      $layoutTree.set(group(['workspace'], { active: 'workspace', id: 'main' }))
      const chatView = mountMenu(['/'])
      const host = attach('<p>shell frame</p>')

      fireEvent.contextMenu(host.querySelector('p')!)
      expect(await screen.findByText('Settings')).toBeTruthy()
      expect(screen.queryByText('Toggle tabs')).toBeNull()

      act(() => {
        $contextMenu.set(null)
        $layoutTree.set(group([OVERVIEW_PANE_ID], { active: OVERVIEW_PANE_ID, id: 'side' }))
        $activeTreeGroup.set('side')
      })
      fireEvent.contextMenu(host.querySelector('p')!)
      expect(await screen.findByText('Settings')).toBeTruthy()
      expect(screen.queryByText('Toggle tabs')).toBeNull()

      // Two docked plugin panes DO honor tabStrip mode: Toggle tabs stays available and restores a hidden strip.
      act(() => {
        $contextMenu.set(null)
        $layoutTree.set(group(['plugin-a', 'plugin-b'], { active: 'plugin-a', id: 'dock', tabStrip: 'never' }))
        $activeTreeGroup.set('dock')
      })
      fireEvent.contextMenu(host.querySelector('p')!)
      fireEvent.click(await screen.findByText('Toggle tabs'))
      expect(($layoutTree.get() as GroupNode).tabStrip).toBe('always')

      // Even with those docked panes mounted underneath, a full-page overlay (Agents) omits Toggle tabs.
      chatView.unmount()
      const agentsView = mountMenu(['/agents'])
      fireEvent.contextMenu(host.querySelector('p')!)
      expect(await screen.findByText('Settings')).toBeTruthy()
      expect(screen.queryByText('Toggle tabs')).toBeNull()

      // A workspace full page (Connections) also omits Toggle tabs even if a docked plugin zone is active.
      act(() => $contextMenu.set(null))
      agentsView.unmount()
      const connView = mountMenu(['/connections'])
      fireEvent.contextMenu(host.querySelector('p')!)
      expect(await screen.findByText('Settings')).toBeTruthy()
      expect(screen.queryByText('Toggle tabs')).toBeNull()

      // When a group's stored active pane is no longer shown (unregistered plugin) and TreeGroup falls
      // back to the visible `workspace` conversation pane, the shell menu classifies the fallback too.
      act(() => {
        $contextMenu.set(null)
        $layoutTree.set(group(['workspace', 'removed-plugin'], { active: 'removed-plugin', id: 'main' }))
        $activeTreeGroup.set('main')
      })
      connView.unmount()
      mountMenu(['/'])
      fireEvent.contextMenu(host.querySelector('p')!)
      expect(await screen.findByText('Settings')).toBeTruthy()
      expect(screen.queryByText('Toggle tabs')).toBeNull()

      // Toggle-hidden active pane alongside `workspace`: outside edit mode TreeGroup falls back to the
      // stripless conversation (hiding Toggle tabs); in Advanced edit mode TreeGroup reveals it (showing Toggle tabs).
      act(() => {
        $contextMenu.set(null)
        setInterfaceMode('advanced')
        $layoutEditMode.set(false)
        $hiddenTreePanes.set(new Set(['plugin-a']))
        $layoutTree.set(group(['workspace', 'plugin-a'], { active: 'plugin-a', id: 'main' }))
        $activeTreeGroup.set('main')
      })
      fireEvent.contextMenu(host.querySelector('p')!)
      expect(await screen.findByText('Settings')).toBeTruthy()
      expect(screen.queryByText('Toggle tabs')).toBeNull()

      act(() => {
        $contextMenu.set(null)
        $layoutEditMode.set(true)
      })
      fireEvent.contextMenu(host.querySelector('p')!)
      fireEvent.click(await screen.findByText('Toggle tabs'))
      expect(($layoutTree.get() as GroupNode).tabStrip).toBe('never')

      // Second click in edit mode restores the strip rather than writing `never` again.
      fireEvent.contextMenu(host.querySelector('p')!)
      fireEvent.click(await screen.findByText('Toggle tabs'))
      expect(($layoutTree.get() as GroupNode).tabStrip).toBe('always')

      // Classic counts the revealed tool the same way, and offers nothing once it is closed again.
      act(() => {
        $shellChoice.set(false)
        $layoutTree.set(group(['workspace', 'plugin-a'], { active: 'workspace', id: 'main' }))
      })
      fireEvent.contextMenu(host.querySelector('p')!)
      fireEvent.click(await screen.findByText('Toggle tabs'))
      expect(($layoutTree.get() as GroupNode).tabStrip).toBe('never')

      act(() => {
        $contextMenu.set(null)
        $layoutEditMode.set(false)
      })
      fireEvent.contextMenu(host.querySelector('p')!)
      expect(await screen.findByText('Settings')).toBeTruthy()
      expect(screen.queryByText('Toggle tabs')).toBeNull()
    } finally {
      act(() => {
        $layoutEditMode.set(false)
        $hiddenTreePanes.set(new Set())
        disposers.forEach(dispose => dispose())
      })
    }
  })

  it('opens the link menu on a chat link right-click', async () => {
    installBridge()
    mountMenu()
    const host = attach('<a href="https://example.com/docs">Docs</a>')

    fireEvent.contextMenu(host.querySelector('a')!)

    expect(await screen.findByText('Open in in-app browser')).toBeTruthy()
    expect(screen.getByText('Open in external browser')).toBeTruthy()
    expect(screen.getByText('Copy URL')).toBeTruthy()
    expect(screen.queryByText('Copy resolved URL')).toBeNull()
  })

  // The url chip used to be a `<button>`: `resolveDomTarget` only knows
  // `a[href]`, so the right-click fell through to the shell fallback menu.
  it('offers the link verbs on a message url chip right-click', async () => {
    installBridge()
    mountMenu()
    // The coordinator binds to window in the capture phase, so a second
    // render alongside the menu is fine — same as a real transcript.
    render(<DirectiveContent text="@url:`https://example.com/pr/1`" />)
    const chip = document.querySelector('[data-slot="aui_directive-chip"]')!

    fireEvent.contextMenu(chip)

    expect(await screen.findByText('Open in in-app browser')).toBeTruthy()
    expect(screen.getByText('Open in external browser')).toBeTruthy()
    expect(screen.getByText('Copy URL')).toBeTruthy()
  })

  it('opens the in-app browser from the link menu', async () => {
    installBridge()
    mountMenu()
    const host = attach('<a href="https://example.com/docs">Docs</a>')

    fireEvent.contextMenu(host.querySelector('a')!)
    fireEvent.click(await screen.findByText('Open in in-app browser'))

    await waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('https://example.com/docs'))
  })

  it('skips Open in in-app browser on the HUD — that window has no browser pane', async () => {
    const originalLocation = window.location

    Object.defineProperty(window, 'location', {
      configurable: true,
      value: { ...originalLocation, search: '?win=hud' }
    })

    try {
      installBridge()
      mountMenu()
      const host = attach('<a href="https://accounts.google.com/o/oauth2/auth">Sign in</a>')

      fireEvent.contextMenu(host.querySelector('a')!)

      expect(await screen.findByText('Open in external browser')).toBeTruthy()
      expect(screen.queryByText('Open in in-app browser')).toBeNull()
    } finally {
      Object.defineProperty(window, 'location', { configurable: true, value: originalLocation })
    }
  })

  it('offers the resolved copy only for loopback links on a remote gateway', async () => {
    $connection.set({ mode: 'remote' } as never)
    const reachPreviewUrl = vi.fn(async () => 'http://127.0.0.1:45173/')
    const writeClipboard = vi.fn().mockResolvedValue(true)

    installBridge({
      reachPreviewUrl: reachPreviewUrl as unknown as Window['hermesDesktop']['reachPreviewUrl'],
      writeClipboard: writeClipboard as unknown as Window['hermesDesktop']['writeClipboard']
    })
    mountMenu()
    const host = attach('<a href="http://localhost:5173/">Dev</a>')

    fireEvent.contextMenu(host.querySelector('a')!)
    fireEvent.click(await screen.findByText('Copy resolved URL'))

    await waitFor(() => expect(writeClipboard).toHaveBeenCalledWith('http://127.0.0.1:45173/'))
  })

  it('opens the image menu with copy, address, and save', async () => {
    installBridge()
    mountMenu()
    const host = attach('<img src="https://example.com/pic.png" alt="pic">')

    fireEvent.contextMenu(host.querySelector('img')!)

    expect(await screen.findByText('Copy image')).toBeTruthy()
    expect(screen.getByText('Copy image address')).toBeTruthy()
    expect(screen.getByText('Save image as…')).toBeTruthy()
  })

  it('copies images via native bridge in Electron and via browser clipboard in Webapp', async () => {
    const contextMenuCopyImage = vi.fn().mockResolvedValue(undefined)
    installBridge({ contextMenuCopyImage: contextMenuCopyImage as unknown as Window['hermesDesktop']['contextMenuCopyImage'] })
    mountMenu()
    const host = attach('<img src="https://example.com/pic.png" alt="pic">')

    fireEvent.contextMenu(host.querySelector('img')!)
    fireEvent.click(await screen.findByText('Copy image'))

    expect(contextMenuCopyImage).toHaveBeenCalledTimes(1)

    // Webapp: no contextMenuCopyImage on bridge, falls back to copyImageFromUrl.
    const browserImageCopy = await import('@/lib/browser-image-copy')
    const copySpy = vi.spyOn(browserImageCopy, 'copyImageFromUrl').mockResolvedValue(true)
    installBridge({ contextMenuCopyImage: undefined })

    fireEvent.contextMenu(host.querySelector('img')!)
    fireEvent.click(await screen.findByText('Copy image'))

    await waitFor(() => expect(copySpy).toHaveBeenCalledWith('https://example.com/pic.png'))
    copySpy.mockRestore()
  })

  it('opens the edit menu in an editable and augments it with spellcheck', async () => {
    installBridge()
    mountMenu()
    const host = attach('<textarea></textarea>')

    fireEvent.contextMenu(host.querySelector('textarea')!)

    expect(await screen.findByText('Select all')).toBeTruthy()
    expect(screen.getByText('Paste')).toBeTruthy()
    expect(screen.queryByText('Add to dictionary')).toBeNull()

    // The main-process forward lands after the menu opened.
    augmentSpellcheck({ misspelledWord: 'teh', suggestions: ['the', 'ten'] })

    expect(await screen.findByText('Add to dictionary')).toBeTruthy()
    expect(screen.getByText('the')).toBeTruthy()
  })

  // A browser host whose bridge can run the edit verbs keeps the app menu too, cancelling its own.
  it.each(['electron', 'browser'])('%s: edit verbs run after the menu closed, field refocused', async hostKind => {
    const contextMenuEdit = vi.fn().mockResolvedValue(undefined)

    installBridge({ contextMenuEdit: contextMenuEdit as unknown as Window['hermesDesktop']['contextMenuEdit'] })
    window.document.documentElement.dataset.hermesDesktopHost = hostKind
    mountMenu()
    const host = attach('<textarea>some draft text</textarea>')
    const textarea = host.querySelector('textarea')!

    // Cut/copy act on the selection, so give the field one.
    textarea.setSelectionRange(0, 4)
    const event = createEvent.contextMenu(textarea, { bubbles: true, cancelable: true })
    fireEvent(textarea, event)
    fireEvent.click(await screen.findByText('Copy'))
    expect(event.defaultPrevented).toBe(hostKind === 'browser')

    // The verb waits a frame so the radix focus trap unmounts first —
    // dispatching while the trap holds focus sent the command to `body`.
    expect(contextMenuEdit).not.toHaveBeenCalled()

    await waitFor(() => expect(contextMenuEdit).toHaveBeenCalledWith('copy'))
    expect($contextMenu.get()).toBeNull()
    expect(document.activeElement).toBe(textarea)
  })

  it('keeps a modal textarea paste menu inside its dialog and restores focus', async () => {
    const contextMenuEdit = vi.fn().mockResolvedValue(undefined)

    installBridge({
      contextMenuEdit: contextMenuEdit as unknown as Window['hermesDesktop']['contextMenuEdit'],
      readClipboard: vi.fn().mockResolvedValue('clipboard payload')
    })
    render(
      <MemoryRouter>
        <AppContextMenu />
        <Dialog open>
          <DialogContent>
            <DialogTitle>Modal editor</DialogTitle>
            <textarea aria-label="modal textarea" />
          </DialogContent>
        </Dialog>
      </MemoryRouter>
    )
    const textarea = screen.getByLabelText('modal textarea')

    fireEvent.contextMenu(textarea)

    const paste = (await screen.findByText('Paste')).closest('[data-slot="dropdown-menu-item"]') as HTMLElement

    await waitFor(() => expect(paste.getAttribute('data-disabled')).toBeNull())

    const menu = paste.closest('[data-slot="dropdown-menu-content"]')
    const dialog = screen.getByRole('dialog')

    expect(dialog.contains(menu)).toBe(true)

    fireEvent.click(paste)

    await waitFor(() => expect(contextMenuEdit).toHaveBeenCalledWith('paste'))
    expect(document.activeElement).toBe(textarea)
  })

  it('grays out cut and copy when the field has text but no selection', async () => {
    installBridge()
    mountMenu()
    const host = attach('<textarea>plenty of text, none selected</textarea>')
    const textarea = host.querySelector('textarea')!

    textarea.setSelectionRange(0, 0)
    fireEvent.contextMenu(textarea)

    const item = (label: string) => screen.getByText(label).closest('[data-slot="dropdown-menu-item"]') as HTMLElement

    await screen.findByText('Select all')

    expect(item('Cut').getAttribute('data-disabled')).not.toBeNull()
    expect(item('Copy').getAttribute('data-disabled')).not.toBeNull()
    // Content is there, so select all stays live.
    expect(item('Select all').getAttribute('data-disabled')).toBeNull()
  })

  it('enables cut and copy when the field has a selection', async () => {
    installBridge()
    mountMenu()
    const host = attach('<textarea>pick some of this</textarea>')
    const textarea = host.querySelector('textarea')!

    textarea.setSelectionRange(0, 4)
    fireEvent.contextMenu(textarea)

    const item = (label: string) => screen.getByText(label).closest('[data-slot="dropdown-menu-item"]') as HTMLElement

    await screen.findByText('Select all')

    expect(item('Cut').getAttribute('data-disabled')).toBeNull()
    expect(item('Copy').getAttribute('data-disabled')).toBeNull()
  })

  it('select all stays inside the field and never reaches main', async () => {
    const contextMenuEdit = vi.fn().mockResolvedValue(undefined)

    installBridge({ contextMenuEdit: contextMenuEdit as unknown as Window['hermesDesktop']['contextMenuEdit'] })
    mountMenu()
    const host = attach('<textarea>alpha beta gamma</textarea>')
    const textarea = host.querySelector('textarea')!

    fireEvent.contextMenu(textarea)
    fireEvent.click(await screen.findByText('Select all'))

    // Renderer-side selection scoped to the field: main's selectAll acts on
    // the focused FRAME and selected the whole transcript when focus
    // slipped (the edit composer re-parents focus on blur).
    await waitFor(() => {
      expect(textarea.selectionStart).toBe(0)
      expect(textarea.selectionEnd).toBe('alpha beta gamma'.length)
    })
    expect(contextMenuEdit).not.toHaveBeenCalled()
    expect(document.activeElement).toBe(textarea)
  })

  it.each(
    ['contenteditable', 'textarea', 'input'].flatMap(kind =>
      ['teardown', 'pointerdown elsewhere', 'keydown elsewhere', 'pointerdown caret', 'keydown caret'].map(action => ({ kind, action }))
    )
  )('respects $action after $kind select all', async ({ kind, action }) => {
    installBridge()
    mountMenu()

    const html = {
      contenteditable: '<div contenteditable="true" tabindex="0">alpha <span>beta gamma</span></div>',
      textarea: '<textarea>alpha beta gamma</textarea>',
      input: '<input value="alpha beta gamma">'
    }

    const host = attach(html[kind as keyof typeof html] + '<button>Other focus</button>')
    const editable = host.firstElementChild as HTMLElement
    const other = host.querySelector('button')!

    if (kind === 'contenteditable') {
      Object.defineProperty(editable, 'isContentEditable', { value: true })
    }

    const expectSelected = () => {
      expect(document.activeElement).toBe(editable)

      if (editable instanceof HTMLInputElement || editable instanceof HTMLTextAreaElement) {
        expect(editable.selectionStart).toBe(0)
        expect(editable.selectionEnd).toBe(editable.value.length)
      } else {
        const selection = window.getSelection()!

        expect(selection.toString()).toBe(editable.textContent)
        expect(editable.contains(selection.anchorNode)).toBe(true)
        expect(editable.contains(selection.focusNode)).toBe(true)
      }
    }

    const stealSelection = () => {
      other.focus()

      if (editable instanceof HTMLInputElement || editable instanceof HTMLTextAreaElement) {
        editable.setSelectionRange(0, 0)
      } else {
        window.getSelection()!.removeAllRanges()
      }
    }

    fireEvent.contextMenu(editable)
    const item = await screen.findByText('Select all')

    vi.useFakeTimers()
    fireEvent.click(item)
    act(() => vi.advanceTimersToNextFrame())
    expectSelected()

    stealSelection()
    act(() => vi.advanceTimersToNextFrame())
    expectSelected()

    // Presence can remove the menu after the old twelve-frame limit.
    act(() => vi.advanceTimersByTime(300))

    if (action !== 'teardown') {
      const destination = action.endsWith('caret') ? editable : other

      // New user intent must win even when a control stops event bubbling.
      destination.addEventListener(action.split(' ')[0], event => event.stopPropagation(), { once: true })

      if (action.startsWith('pointerdown')) {
        fireEvent.pointerDown(destination)
      } else {
        fireEvent.keyDown(destination, { key: 'ArrowRight' })
      }

      destination.focus()

      if (editable instanceof HTMLInputElement || editable instanceof HTMLTextAreaElement) {
        editable.setSelectionRange(2, 2)
      } else {
        window.getSelection()!.collapse(editable.firstChild, 2)
      }

      act(() => vi.advanceTimersByTime(1000))
      expect(document.activeElement).toBe(destination)

      if (editable instanceof HTMLInputElement || editable instanceof HTMLTextAreaElement) {
        expect(editable.selectionStart).toBe(2)
        expect(editable.selectionEnd).toBe(2)
      } else {
        expect(window.getSelection()!.isCollapsed).toBe(true)
        expect(window.getSelection()!.anchorOffset).toBe(2)
      }

      expect(vi.getTimerCount()).toBe(0)

      return
    }

    stealSelection()
    act(() => vi.advanceTimersToNextFrame())
    expectSelected()
    act(() => vi.advanceTimersByTime(250))
    expectSelected()

    stealSelection()
    act(() => vi.advanceTimersByTime(1000))
    expect(document.activeElement).toBe(other)
    expect(vi.getTimerCount()).toBe(0)
  })

  it.each(
    ['contenteditable', 'textarea', 'input'].flatMap(kind =>
      ['pointerdown', 'keydown'].map(event => ({ kind, event }))
    )
  )('cancels $kind select all on $event before the initial frame', async ({ kind, event }) => {
    installBridge()
    mountMenu()

    const html = {
      contenteditable: '<div contenteditable="true" tabindex="0">alpha <span>beta gamma</span></div>',
      textarea: '<textarea>alpha beta gamma</textarea>',
      input: '<input value="alpha beta gamma">'
    }

    const host = attach(html[kind as keyof typeof html] + '<button>Other focus</button>')
    const editable = host.firstElementChild as HTMLElement
    const other = host.querySelector('button')!

    if (kind === 'contenteditable') {
      Object.defineProperty(editable, 'isContentEditable', { value: true })
    } else {
      (editable as HTMLInputElement | HTMLTextAreaElement).setSelectionRange(0, 0)
    }

    window.getSelection()!.removeAllRanges()
    fireEvent.contextMenu(editable)
    const item = await screen.findByText('Select all')

    vi.useFakeTimers()
    fireEvent.click(item)
    const focus = vi.spyOn(editable, 'focus')

    if (event === 'pointerdown') {
      fireEvent.pointerDown(other)
    } else {
      fireEvent.keyDown(other, { key: 'Tab' })
    }

    other.focus()
    act(() => vi.advanceTimersToNextFrame())
    act(() => vi.advanceTimersByTime(1000))
    expect(document.activeElement).toBe(other)
    expect(focus).not.toHaveBeenCalled()

    if (editable instanceof HTMLInputElement || editable instanceof HTMLTextAreaElement) {
      expect(editable.selectionStart).toBe(0)
      expect(editable.selectionEnd).toBe(0)
    } else {
      expect(window.getSelection()!.toString()).toBe('')
    }

    expect(vi.getTimerCount()).toBe(0)
  })

  it.each(['before initial frame', 'during guard'])('stops select all on disconnection %s', async timing => {
    installBridge()
    mountMenu()
    const host = attach('<textarea>alpha beta gamma</textarea>')
    const editable = host.querySelector('textarea')!

    fireEvent.contextMenu(editable)
    const item = await screen.findByText('Select all')

    vi.useFakeTimers()
    fireEvent.click(item)

    if (timing === 'during guard') {
      act(() => vi.advanceTimersToNextFrame())
      expect(document.activeElement).toBe(editable)
    }

    const focus = vi.spyOn(editable, 'focus')
    const select = vi.spyOn(editable, 'select')

    editable.remove()
    act(() => vi.advanceTimersToNextFrame())
    host.appendChild(editable)
    act(() => vi.advanceTimersByTime(1000))
    expect(focus).not.toHaveBeenCalled()
    expect(select).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('grays out cut, copy, and select all in an empty field', async () => {
    installBridge()
    mountMenu()
    const host = attach('<textarea></textarea>')

    fireEvent.contextMenu(host.querySelector('textarea')!)

    const item = (label: string) => screen.getByText(label).closest('[data-slot="dropdown-menu-item"]') as HTMLElement

    await screen.findByText('Select all')

    expect(item('Cut').getAttribute('data-disabled')).not.toBeNull()
    expect(item('Copy').getAttribute('data-disabled')).not.toBeNull()
    expect(item('Select all').getAttribute('data-disabled')).not.toBeNull()
  })

  it('keeps paste clickable even when the clipboard probe reports empty', async () => {
    // #91553: the dom paste action runs webContents.paste() in main — the
    // same path Ctrl+V takes, which resolves the system clipboard itself.
    // A renderer-side probe that comes back empty (as the Win32
    // clipboard.readText() bridge can while that path succeeds) must not
    // gray the item out; pasting on a truly empty clipboard is a no-op.
    const readClipboard = vi.fn().mockResolvedValue('')

    installBridge({ readClipboard: readClipboard as unknown as Window['hermesDesktop']['readClipboard'] })
    mountMenu()
    const host = attach('<textarea>text</textarea>')

    fireEvent.contextMenu(host.querySelector('textarea')!)

    const pasteItem = (await screen.findByText('Paste')).closest('[data-slot="dropdown-menu-item"]')!

    expect(pasteItem.getAttribute('data-disabled')).toBeNull()
  })

  it('skips plain right-clicks inside a skip-marked surface, but not links in it', async () => {
    installBridge()
    mountMenu()

    const host = attach(
      '<div data-context-menu-skip=""><p>bubble text</p><a href="https://example.com/in">In-bubble</a></div>'
    )

    fireEvent.contextMenu(host.querySelector('p')!)
    expect($contextMenu.get()).toBeNull()

    fireEvent.contextMenu(host.querySelector('a')!)
    expect(await screen.findByText('Copy URL')).toBeTruthy()
  })

  it('leaves surfaces with their own radix menu alone', () => {
    installBridge()
    mountMenu()
    const host = attach('<div data-slot="context-menu-trigger"><span>session row</span></div>')

    fireEvent.contextMenu(host.querySelector('span')!)

    expect($contextMenu.get()).toBeNull()
  })

  it('shows the terminal menu through a registered handle', async () => {
    installBridge()
    mountMenu()
    const host = attach('<div data-terminal=""><canvas></canvas></div>')
    const paste = vi.fn()

    const unregister = registerTerminalContextMenu(host.querySelector('[data-terminal]')!, {
      getSelection: () => 'picked text',
      paste,
      reload: vi.fn(),
      selectAll: vi.fn(),
      wordErase: null
    })

    fireEvent.contextMenu(host.querySelector('canvas')!)

    expect(await screen.findByText('Copy')).toBeTruthy()
    expect(screen.getByText('Paste')).toBeTruthy()
    expect(screen.getByText('Select all')).toBeTruthy()
    unregister()
  })

  it('hides paste on the read-only agent terminal', async () => {
    installBridge()
    mountMenu()
    const host = attach('<div data-terminal=""><canvas></canvas></div>')

    const unregister = registerTerminalContextMenu(host.querySelector('[data-terminal]')!, {
      getSelection: () => '',
      paste: null,
      reload: vi.fn(),
      selectAll: vi.fn(),
      wordErase: null
    })

    fireEvent.contextMenu(host.querySelector('canvas')!)

    expect(await screen.findByText('Select all')).toBeTruthy()
    expect(screen.queryByText('Paste')).toBeNull()
    unregister()
  })
})

describe('AppContextMenu guest (in-app browser)', () => {
  const guestHandle = (overrides: Partial<GuestMenuHandle> = {}): GuestMenuHandle => ({
    addToDictionary: vi.fn(),
    copyImage: vi.fn(),
    editCommand: vi.fn(),
    inspectElement: vi.fn(),
    replaceMisspelling: vi.fn(),
    ...overrides
  })

  const guestParams = (overrides: Partial<GuestMenuParams> = {}): GuestMenuParams => ({
    dictionarySuggestions: [],
    editFlags: { canCopy: true, canCut: true, canPaste: true, canSelectAll: true },
    hasImageContents: false,
    isEditable: false,
    linkURL: '',
    misspelledWord: '',
    selectionText: '',
    srcURL: '',
    ...overrides
  })

  it('runs inspect element against the handle', async () => {
    installBridge()
    mountMenu()
    const guest = guestHandle()

    openGuestContextMenu(10, 10, guestParams(), guest)
    fireEvent.click(await screen.findByText('Inspect element'))

    expect(guest.inspectElement).toHaveBeenCalled()
  })

  it('adds a link section above the tools for guest links', async () => {
    installBridge()
    mountMenu()

    openGuestContextMenu(10, 10, guestParams({ linkURL: 'https://example.com/deep' }), guestHandle())

    expect(await screen.findByText('Open in in-app browser')).toBeTruthy()
    expect(screen.getByText('Copy URL')).toBeTruthy()
    expect(screen.getByText('Inspect element')).toBeTruthy()
  })

  it('offers the page verbs on the page itself, greyed when there is nowhere to go', async () => {
    installBridge()
    mountMenu()
    const page = { forward: vi.fn(), print: vi.fn(), reload: vi.fn(), save: vi.fn() }

    openGuestContextMenu(10, 10, guestParams(), guestHandle({ page }))

    const item = (label: string) => screen.getByText(label).closest('[data-slot="dropdown-menu-item"]') as HTMLElement
    await screen.findByText('Save page as…')
    expect(item('Back').getAttribute('data-disabled')).not.toBeNull()
    expect(item('Forward').getAttribute('data-disabled')).toBeNull()

    fireEvent.click(screen.getByText('Print to PDF…'))
    expect(page.print).toHaveBeenCalledOnce()
  })

  it('searches the selected text in a new Browser tab', async () => {
    installBridge()
    mountMenu()

    openGuestContextMenu(10, 10, guestParams({ selectionText: ' tomato  seedlings in a cold spring ' }), guestHandle())
    fireEvent.click(await screen.findByText('Search the web for “tomato seedlings in a co…”'))

    expect($previewTabs.get().at(-1)?.target.url).toBe(
      'https://duckduckgo.com/?q=tomato%20seedlings%20in%20a%20cold%20spring'
    )
  })

  it('opens a localhost link of a pinned note on the machine of its chat, and one inside a page as it is', async () => {
    installBridge()
    setSessionOwnerResolver(id => (id === 'note-chat' ? { connectionId: 'box-b', profile: 'default' } : undefined))
    mountMenu()

    openGuestContextMenu(10, 10, guestParams({ linkURL: 'http://127.0.0.1:45173/next' }), guestHandle())
    fireEvent.click(await screen.findByText('Open in in-app browser'))
    await waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('http://127.0.0.1:45173/next'))
    expect($previewTabs.get().at(-1)?.target.machine).toBeUndefined()

    const note = attach('<div data-link-chat="note-chat"><a href="http://localhost:5173/">dev</a></div>')

    fireEvent.contextMenu(note.querySelector('a')!)
    fireEvent.click(await screen.findByText('Open in in-app browser'))
    await waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('http://localhost:5173/'))
    expect($previewTabs.get().at(-1)?.target.machine).toEqual({ connectionId: 'box-b', profile: 'default' })
    setSessionOwnerResolver(null)
  })

  it('grays out guest edit verbs from Chromium editFlags', async () => {
    installBridge()
    mountMenu()

    // An empty input: Chromium reports nothing to cut/copy/select, paste ok.
    openGuestContextMenu(
      10,
      10,
      guestParams({
        editFlags: { canCopy: false, canCut: false, canPaste: true, canSelectAll: false },
        isEditable: true
      }),
      guestHandle()
    )

    const item = (label: string) => screen.getByText(label).closest('[data-slot="dropdown-menu-item"]') as HTMLElement

    await screen.findByText('Select all')

    expect(item('Cut').getAttribute('data-disabled')).not.toBeNull()
    expect(item('Copy').getAttribute('data-disabled')).not.toBeNull()
    expect(item('Select all').getAttribute('data-disabled')).not.toBeNull()
    expect(item('Paste').getAttribute('data-disabled')).toBeNull()
  })

  it('dispatches guest edit verbs a frame after the menu closes', async () => {
    installBridge()
    mountMenu()
    const guest = guestHandle()

    openGuestContextMenu(10, 10, guestParams(), guest)
    fireEvent.click(await screen.findByText('Select all'))

    // Deferred past the radix unmount so the webview focus() is not stolen
    // back — dispatching with host focus selected the address bar + chat.
    expect(guest.editCommand).not.toHaveBeenCalled()

    await waitFor(() => expect(guest.editCommand).toHaveBeenCalledWith('selectAll'))
    expect($contextMenu.get()).toBeNull()
  })

  it('adds an image section with copy and save for guest images', async () => {
    installBridge()
    mountMenu()

    openGuestContextMenu(
      10,
      10,
      guestParams({ hasImageContents: true, srcURL: 'https://example.com/pic.png' }),
      guestHandle()
    )

    expect(await screen.findByText('Copy image')).toBeTruthy()
    expect(screen.getByText('Save image as…')).toBeTruthy()
  })

  it('shows spell suggestions immediately for guest editables', async () => {
    installBridge()
    mountMenu()
    const guest = guestHandle()

    openGuestContextMenu(
      10,
      10,
      guestParams({ dictionarySuggestions: ['the'], isEditable: true, misspelledWord: 'teh' }),
      guest
    )

    fireEvent.click(await screen.findByText('the'))

    expect(guest.replaceMisspelling).toHaveBeenCalledWith('the')
    expect(screen.queryByText('Add to dictionary')).toBeNull()
  })
})

describe('ContextMenuTrigger asChild', () => {
  it('keeps the coordinator marker when the child overwrites data-slot', () => {
    render(
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <footer data-slot="statusbar">bar</footer>
        </ContextMenuTrigger>
      </ContextMenu>
    )

    const footer = screen.getByText('bar')

    expect(footer.getAttribute('data-slot')).toBe('statusbar')
    expect(footer.hasAttribute(HERMES_CONTEXT_MENU_TRIGGER_ATTR)).toBe(true)
  })
})
