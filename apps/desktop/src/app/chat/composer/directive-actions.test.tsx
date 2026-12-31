import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { IS_MAC } from '@/lib/keybinds/combo'
import { onResponseAnnotationsOpen } from '@/lib/response-annotations'
import { $previewTabs, closeRightRail } from '@/store/preview'

import { ComposerDirectiveActions } from './directive-actions'
import { refChipElement, refChipHtml } from './rich-editor'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

const openSession = vi.fn()

vi.mock('@/app/open-session', () => ({ openSession: (...args: unknown[]) => openSession(...args) }))

/** A live contenteditable holding real chips, with the watcher bound to it —
 *  the same pair both composers mount. */
function mountEditor(chips: { kind: string; value: string }[]) {
  const editor = document.createElement('div')

  editor.contentEditable = 'true'
  editor.append(...chips.map(chip => refChipElement(chip.kind, `\`${chip.value}\``)))
  document.body.append(editor)

  render(
    <I18nProvider configClient={null} initialLocale="en">
      <ComposerDirectiveActions editorRef={{ current: editor }} />
    </I18nProvider>
  )

  return editor
}

function chips(editor: HTMLElement, kind: string) {
  return Array.from(editor.querySelectorAll(`[data-ref-kind="${kind}"]`))
}

function hover(node: Element) {
  fireEvent.pointerOver(node, { bubbles: true })
}

/** The reference the visible action pill points at, or null when there is none. */
function pillValue() {
  return document.querySelector('[data-slot="composer-directive-action"]')?.getAttribute('data-value') ?? null
}

afterEach(() => {
  cleanup()
  document.body.replaceChildren()
  closeRightRail()
  delete desktopWindow.hermesDesktop
  openSession.mockReset()
  vi.useRealTimers()
})

describe('ComposerDirectiveActions', () => {
  it('opens a url in the in-app browser rather than navigating the app', async () => {
    const openExternal = vi.fn().mockResolvedValue(undefined)

    desktopWindow.hermesDesktop = { openExternal } as unknown as Window['hermesDesktop']

    const editor = mountEditor([{ kind: 'url', value: 'https://example.com/docs' }])

    hover(chips(editor, 'url')[0]!)
    fireEvent.click(screen.getByRole('button'))

    expect(openExternal).not.toHaveBeenCalled()
    await vi.waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('https://example.com/docs'))
    expect(pillValue()).toBeNull()
  })

  // Platform-specific on purpose (same rule as lib/external-link.test.tsx):
  // ⌘ on macOS, Ctrl elsewhere. The suite runs as non-mac.
  it('sends the pill to the system browser on the platform open-elsewhere modifier', () => {
    const openExternal = vi.fn().mockResolvedValue(undefined)

    desktopWindow.hermesDesktop = { openExternal } as unknown as Window['hermesDesktop']

    const editor = mountEditor([{ kind: 'url', value: 'https://example.com/docs' }])

    hover(chips(editor, 'url')[0]!)
    fireEvent.click(screen.getByRole('button'), IS_MAC ? { metaKey: true } : { ctrlKey: true })

    expect(openExternal).toHaveBeenCalledWith('https://example.com/docs')
    expect($previewTabs.get()).toHaveLength(0)
  })

  it('runs the kind-specific action — a session chip opens the session', async () => {
    const editor = mountEditor([{ kind: 'session', value: 'default/20260722_204335_d62c16' }])

    hover(chips(editor, 'session')[0]!)
    fireEvent.click(screen.getByRole('button'))
    // openSessionRef lazy-imports the navigator, so the call lands a tick later.
    await vi.waitFor(() =>
      expect(openSession).toHaveBeenCalledWith('20260722_204335_d62c16', expect.any(Function), 'tab')
    )
  })

  it('leaves kinds with no action alone', () => {
    const editor = mountEditor([{ kind: 'file', value: 'src/main.tsx' }])

    hover(chips(editor, 'file')[0]!)

    expect(pillValue()).toBeNull()
  })

  it('follows the pointer from one chip to the next', () => {
    const editor = mountEditor([
      { kind: 'url', value: 'https://one.example' },
      { kind: 'url', value: 'https://two.example' }
    ])

    const [first, second] = chips(editor, 'url')

    hover(first!)

    expect(pillValue()).toBe('https://one.example')

    hover(second!)

    expect(pillValue()).toBe('https://two.example')
  })

  it('keeps the pill up through a slow diagonal transit to it', () => {
    vi.useFakeTimers()

    const editor = mountEditor([{ kind: 'url', value: 'https://example.com' }])
    const chip = chips(editor, 'url')[0]!

    hover(chip)
    fireEvent.pointerOut(chip, { relatedTarget: null })
    // The pointer is still in the gap between chip and pill — beyond the old
    // 120 ms window, not yet on the pill's own hover.
    act(() => {
      vi.advanceTimersByTime(300)
    })
    expect(pillValue()).toBe('https://example.com')

    fireEvent.mouseEnter(screen.getByRole('button').parentElement!)
    act(() => {
      vi.advanceTimersByTime(500)
    })

    expect(pillValue()).toBe('https://example.com')

    const button = screen.getByRole('button')
    fireEvent.pointerOut(button, { relatedTarget: button.firstElementChild })
    act(() => {
      vi.advanceTimersByTime(750)
    })
    expect(pillValue()).toBe('https://example.com')
  })

  it('still hides shortly after the pointer leaves the pill for good', () => {
    vi.useFakeTimers()

    const editor = mountEditor([{ kind: 'url', value: 'https://example.com' }])
    const chip = chips(editor, 'url')[0]!

    hover(chip)
    fireEvent.pointerOut(chip, { relatedTarget: null })
    fireEvent.mouseEnter(screen.getByRole('button').parentElement!)
    fireEvent.mouseLeave(screen.getByRole('button').parentElement!)
    act(() => {
      vi.advanceTimersByTime(300)
    })
    fireEvent.pointerOut(document.body, { relatedTarget: document.documentElement })
    act(() => {
      vi.advanceTimersByTime(200)
    })

    expect(pillValue()).toBeNull()
  })

  it('binds to the document so a late-attached editor still gets the affordance', () => {
    // The edit composer's editor isn't reliably in the DOM when the effect
    // first runs; a document listener that reads the editor lazily works
    // regardless — this is the whole reason it binds to document, not editor.
    const editor = document.createElement('div')

    editor.contentEditable = 'true'
    editor.append(refChipElement('url', '`https://late.example`'))

    render(
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerDirectiveActions editorRef={{ current: editor }} />
      </I18nProvider>
    )

    // Editor attached AFTER mount.
    document.body.append(editor)
    hover(editor.querySelector('[data-ref-kind="url"]')!)

    expect(pillValue()).toBe('https://late.example')
  })

  it('divides chip coordinates by Webapp CSS zoom so the portalled pill stays directly above its chip', () => {
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')

    try {
      const editor = mountEditor([{ kind: 'url', value: 'https://zoomed.example' }])
      const chip = chips(editor, 'url')[0]! as HTMLElement

      Object.defineProperty(chip, 'currentCSSZoom', { configurable: true, value: 1.25 })
      vi.spyOn(chip, 'getBoundingClientRect').mockReturnValue(new DOMRect(500, 300, 150, 25))

      hover(chip)

      const pill = window.document.querySelector('[data-slot="composer-directive-action"]') as HTMLElement
      expect(pill.style.left).toBe('400px')
      expect(pill.style.top).toBe('240px')
    } finally {
      window.document.documentElement.style.removeProperty('--browser-ui-scale')
    }
  })
})


describe('annotation preview intent', () => {
  it.each(['element', 'html'])('keeps open and remove as separate keyboard controls in %s chips', factory => {
    const value = JSON.stringify({ type: 'response-annotations', version: 1, label: '1 annotation', annotations: [{ id: 'a', text: 'Selected words', comment: '' }] })
    const editor = mountEditor([{ kind: 'annotation', value }])

    if (factory === 'html') {
      editor.innerHTML = refChipHtml('annotation', `\`${value}\``)
    }

    const chip = chips(editor, 'annotation')[0]!
    const controls = chip.querySelectorAll<HTMLElement>('[role="button"]')
    expect(chip.getAttribute('role')).toBe('group')
    expect(chip.querySelector('[data-annotation-label]')?.textContent).toBe('1 annotation')
    expect(controls).toHaveLength(2)
    expect(chip.querySelector('[role="button"] [role="button"]')).toBeNull()
    const received = vi.fn()
    const off = onResponseAnnotationsOpen(received)

    try {
      for (const [index, control] of [...controls].entries()) {
        expect(control.tabIndex).toBe(0)
        control.focus()
        fireEvent.keyDown(control, { key: 'Enter' })
        expect(received.mock.calls.at(-1)?.[0]).toMatchObject({ value, editable: true, remove: index === 1 })
      }
    } finally {
      off()
    }
  })
  it('exposes hover and keyboard previews without activating or removing the attachment', () => {
    const value = JSON.stringify({ type: 'response-annotations', version: 1, label: '1 annotation', annotations: [{ id: 'a', text: 'Selected words', comment: '' }] })
    const editor = mountEditor([{ kind: 'annotation', value }])
    const chip = chips(editor, 'annotation')[0]!
    const received = vi.fn()
    const off = onResponseAnnotationsOpen(received)

    try {
      hover(chip)
      expect(received.mock.calls.at(-1)?.[0]).toMatchObject({ value, editable: true, interaction: 'hover' })
      expect(pillValue()).toBeNull()
      // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
      fireEvent.pointerOut(chip, { relatedTarget: document.body })
      expect(received.mock.calls.at(-1)?.[0].interaction).toBe('leave')
      fireEvent.focusIn(chip)
      expect(received.mock.calls.at(-1)?.[0].interaction).toBe('focus')
      fireEvent.focusOut(chip)
      expect(received.mock.calls.at(-1)?.[0].interaction).toBe('leave')
      expect(editor.contains(chip)).toBe(true)
      expect(received.mock.calls.every(([request]) => !request.remove)).toBe(true)
    } finally { off() }
  })

  it('opens a readable fallback preview and still removes draft chips when the plugin is absent', async () => {
    const value = JSON.stringify({
      type: 'response-annotations',
      version: 1,
      label: '1 annotation',
      annotations: [{ id: 'a', text: 'Selected words', comment: 'Plugin-off comment' }]
    })
    const editor = mountEditor([{ kind: 'annotation', value }])
    const chip = chips(editor, 'annotation')[0]!
    const openControl = chip.querySelector<HTMLElement>('[data-annotation-open]')!
    const onInput = vi.fn()
    editor.addEventListener('input', onInput)

    // With no plugin listener registered, opening the draft chip shows the built-in readable preview.
    openControl.focus()
    fireEvent.keyDown(openControl, { key: 'Enter' })
    const dialog = screen.getByRole('dialog', { name: '1 annotation' })
    expect(dialog.textContent).toContain('Selected words')
    expect(dialog.textContent).toContain('Plugin-off comment')

    fireEvent.keyDown(dialog, { key: 'Escape' })
    expect(screen.queryByRole('dialog')).toBeNull()

    // Reopen and verify clicking the outer chip padding toggles closed (no bounce reopen).
    fireEvent.click(openControl)
    expect(screen.getByRole('dialog', { name: '1 annotation' })).toBeTruthy()
    fireEvent.pointerDown(chip)
    fireEvent.click(chip)
    expect(screen.queryByRole('dialog')).toBeNull()

    // Reopen and verify detaching the chip (e.g. keyboard chat switch) closes the fallback.
    fireEvent.click(openControl)
    expect(screen.getByRole('dialog', { name: '1 annotation' })).toBeTruthy()
    const replacementChip = refChipElement('annotation', `\`${value}\``)
    await act(async () => {
      editor.replaceChildren(replacementChip)
      await Promise.resolve()
    })
    expect(screen.queryByRole('dialog')).toBeNull()

    // With no plugin listener registered, the remove control still removes the chip,
    // signals input, and restores focus to the editor.
    const nextRemoveControl = replacementChip.querySelector<HTMLElement>('[data-annotation-remove]')!
    editor.tabIndex = 0
    nextRemoveControl.focus()
    fireEvent.click(nextRemoveControl)
    expect(editor.contains(replacementChip)).toBe(false)
    expect(onInput).toHaveBeenCalledOnce()
    expect(editor.ownerDocument.activeElement).toBe(editor)
  })
})
