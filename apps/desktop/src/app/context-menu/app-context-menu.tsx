import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'
import { useEffect, useMemo } from 'react'

import { COMPOSER_AREAS } from '@/app/chat/composer/contrib'
import { requestComposerFocus } from '@/app/chat/composer/focus'
import { searchAddress } from '@/app/chat/right-rail/preview-address'
import { terminalMenuHandleFor } from '@/app/right-sidebar/terminal/terminal-context-menu'
import { openStarMapNodeMenuFor } from '@/app/starmap/context-menu-handle'
import { DROPDOWN_KIT } from '@/components/ui/actions-menu'
import { Codicon } from '@/components/ui/codicon'
import { HERMES_CONTEXT_MENU_TRIGGER_ATTR } from '@/components/ui/context-menu'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { useContributions } from '@/contrib/react/use-contributions'
import { registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'
import { type Translations, useI18n } from '@/i18n'
import { copyImageFromUrl } from '@/lib/browser-image-copy'
import { writeClipboardText } from '@/lib/clipboard'
import { hostPathLabel, hudForcesNativeLinks, normalizeExternalUrl, openExternalLink } from '@/lib/external-link'
import { hostHas } from '@/lib/host-capabilities'
import { formatCombo } from '@/lib/keybinds/combo'
import { isLoopbackPreviewUrl } from '@/lib/local-preview'
import { isRemoteGateway } from '@/lib/media'
import { reachablePreviewUrl, targetFrom } from '@/lib/preview-reach'
import { noteUserOpen } from '@/lib/preview-touch'
import { isBrowserOwnedTouch } from '@/lib/touch-interaction'
import { openUrlInNewBrowserTab } from '@/store/preview'
import { setReplyTarget } from '@/store/reply-target'
import { $focusedStoredSessionId } from '@/store/session-focus'

import { type ComposerMenuRow, type ComposerMenuTarget, resolveComposerMenuSections } from './composer-menu'
import {
  CONTEXT_MENU_AREAS,
  type LinkContextMenuItem,
  type LinkContextMenuProvider,
  type LinkContextMenuTarget
} from './contrib'
import { ShellMenuItems } from './shell-menu-items'
import {
  $contextMenu,
  augmentSpellcheck,
  closeContextMenu,
  type OpenContextMenu,
  openDomContextMenu,
  openTerminalContextMenu
} from './store'
import { type ContextMenuDomTarget, isWebUrl, resolveDomTarget } from './target'

/** Marks a surface that owns PLAIN right-clicks itself (the user-message
 *  reaction bubble). Owned targets inside it — links, images, editables,
 *  selections — still get the app menu. */
export const CONTEXT_MENU_SKIP_ATTR = 'data-context-menu-skip'

/** `from`: the chat the link belongs to, when that is not the one in front. A link INSIDE a Browser page
 *  has none: that page already loads through its forward, so the link's own address is the reachable one. */
function openInAppBrowser(url: string, from?: string): void {
  noteUserOpen(url)
  openUrlInNewBrowserTab(url, hostPathLabel(url), targetFrom({ kind: 'url', label: url, source: url, url }, from))
}

// Accelerators shown beside the edit verbs. Display only — Chromium's
// before-input-event handling already executes the chords; the menu just
// advertises them the way the native menu did. `formatCombo` renders
// mod as ⌘ on macOS and Ctrl elsewhere.
const EDIT_SHORTCUTS = {
  copy: formatCombo('mod+c'),
  cut: formatCombo('mod+x'),
  paste: formatCombo('mod+v'),
  selectAll: formatCombo('mod+a')
} as const

function isNativeMediaContextMenu(event: MouseEvent): boolean {
  const path = typeof event.composedPath === 'function' ? event.composedPath() : []

  return [event.target, ...path].some(target => target instanceof HTMLMediaElement)
}

/** Take a gesture the app menu answers away from other renderer handlers,
 * cancelling the browser's native menu only where it would open alongside. */
function claimContextMenuGesture(event: MouseEvent) {
  if (hostHas('browserContextMenu')) {
    event.preventDefault()
  }

  event.stopPropagation()
}

/** Rows a `contextMenu.link` provider contributes for one right-click. A
 *  throwing provider contributes nothing; labels are clamped and the total is
 *  capped so a broken plugin cannot fill the menu. */
const LINK_MENU_MAX_ROWS = 12
const LINK_LABEL_MAX = 80

function resolveLinkMenuRows(
  contributions: readonly Contribution[],
  target: LinkContextMenuTarget
): Array<LinkContextMenuItem & { key: string }> {
  const rows: Array<LinkContextMenuItem & { key: string }> = []

  for (const contribution of contributions) {
    const provider = contribution.data as LinkContextMenuProvider | undefined

    if (!provider || typeof provider.items !== 'function') {
      continue
    }

    try {
      for (const item of provider.items(target) ?? []) {
        if (rows.length >= LINK_MENU_MAX_ROWS) {
          return rows
        }

        // eslint-disable-next-line no-control-regex -- strip control chars from a plugin-supplied menu label
        const label = typeof item?.label === 'string' ? item.label.replace(/[\u0000-\u001f\u007f]/g, ' ').trim() : ''

        if (!label || typeof item.onSelect !== 'function') {
          continue
        }

        rows.push({
          icon: typeof item.icon === 'string' ? item.icon : undefined,
          key: `${contribution.id}:${rows.length}`,
          label: label.slice(0, LINK_LABEL_MAX),
          onSelect: item.onSelect
        })
      }
    } catch {
      // A throwing provider contributes nothing; the core rows still render.
    }
  }

  return rows
}

function linkProviderRows(
  rows: ReadonlyArray<LinkContextMenuItem & { key: string }>,
  target: LinkContextMenuTarget
): ReactNode[] {
  return rows.map(row => (
    <Item icon={row.icon} key={row.key} label={row.label} onSelect={() => row.onSelect(target)} />
  ))
}

const resolvedComposerSections = new WeakMap<
  ComposerMenuTarget,
  { contributions: readonly Contribution[]; sections: ComposerMenuRow[][] }
>()

/** A provider's `items` runs once per right-click: a browser host's gesture asks first whether
 * any rows apply, and the open menu reuses that answer until a plugin registers or unloads. */
function composerSectionsFor(contributions: readonly Contribution[], target: ComposerMenuTarget): ComposerMenuRow[][] {
  const resolved = resolvedComposerSections.get(target)

  if (resolved?.contributions === contributions) {
    return resolved.sections
  }

  const sections = resolveComposerMenuSections(contributions, target)

  resolvedComposerSections.set(target, { contributions, sections })

  return sections
}

/** Our Cut, Copy and Paste run through Electron main (`contextMenuEdit`) and our spelling rows
 * come from its spellcheck feed; a browser host has neither. */
function lacksEditVerbs(): boolean {
  return !hostHas('mainProcessEditVerbs') && !window.hermesDesktop?.contextMenuEdit
}

/** Without them an editable keeps the browser's own menu, where both work: pane and row menus
 * stay closed and the native menu is not cancelled. Plugin rows that apply there keep the app
 * menu, which then leaves out the verbs it cannot run. Returns whether it left the gesture. */
function leaveEditableToBrowser(event: MouseEvent, target: ContextMenuDomTarget): boolean {
  const composer = target.composer

  const left = Boolean(
    target.editable &&
    lacksEditVerbs() &&
    !(composer && composerSectionsFor(registry.getArea(COMPOSER_AREAS.contextMenu), composer).length)
  )

  if (left) {
    event.stopPropagation()
  }

  return left
}

// A checkbox, radio, slider or button has no edit verbs or spelling for the browser to offer.
const TEXT_INPUT_TYPES = new Set(['email', 'number', 'password', 'search', 'tel', 'text', 'url'])

/** A row, tab or status-bar menu yields only to a text field inside it: any other control there
 * still opens the row's menu, and a host with our edit verbs resolves nothing. */
function leaveRowTextFieldToBrowser(event: MouseEvent, element: Element | null) {
  if (!lacksEditVerbs()) {
    return
  }

  const typed =
    element instanceof HTMLInputElement
      ? TEXT_INPUT_TYPES.has(element.type)
      : element instanceof HTMLTextAreaElement || Boolean(element?.closest('[contenteditable]'))

  if (typed) {
    leaveEditableToBrowser(event, resolveDomTarget(element))
  }
}

/** An item: codicon + label, or label + faded right-aligned shortcut. Edit
 *  verbs (cut/copy/paste/select all) drop the icon and show the accelerator
 *  instead, like the native menus they replaced. */
function Item({
  disabled,
  icon,
  label,
  onSelect,
  shortcut
}: {
  disabled?: boolean
  icon?: string
  label: string
  onSelect: () => void
  shortcut?: string
}) {
  return (
    <DropdownMenuItem disabled={disabled} onSelect={onSelect}>
      {icon ? <Codicon name={icon} size="0.875rem" /> : null}
      <span>{label}</span>
      {shortcut ? <DropdownMenuShortcut>{shortcut}</DropdownMenuShortcut> : null}
    </DropdownMenuItem>
  )
}

function terminalSections(open: Extract<OpenContextMenu, { kind: 'terminal' }>, t: Translations): ReactNode[][] {
  const { terminal } = open
  const selection = terminal.getSelection()

  return [
    [
      selection ? (
        <Item
          icon="copy"
          key="terminal-copy"
          label={t.common.copy}
          onSelect={() => void writeClipboardText(selection)}
        />
      ) : null,
      terminal.paste ? (
        <Item
          disabled={!open.clipboardHasText}
          icon="clippy"
          key="terminal-paste"
          label={t.contextMenu.edit.paste}
          onSelect={() =>
            void window.hermesDesktop?.readClipboard().then(text => (text ? terminal.paste?.(text) : undefined))
          }
        />
      ) : null,
      <Item
        icon="list-selection"
        key="terminal-select-all"
        label={t.contextMenu.edit.selectAll}
        onSelect={() => terminal.selectAll()}
      />
    ].filter(Boolean)
  ]
}

/** One section per plugin, already ordered and capped by the resolver; each row
 *  runs after the menu closed, like the built-in edit verbs. */
function composerItemSections(sections: ComposerMenuRow[][], afterClose: (run: () => void) => void): ReactNode[][] {
  return sections.map(rows =>
    rows.map(row => (
      <Item disabled={row.disabled} key={row.key} label={row.label} onSelect={() => afterClose(row.run)} />
    ))
  )
}

function hasCuttableSelection(formField: HTMLInputElement | HTMLTextAreaElement | null, selectionText: string) {
  return formField ? (formField.selectionStart ?? 0) !== (formField.selectionEnd ?? 0) : selectionText.length > 0
}

function copyDomImage(imageUrl: string) {
  if (window.hermesDesktop?.contextMenuCopyImage) {
    void window.hermesDesktop.contextMenuCopyImage()
  } else if (imageUrl) {
    void copyImageFromUrl(imageUrl)
  }
}

function domImageSection(
  target: ContextMenuDomTarget,
  copy: Translations['contextMenu'],
  openInApp: boolean
): ReactNode[] {
  const imageIsWeb = isWebUrl(target.imageUrl)

  return [
    imageIsWeb && openInApp ? (
      <Item
        icon="globe"
        key="image-open-app"
        label={copy.link.openInApp}
        onSelect={() => openInAppBrowser(target.imageUrl, target.linkChat)}
      />
    ) : null,
    imageIsWeb ? (
      <Item
        icon="link-external"
        key="image-open-external"
        label={copy.link.openExternal}
        onSelect={() => openExternalLink(target.imageUrl)}
      />
    ) : null,
    window.hermesDesktop?.contextMenuCopyImage || target.imageUrl ? (
      <Item
        icon="file-media"
        key="image-copy"
        label={copy.image.copyImage}
        onSelect={() => copyDomImage(target.imageUrl)}
      />
    ) : null,
    target.imageUrl ? (
      <Item
        icon="copy"
        key="image-copy-address"
        label={copy.image.copyImageAddress}
        onSelect={() => void writeClipboardText(target.imageUrl)}
      />
    ) : null,
    target.imageUrl ? (
      <Item
        icon="save"
        key="image-save"
        label={copy.image.saveImageAs}
        onSelect={() => void window.hermesDesktop?.saveImageFromUrl?.(target.imageUrl)}
      />
    ) : null
  ].filter(Boolean)
}

function domSections(
  open: Extract<OpenContextMenu, { kind: 'dom' }>,
  t: Translations,
  composerSections: ComposerMenuRow[][],
  linkRows: ReadonlyArray<LinkContextMenuItem & { key: string }> = []
): ReactNode[][] {
  const copy = t.contextMenu
  const { spellcheck, target } = open
  const sections: ReactNode[][] = []
  const linkUrl = target.linkUrl ? normalizeExternalUrl(target.linkUrl) : ''
  const linkIsWeb = isWebUrl(linkUrl)
  const openInApp = !hudForcesNativeLinks()
  const showResolvedCopy = linkIsWeb && isRemoteGateway() && isLoopbackPreviewUrl(linkUrl)

  // Reply sits first for a message, Discord-style. Selection text was captured
  // at right-click time by the resolver, so a quoted snippet is already clean.
  if (target.reply) {
    sections.push([
      <Item
        icon="reply"
        key="message-reply"
        label={t.assistant.thread.reply}
        onSelect={() => {
          const { composerTarget, reply, sessionKey } = target.reply!

          closeContextMenu()
          requestAnimationFrame(() => {
            setReplyTarget(sessionKey, reply)
            requestComposerFocus(composerTarget ?? 'active')
          })
        }}
      />
    ])
  }

  // The edit verbs and spell-check actions act on the sender's FOCUSED
  // element in main. Focus cannot be restored while the menu is open: the
  // radix content is a focus trap, so a focus() here is immediately stolen
  // back, the command then runs against `body`, and select-all grabs the
  // WHOLE transcript instead of the field. Close the menu first, then focus
  // and dispatch on the next frame — after the trap is unmounted.
  const withEditableFocus = (action: () => void) => {
    const editable = target.editable

    closeContextMenu()
    requestAnimationFrame(() => {
      editable?.focus()
      action()
    })
  }

  const editableCommand = (command: 'copy' | 'cut' | 'paste') => {
    withEditableFocus(() => void window.hermesDesktop?.contextMenuEdit?.(command))
  }

  // Select all runs entirely in the renderer, scoped to the editable itself.
  // Main's selectAll acts on whatever the FOCUSED FRAME considers "all" and
  // has no notion of the field the menu was opened on — with any focus slip
  // (the edit composer re-parents focus on blur) it selected the whole
  // transcript. A renderer range cannot escape the field.
  const selectAllInEditable = () => {
    withEditableFocus(() => {
      const editable = target.editable

      if (editable instanceof HTMLInputElement || editable instanceof HTMLTextAreaElement) {
        editable.select()

        return
      }

      if (editable) {
        const range = document.createRange()

        range.selectNodeContents(editable)

        const selection = window.getSelection()

        selection?.removeAllRanges()
        selection?.addRange(range)
      }
    })
  }

  const spellcheckAction = (action: { kind: 'add' | 'replace'; word: string }) => {
    withEditableFocus(() => void window.hermesDesktop?.contextMenuSpellcheck?.(action))
  }

  if (linkUrl) {
    sections.push(
      [
        linkIsWeb && openInApp ? (
          <Item
            icon="globe"
            key="link-open-app"
            label={copy.link.openInApp}
            onSelect={() => openInAppBrowser(linkUrl, target.linkChat)}
          />
        ) : null,
        <Item
          icon="link-external"
          key="link-open-external"
          label={copy.link.openExternal}
          onSelect={() => openExternalLink(linkUrl)}
        />,
        <Item
          icon="copy"
          key="link-copy"
          label={copy.link.copyUrl}
          onSelect={() => void writeClipboardText(linkUrl)}
        />,
        showResolvedCopy ? (
          <Item
            icon="copy"
            key="link-copy-resolved"
            label={copy.link.copyResolvedUrl}
            onSelect={() =>
              void reachablePreviewUrl(linkUrl, target.linkChat ?? $focusedStoredSessionId.get()).then(writeClipboardText)
            }
          />
        ) : null,
        ...linkProviderRows(linkRows, { surface: 'app', url: linkUrl })
      ].filter(Boolean)
    )
  }

  if (target.onImage) {
    sections.push(domImageSection(target, copy, openInApp))
  }

  if (target.editable) {
    if (spellcheck) {
      sections.push([
        ...spellcheck.suggestions
          .slice(0, 5)
          .map(suggestion => (
            <Item
              icon="edit"
              key={`spell-${suggestion}`}
              label={suggestion}
              onSelect={() => spellcheckAction({ kind: 'replace', word: suggestion })}
            />
          )),
        <Item
          icon="book"
          key="spell-add"
          label={copy.edit.addToDictionary}
          onSelect={() => spellcheckAction({ kind: 'add', word: spellcheck.misspelledWord })}
        />
      ])
    }

    // Plugin rows (composer only), after the app's own spell-check rows.
    sections.push(...composerItemSections(composerSections, withEditableFocus))

    // Verb availability mirrors the native menu: cut/copy act on the
    // SELECTION, so they need selected text — not just field content.
    // Inputs and textareas carry their selection on the element (Chrome
    // never reflects it into window.getSelection()); contenteditable uses
    // the document selection the resolver captured. Select all needs the
    // field to hold anything. Paste is intentionally NOT gated on a
    // clipboard probe: its action is webContents.paste() in main — the
    // same path Ctrl+V takes — which resolves the system clipboard itself,
    // while the renderer-side readClipboard probe can report empty on
    // Windows even when that path succeeds (#91553). Pasting with an
    // empty clipboard is a harmless no-op, so the item fails open.
    const formField =
      target.editable instanceof HTMLInputElement || target.editable instanceof HTMLTextAreaElement
        ? target.editable
        : null

    const fieldText = formField ? formField.value : (target.editable?.textContent ?? '')

    const hasFieldText = fieldText.length > 0

    const canCutCopy = hasCuttableSelection(formField, target.selectionText)

    const editVerbs = [
      <Item
        disabled={!canCutCopy}
        key="edit-cut"
        label={copy.edit.cut}
        onSelect={() => editableCommand('cut')}
        shortcut={EDIT_SHORTCUTS.cut}
      />,
      <Item
        disabled={!canCutCopy}
        key="edit-copy"
        label={t.common.copy}
        onSelect={() => editableCommand('copy')}
        shortcut={EDIT_SHORTCUTS.copy}
      />,
      <Item
        key="edit-paste"
        label={copy.edit.paste}
        onSelect={() => editableCommand('paste')}
        shortcut={EDIT_SHORTCUTS.paste}
      />
    ]

    // Never offer a verb that cannot run: without contextMenuEdit only plugin rows bring us here.
    if (!lacksEditVerbs()) {
      sections.push(editVerbs)
    }

    sections.push([
      <Item
        disabled={!hasFieldText}
        key="edit-select-all"
        label={copy.edit.selectAll}
        onSelect={selectAllInEditable}
        shortcut={EDIT_SHORTCUTS.selectAll}
      />
    ])
  } else if (target.selectionText) {
    sections.push([
      <Item
        icon="copy"
        key="selection-copy"
        label={t.common.copy}
        onSelect={() => void writeClipboardText(target.selectionText)}
      />
    ])
  }

  return sections
}

/** Back, Forward, Reload, Save and Print, for a click on the page itself. */
function guestPageSections({ guest, params }: Extract<OpenContextMenu, { kind: 'guest' }>, t: Translations): ReactNode[][] {
  const { page } = guest
  const isOnSomething =
    params.linkURL || params.srcURL || params.hasImageContents || params.isEditable || params.selectionText.trim()

  if (!page || isOnSomething) {
    return []
  }

  const web = t.preview.web
  const copy = t.contextMenu.page

  return [
    [
      <Item disabled={!page.back} icon="arrow-left" key="guest-back" label={web.goBack} onSelect={() => page.back?.()} />,
      <Item
        disabled={!page.forward}
        icon="arrow-right"
        key="guest-forward"
        label={web.goForward}
        onSelect={() => page.forward?.()}
      />,
      <Item icon="refresh" key="guest-reload" label={web.reload} onSelect={page.reload} />
    ],
    [
      <Item disabled={!page.save} icon="save" key="guest-save" label={copy.saveAs} onSelect={() => page.save?.()} />,
      <Item icon="file-pdf" key="guest-print" label={copy.print} onSelect={page.print} />
    ]
  ]
}

const SEARCH_LABEL_LENGTH = 24

function clipLabel(text: string): string {
  const letters = [...text.trim().replace(/\s+/g, ' ')]
  const clipped = letters.slice(0, SEARCH_LABEL_LENGTH).join('')

  return letters.length > SEARCH_LABEL_LENGTH ? `${clipped.trimEnd()}…` : clipped
}

/** The guest (in-app browser) menu: the page's own entries, or link/image/
 *  selection/editable sections from the Chromium params, plus select all for
 *  the page, closed by Inspect element. Copy URL, open externally and the
 *  console live on the browser bar, not here. */
function guestSections(
  open: Extract<OpenContextMenu, { kind: 'guest' }>,
  t: Translations,
  linkRows: ReadonlyArray<LinkContextMenuItem & { key: string }> = []
): ReactNode[][] {
  const copy = t.contextMenu
  const { guest, params } = open
  const sections = guestPageSections(open, t)
  const linkUrl = params.linkURL
  const imageUrl = params.srcURL
  const openInApp = !hudForcesNativeLinks()

  // Same trap-timing rule as the dom side: dispatch AFTER the menu closes,
  // so the webview's focus() is not stolen back by the radix content.
  const guestEdit = (command: 'copy' | 'cut' | 'paste' | 'selectAll') => {
    closeContextMenu()
    requestAnimationFrame(() => guest.editCommand(command))
  }

  if (linkUrl) {
    sections.push(
      [
        isWebUrl(linkUrl) && openInApp ? (
          <Item
            icon="globe"
            key="guest-link-open-app"
            label={copy.link.openInApp}
            onSelect={() => openInAppBrowser(linkUrl)}
          />
        ) : null,
        <Item
          icon="link-external"
          key="guest-link-open-external"
          label={copy.link.openExternal}
          onSelect={() => openExternalLink(linkUrl)}
        />,
        <Item
          icon="copy"
          key="guest-link-copy"
          label={copy.link.copyUrl}
          onSelect={() => void writeClipboardText(linkUrl)}
        />,
        ...linkProviderRows(linkRows, { surface: 'guest', url: normalizeExternalUrl(linkUrl) })
      ].filter(Boolean)
    )
  }

  if (params.hasImageContents || imageUrl) {
    sections.push(
      [
        isWebUrl(imageUrl) ? (
          <Item
            icon="link-external"
            key="guest-image-open-external"
            label={copy.link.openExternal}
            onSelect={() => openExternalLink(imageUrl)}
          />
        ) : null,
        params.hasImageContents ? (
          <Item icon="file-media" key="guest-image-copy" label={copy.image.copyImage} onSelect={guest.copyImage} />
        ) : null,
        imageUrl ? (
          <Item
            icon="copy"
            key="guest-image-copy-address"
            label={copy.image.copyImageAddress}
            onSelect={() => void writeClipboardText(imageUrl)}
          />
        ) : null,
        imageUrl ? (
          <Item
            icon="save"
            key="guest-image-save"
            label={copy.image.saveImageAs}
            onSelect={() => void window.hermesDesktop?.saveImageFromUrl?.(imageUrl)}
          />
        ) : null
      ].filter(Boolean)
    )
  }

  if (params.isEditable) {
    if (params.misspelledWord && params.dictionarySuggestions.length > 0) {
      sections.push([
        ...params.dictionarySuggestions
          .slice(0, 5)
          .map(suggestion => (
            <Item
              icon="edit"
              key={`guest-spell-${suggestion}`}
              label={suggestion}
              onSelect={() => guest.replaceMisspelling(suggestion)}
            />
          )),
        <Item
          icon="book"
          key="guest-spell-add"
          label={copy.edit.addToDictionary}
          onSelect={() => guest.addToDictionary(params.misspelledWord)}
        />
      ])
    }

    // Chromium's editFlags gate the verbs — the same availability verdict
    // the native menu showed (empty field → no cut/copy/select-all, empty
    // clipboard → no paste).
    sections.push([
      <Item
        disabled={!params.editFlags.canCut}
        key="guest-edit-cut"
        label={copy.edit.cut}
        onSelect={() => guestEdit('cut')}
        shortcut={EDIT_SHORTCUTS.cut}
      />,
      <Item
        disabled={!params.editFlags.canCopy}
        key="guest-edit-copy"
        label={t.common.copy}
        onSelect={() => guestEdit('copy')}
        shortcut={EDIT_SHORTCUTS.copy}
      />,
      <Item
        disabled={!params.editFlags.canPaste}
        key="guest-edit-paste"
        label={copy.edit.paste}
        onSelect={() => guestEdit('paste')}
        shortcut={EDIT_SHORTCUTS.paste}
      />
    ])
    sections.push([
      <Item
        disabled={!params.editFlags.canSelectAll}
        key="guest-edit-select-all"
        label={copy.edit.selectAll}
        onSelect={() => guestEdit('selectAll')}
        shortcut={EDIT_SHORTCUTS.selectAll}
      />
    ])
  } else if (params.selectionText.trim()) {
    sections.push([
      <Item icon="copy" key="guest-selection-copy" label={t.common.copy} onSelect={() => guestEdit('copy')} />,
      ...(openInApp
        ? [
            <Item
              icon="search"
              key="guest-selection-search"
              label={t.preview.web.searchWeb(clipLabel(params.selectionText))}
              onSelect={() => openInAppBrowser(searchAddress(params.selectionText))}
            />
          ]
        : [])
    ])
  }

  // Text tool for the page itself: select all works everywhere Chromium
  // says it can (a bare page has no field to scope to, so it selects the
  // page content).
  if (!params.isEditable) {
    sections.push([
      <Item
        disabled={!params.editFlags.canSelectAll}
        key="guest-select-all"
        label={copy.edit.selectAll}
        onSelect={() => guestEdit('selectAll')}
        shortcut={EDIT_SHORTCUTS.selectAll}
      />
    ])
  }

  // Inspect element closes every guest menu — the one page tool that earns
  // its place on any click.
  sections.push([
    <Item icon="inspect" key="guest-inspect" label={copy.page.inspectElement} onSelect={guest.inspectElement} />
  ])

  return sections
}

/**
 * THE app context menu: one capture-phase listener, one store, one menu.
 *
 * Every right-click in the app resolves here first. Radix-owned surfaces
 * (session rows and other `context-menu-trigger` wrappers) keep their own
 * menus; the reaction bubble keeps plain right-clicks; terminals and the
 * Star Map answer through registered handles; everything else gets a menu
 * assembled from what the click landed on — link, image, editable,
 * selection — with the window verbs as the empty-target fallback. Replaced
 * both the native Electron menu and the shell fallback wrapper, so labels
 * come from the locale files like every other surface.
 */
export function AppContextMenu() {
  const { t } = useI18n()
  const open = useStore($contextMenu)
  const composerContributions = useContributions(COMPOSER_AREAS.contextMenu)
  const linkContributions = useContributions(CONTEXT_MENU_AREAS.link)
  const composerTarget = open?.kind === 'dom' ? open.target.composer : null

  // Resolved once per right-click, like the composer sections below.
  const linkTarget = useMemo<LinkContextMenuTarget | null>(() => {
    if (open?.kind === 'dom' && open.target.linkUrl) {
      return { surface: 'app', url: normalizeExternalUrl(open.target.linkUrl) }
    }

    if (open?.kind === 'guest' && open.params.linkURL) {
      return { surface: 'guest', url: normalizeExternalUrl(open.params.linkURL) }
    }

    return null
  }, [open])

  const linkRows = useMemo(
    () => (linkTarget && linkContributions.length ? resolveLinkMenuRows(linkContributions, linkTarget) : []),
    [linkContributions, linkTarget]
  )

  // Resolved once per right-click (the target is captured at open and kept
  // across the late spell-check update), and again only if a plugin
  // registers or unloads while the menu is up.
  const composerSections = useMemo(
    () =>
      composerTarget && composerContributions.length ? composerSectionsFor(composerContributions, composerTarget) : [],
    [composerContributions, composerTarget]
  )

  useEffect(() => {
    // Electron needs unprevented gestures for main-process spellcheck and
    // image coordinates. Webapp must cancel the browser's native menu when
    // we own the gesture, or it opens alongside the app menu; editables keep
    // the native menu there, for its working edit verbs and spelling suggestions.
    const onContextMenu = (event: MouseEvent) => {
      const element = event.target instanceof Element ? event.target : null

      // Stop pane/row fallback menus without cancelling the native menu.
      // Explicit app actions live in More.
      if (isBrowserOwnedTouch(event)) {
        event.stopPropagation()

        return
      }

      const trigger = element?.closest(`[${HERMES_CONTEXT_MENU_TRIGGER_ATTR}], [data-slot="context-menu-trigger"]`)

      // Only the pane-body wrapper is a fallback menu. Explicit row, tab and
      // status-bar menus still own their whole gesture, even inside a pane.
      if (trigger && !trigger.hasAttribute('data-zone-body')) {
        // A text field in one (the Files tree's inline rename) still keeps the browser's own menu.
        leaveRowTextFieldToBrowser(event, element)

        return
      }

      // Browser-owned media controls need their native context menu, including
      // save and picture-in-picture actions. Chromium can retarget a control
      // hit through the media element's UA shadow tree, so inspect the whole
      // composed path instead of relying only on event.target.
      if (hostHas('browserContextMenu') && isNativeMediaContextMenu(event)) {
        return
      }

      // The Star Map owns node hits, but empty canvas space still reaches the
      // shell fallback below. A canvas-wide opt-out would lose that fallback.
      if (openStarMapNodeMenuFor(element, event.clientX, event.clientY)) {
        event.preventDefault()
        event.stopPropagation()

        return
      }

      // A terminal's canvas has no DOM to resolve; its registered handle
      // carries the xterm selection and paste path instead.
      const terminal = terminalMenuHandleFor(element)

      if (terminal) {
        claimContextMenuGesture(event)
        openTerminalContextMenu(event.clientX, event.clientY, terminal)

        return
      }

      const target = resolveDomTarget(element)
      const selection = window.getSelection()

      const selected = Boolean(
        target.selectionText &&
        element &&
        selection &&
        Array.from({ length: selection.rangeCount }, (_, index) => selection.getRangeAt(index)).some(range =>
          range.intersectsNode(element)
        )
      )

      const owned = Boolean(target.linkUrl || target.onImage || target.editable || selected)

      if (leaveEditableToBrowser(event, target)) {
        return
      }

      // A selection elsewhere in the same pane must not take its bare menu.
      if (!owned && trigger) {
        return
      }

      // The reaction bubble owns bare right-clicks; a link inside it still
      // opens the link menu.
      if (!owned && element?.closest(`[${CONTEXT_MENU_SKIP_ATTR}]`)) {
        return
      }

      claimContextMenuGesture(event)
      openDomContextMenu(event.clientX, event.clientY, target)
    }

    window.addEventListener('contextmenu', onContextMenu, true)

    return () => window.removeEventListener('contextmenu', onContextMenu, true)
  }, [])

  // Spell-check facts arrive from main after the menu opens (Chromium reports
  // them on its own context-menu event); attach them to the open menu.
  useEffect(() => window.hermesDesktop?.onContextMenuSpellcheck?.(augmentSpellcheck), [])

  if (!open) {
    return null
  }

  const sections =
    open.kind === 'terminal'
      ? terminalSections(open, t)
      : open.kind === 'guest'
        ? guestSections(open, t, linkRows)
        : (list => (list.length ? list : [[<ShellMenuItems key="shell" kit={DROPDOWN_KIT} />]]))(
            domSections(open, t, composerSections, linkRows)
          )

  return (
    <DropdownMenu
      onOpenChange={openState => {
        if (!openState) {
          closeContextMenu()
        }
      }}
      open
    >
      <DropdownMenuTrigger asChild>
        {/* A zero-size anchor at the click point: the menu positions against
            it exactly like a real trigger. Convert viewport click coords into
            CSS px when the Webapp applies CSS zoom on <html>. */}
        <span
          aria-hidden
          style={{
            left: `calc(${open.x}px / var(--browser-ui-scale, 1))`,
            position: 'fixed',
            top: `calc(${open.y}px / var(--browser-ui-scale, 1))`
          }}
        />
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        className="w-56"
        onCloseAutoFocus={event => event.preventDefault()}
        portalContainer={open.kind === 'dom' ? open.target.dialogPortalContainer : undefined}
        side="bottom"
      >
        {sections.map((section, index) => (
          // Sections are positional by construction, so the index IS the key.
          <div className="contents" key={index}>
            {index > 0 && <DropdownMenuSeparator />}
            {section}
          </div>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
