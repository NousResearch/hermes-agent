/**
 * Context-menu contribution surfaces — the app's right-click menu is mostly
 * core-owned (edit verbs, link verbs, spelling), with one seam plugins can
 * add rows to: the link menu a right-click on an anchor opens.
 *
 *   data kind (`data`):  contextMenu.link  (LinkContextMenuProvider)
 *
 * A provider's `items(target)` runs once per right-click on a link. Rows are
 * rendered under the core link verbs (`Open in in-app browser`, `Open in
 * external browser`, `Copy URL`) in the provider's own order, capped per
 * plugin. `target.url` is already normalized (a bare domain carries its
 * `https://`), so a provider can hand it straight to the OS.
 *
 * Core keeps ownership of its own verbs — this seam AUGMENTS the menu, it
 * never replaces or reorders the built-in rows.
 */

export const CONTEXT_MENU_AREAS = {
  /** Data contributions (`LinkContextMenuProvider`) whose rows appear on a
   *  right-click on a link, in the app transcript and inside the in-app
   *  browser. */
  link: 'contextMenu.link'
} as const

/** What a `contextMenu.link` provider sees when the user right-clicks a link:
 *  the normalized URL and which surface the click landed on (`app` = the
 *  chat/page renderer, `guest` = a page loaded in the in-app browser). */
export interface LinkContextMenuTarget {
  readonly url: string
  readonly surface: 'app' | 'guest'
}

/** One row the app renders for a plugin in the link context menu. */
export interface LinkContextMenuItem {
  /** Plain text; control characters are stripped and it is clamped. */
  label: string
  /** Codicon name (e.g. `'link-external'`, `'globe'`). Optional. */
  icon?: string
  onSelect: (target: LinkContextMenuTarget) => void
}

/** Payload of a `contextMenu.link` data contribution. `items` runs once per
 *  right-click on a link; return `[]` for "nothing from me". A provider that
 *  throws contributes nothing and the rest of the menu is unaffected. */
export interface LinkContextMenuProvider {
  items: (target: LinkContextMenuTarget) => readonly LinkContextMenuItem[]
}
