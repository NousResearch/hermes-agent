/**
 * TARGETS — which element a CSS selector means, on a page made of several
 * documents and component trees, and what to say when it means none.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { PageTree, SecretKit } from '../preview-secret'

import type { PreviewActHolder } from './types'
import type { VisibilityKit } from './visibility'

export interface TargetsKit {
  /** Would an action on `selector` land on `el`, and could it mean nothing in
   *  another component or frame? Only then is the agent told the selector. */
  leads(tree: PageTree, selector: string, el: Element): boolean
  /** What an inventory leaves out, in words: everything when it came back
   *  `empty`, and the controls of embedded pages of other sites. The browser
   *  keeps those from this page; unsaid, they are simply missing. */
  missing(empty: boolean): string | undefined
  pick(selector: string, holder: PreviewActHolder): { el?: Element; error?: string }
}

export function targetsKit(doc: Document, secrets: SecretKit, visibility: VisibilityKit): TargetsKit {
  const { drawn, live, visible } = visibility
  // How many of a selector's matches may be asked whether they can be seen,
  // which forces layout.
  const most = 200

  const foreign = (): string => {
    const sites: string[] = []

    for (const frame of secrets.deepQuery(doc, 'iframe, frame')) {
      const site = secrets.siteOf(frame) || 'an isolated page'

      if (!(frame as HTMLIFrameElement).contentDocument && sites.indexOf(site) === -1 && visible(frame)) {
        sites.push(site)
      }
    }

    return sites.length
      ? 'Part of this page is embedded from ' + sites.join(', ') + '. Its controls are not listed and cannot be used.'
      : ''
  }

  const missing = (empty: boolean): string | undefined => {
    const nothing = empty ? 'No interactive elements found — the page may still be loading. ' : ''

    return (nothing + foreign()).trim() || undefined
  }

  // The first match a person could see, not the first in the markup: pages
  // keep hidden copies of a control (a collapsed sidebar, an unopened menu).
  // Failing that, one that is at least drawn: a see-through file input or
  // checkbox still takes the click.
  const first = (matches: Element[]): Element | undefined =>
    matches.slice(0, most).find(visible) || matches.find(drawn)

  const leads = (tree: PageTree, selector: string, el: Element): boolean => {
    try {
      const matches = secrets.search(tree, selector)
      const home = el.getRootNode()

      return matches.length > 1
        ? matches.every(match => match.getRootNode() === home) && first(matches) === el
        : matches[0] === el
    } catch {
      return false
    }
  }

  const pick = (selector: string, holder: PreviewActHolder): { el?: Element; error?: string } => {
    let matches: Element[]

    try {
      matches = secrets.deepQuery(doc, selector)
    } catch {
      return { error: 'Not a valid CSS selector: ' + selector }
    }

    if (!matches.length) {
      return { error: ('No element matches ' + selector + '. ' + foreign()).trim() }
    }

    const el = first(matches)
    const gone = (holder.gone || []).filter(one => one.selector === selector)[0]

    // Listing the page again did not tell the agent whose selector it is now.
    if (el && gone && gone.home.deref() !== el.getRootNode()) {
      return {
        error: selector + ' was listed for a control that has left the page. Use a ref from the elements list instead.'
      }
    }

    const holders = (holder.book || []).filter(bound => bound.selector === selector)
    const told = holders.find(bound => bound.el === el) || holders[0]

    // The agent was told this selector for one control. If it now means one in
    // another component or frame, the page changed under it.
    if (el && told && told.el !== el && told.home !== el.getRootNode()) {
      return live(told.el) && visible(told.el)
        ? { el: told.el }
        : { error: selector + ' now leads to another part of the page than when it was listed. Call elements again.' }
    }

    return el ? { el } : { error: 'Only hidden elements match ' + selector + ', so nothing was done.' }
  }

  return { leads, missing, pick }
}
