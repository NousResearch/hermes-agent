/**
 * TARGETS — which element a CSS selector means, on a page made of several
 * documents and component trees, and what to say when it means none.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { SecretKit } from '../preview-secret'

import type { VisibilityKit } from './visibility'

export interface TargetsKit {
  /** What an inventory leaves out, in words: everything when it came back
   *  `empty`, and the controls of embedded pages of other sites. The browser
   *  keeps those from this page; unsaid, they are simply missing. */
  missing(empty: boolean): string | undefined
  pick(selector: string): { el?: Element; error?: string }
}

export function targetsKit(doc: Document, secrets: SecretKit, visibility: VisibilityKit): TargetsKit {
  const { drawn, visible } = visibility
  // How many of a selector's matches may be asked whether they can be seen,
  // which forces layout.
  const most = 200

  const foreign = (): string => {
    const sites: string[] = []

    for (const frame of secrets.deepQuery(doc, 'iframe, frame')) {
      const site = secrets.siteOf(frame) || 'an isolated page'

      if (!(frame as HTMLIFrameElement).contentDocument && sites.indexOf(site) === -1 && visible(frame, true)) {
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

  const pick = (selector: string): { el?: Element; error?: string } => {
    let matches: Element[]

    try {
      matches = secrets.deepQuery(doc, selector)
    } catch {
      return { error: 'Not a valid CSS selector: ' + selector }
    }

    if (!matches.length) {
      return { error: ('No element matches ' + selector + '. ' + foreign()).trim() }
    }

    // The first match a person could see, not the first in the markup: pages
    // keep hidden copies of a control (a collapsed sidebar, an unopened menu).
    // Failing that, one that is at least drawn: a see-through file input or
    // checkbox still takes the click.
    const el = matches.slice(0, most).find(match => visible(match, true)) || matches.find(drawn)

    return el ? { el } : { error: 'Only hidden elements match ' + selector + ', so nothing was done.' }
  }

  return { missing, pick }
}
