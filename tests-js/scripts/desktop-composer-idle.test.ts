// @vitest-environment jsdom
import { expect, test } from 'vitest'

import { type ComposerLocator, type ComposerPage, waitForComposerIdle } from './desktop-chat-smoke.ts'

function splitTopLevelSelectors(selector: string): string[] {
  const parts: string[] = []
  let current = ''
  let quote: '"' | "'" | null = null
  let bracketDepth = 0
  let parenDepth = 0

  for (let i = 0; i < selector.length; i++) {
    const ch = selector[i]

    if (quote) {
      current += ch

      if (ch === '\\' && i + 1 < selector.length) {
        current += selector[++i]
      } else if (ch === quote) {
        quote = null
      }

      continue
    }

    if (ch === '"' || ch === "'") {
      quote = ch
      current += ch
    } else if (ch === '[') {
      bracketDepth++
      current += ch
    } else if (ch === ']') {
      bracketDepth = Math.max(0, bracketDepth - 1)
      current += ch
    } else if (ch === '(') {
      parenDepth++
      current += ch
    } else if (ch === ')') {
      parenDepth = Math.max(0, parenDepth - 1)
      current += ch
    } else if (ch === ',' && bracketDepth === 0 && parenDepth === 0) {
      const trimmed = current.trim()

      if (trimmed) {
        parts.push(trimmed)
      }

      current = ''
    } else {
      current += ch
    }
  }

  const trimmed = current.trim()

  if (trimmed) {
    parts.push(trimmed)
  }

  return parts
}

function isDomElementVisible(element: Element): boolean {
  if (!element.isConnected) {
    return false
  }

  const style = getComputedStyle(element)

  if (style.visibility === 'hidden' || style.visibility === 'collapse') {
    return false
  }

  for (let current: Element | null = element; current; current = current.parentElement) {
    if (current.hasAttribute('hidden') || getComputedStyle(current).display === 'none') {
      return false
    }
  }

  return true
}

/** Renders `html` as the document body and answers the Playwright locator calls `waitForComposerIdle` makes. */
function createDomComposerPage(html: string, options?: { onCount?: (count: number) => void }): ComposerPage {
  document.body.innerHTML = html

  const queryScoped = (scopes: readonly ParentNode[], selector: string): Element[] => {
    const matches = new Set<Element>()

    for (const rawBranch of splitTopLevelSelectors(selector)) {
      const requireVisible = rawBranch.endsWith(':visible')
      const cssSelector = requireVisible ? rawBranch.slice(0, -':visible'.length) : rawBranch

      for (const scope of scopes) {
        for (const el of scope.querySelectorAll(cssSelector)) {
          if (!requireVisible || isDomElementVisible(el)) {
            matches.add(el)
          }
        }
      }
    }

    return [...matches]
  }

  const makeLocator = (resolve: () => readonly Element[]): ComposerLocator => ({
    locator: (subSelector: string): ComposerLocator => makeLocator((): Element[] => queryScoped(resolve(), subSelector)),
    count: async (): Promise<number> => {
      const matched = resolve().length
      options?.onCount?.(matched)

      return matched
    },
    first: (): ComposerLocator => makeLocator((): readonly Element[] => resolve().slice(0, 1)),
    isVisible: async (): Promise<boolean> => {
      const [first] = resolve()

      return Boolean(first && isDomElementVisible(first))
    },
  })

  return {
    locator: (selector: string): ComposerLocator => makeLocator((): Element[] => queryScoped([document], selector)),
  }
}

test('waitForComposerIdle accepts Portal idle composer controls and settles after Stop clears', async (): Promise<void> => {
  const cases = [
    '<form data-slot="composer-root"><button class="portal-composer-talk" aria-label="Talk to Hermes" type="button"></button></form>',
    '<form data-slot="composer-root"><button class="portal-composer-talk" aria-label="Hermes に話す" type="button"></button></form>',
    '<form data-slot="composer-root"><button aria-label="Talk to Hermes" type="button"></button></form>',
    '<form data-slot="composer-root"><button class="portal-composer-stop" aria-label="Stop" style="display: none" type="button"></button><button class="portal-composer-talk" aria-label="Talk to Hermes" type="button"></button></form>',
    // A Stop elsewhere on the page does not hold the composer open.
    '<div class="sidebar"><button aria-label="Stop" type="button"></button></div><form data-slot="composer-root"><button class="portal-composer-talk" aria-label="Talk to Hermes" type="button"></button></form>',
    // A hidden idle control ahead of the visible one is skipped, not picked as first().
    '<form data-slot="composer-root"><button class="portal-composer-talk" aria-label="Talk to Hermes" hidden type="button"></button><button class="portal-composer-talk" aria-label="Talk to Hermes" type="button"></button></form>',
  ]

  for (const html of cases) {
    await expect(waitForComposerIdle(createDomComposerPage(html), 5_000)).resolves.toBeUndefined()
  }

  // Starts with Portal Stop visible, then swaps to Talk once the first poll observes Stop.
  const observedStopCounts: number[] = []

  const live = createDomComposerPage(
    '<form data-slot="composer-root"><button class="portal-composer-stop" aria-label="Stop" type="button"></button></form>',
    {
      onCount: (stopCount: number): void => {
        observedStopCounts.push(stopCount)

        if (observedStopCounts.length === 1) {
          queueMicrotask((): void => {
            const root = document.querySelector('[data-slot="composer-root"]')

            if (root) {
              root.innerHTML = '<button class="portal-composer-talk" aria-label="Talk to Hermes" type="button"></button>'
            }
          })
        }
      },
    },
  )

  await expect(waitForComposerIdle(live, 5_000)).resolves.toBeUndefined()
  expect(observedStopCounts).toEqual([1, 0])
})

test('waitForComposerIdle accepts Classic voice and legacy submit Send controls inside composer-root', async (): Promise<void> => {
  const cases = [
    '<form data-slot="composer-root"><button aria-label="Start voice conversation" type="button"></button></form>',
    '<form data-slot="composer-root"><button type="submit" aria-label="Send"></button></form>',
  ]

  for (const html of cases) {
    await expect(waitForComposerIdle(createDomComposerPage(html), 5_000)).resolves.toBeUndefined()
  }
})

test('waitForComposerIdle rejects a stuck Stop control inside composer-root', async (): Promise<void> => {
  // A visible idle control sits beside each Stop that only one Stop branch matches, so the
  // rejection comes from that branch: aria-label for Classic, the class for localized Portal.
  const cases = [
    '<form data-slot="composer-root"><button type="submit" aria-label="Stop"></button><button aria-label="Start voice conversation" type="button"></button></form>',
    '<form data-slot="composer-root"><button class="portal-composer-stop" aria-label="Stop" type="button"></button></form>',
    '<form data-slot="composer-root"><button class="portal-composer-stop" aria-label="停止" type="button"></button><button class="portal-composer-talk" aria-label="Hermes に話す" type="button"></button></form>',
    '<form data-slot="composer-root"><button class="portal-composer-stop" aria-label="Stop" type="button"></button><button class="portal-composer-talk" aria-label="Talk to Hermes" type="button"></button></form>',
  ]

  for (const html of cases) {
    await expect(waitForComposerIdle(createDomComposerPage(html), 50)).rejects.toThrow()
  }
})

test('waitForComposerIdle ignores matching controls outside composer-root, hidden buttons, and non-submit Send', async (): Promise<void> => {
  const cases = [
    '<div class="sidebar"><button class="portal-composer-talk" aria-label="Talk to Hermes" type="button"></button><button aria-label="Start voice conversation" type="button"></button><button type="submit" aria-label="Send"></button></div><form data-slot="composer-root"><div contenteditable="true"></div></form>',
    '<div class="sidebar"><button class="portal-composer-talk" aria-label="Talk to Hermes" type="button"></button><button type="submit" aria-label="Send"></button></div>',
    '<form data-slot="composer-root"><button class="portal-composer-talk" aria-label="Talk to Hermes" style="display: none" type="button"></button></form>',
    '<form data-slot="composer-root"><button class="portal-composer-talk" aria-label="Talk to Hermes" hidden type="button"></button></form>',
    '<form data-slot="composer-root"><button type="button" aria-label="Send"></button></form>',
  ]

  for (const html of cases) {
    await expect(waitForComposerIdle(createDomComposerPage(html), 50)).rejects.toThrow()
  }
})
