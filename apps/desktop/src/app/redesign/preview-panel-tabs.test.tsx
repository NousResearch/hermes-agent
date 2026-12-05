import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it } from 'vitest'

import { PaneTab } from '@/components/ui/pane-tab'

// Real cascade over a rendered side-panel PaneTab. jsdom keeps CSS nesting in
// the CSSOM but never applies it, so the stylesheet is flattened from its parsed
// rules (resolving `&` against the parent selector) and injected as the actual
// stylesheet, then read back through getComputedStyle.
const PORTAL_CSS = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), 'portal-shell.css'), 'utf8')

interface StyleRule extends CSSRule {
  cssRules?: CSSRuleList
  selectorText: string
  style: CSSStyleDeclaration
}

function flattenRules(rules: CSSRuleList, parent = ''): string {
  let css = ''

  for (const rule of Array.from(rules)) {
    if (!('selectorText' in rule) || !('style' in rule)) {
      continue
    }

    const styled = rule as StyleRule
    const selector = parent ? styled.selectorText.replaceAll('&', parent) : styled.selectorText

    css += `${selector}{${styled.style.cssText}}\n`

    if (styled.cssRules?.length) {
      css += flattenRules(styled.cssRules, selector)
    }
  }

  return css
}

let flattened = ''

beforeAll(() => {
  const style = window.document.createElement('style')

  style.textContent = PORTAL_CSS
  window.document.head.append(style)
  flattened = flattenRules(style.sheet!.cssRules)
  style.remove()
})

afterEach(() => {
  cleanup()
  window.document.documentElement.removeAttribute('data-shell')
})

function renderPanelTab(zonePane: string, paneId: string) {
  window.document.documentElement.setAttribute('data-shell', 'portal')

  const { container } = render(
    <>
      <style>{flattened}</style>
      <div data-tree-group="" data-zone-pane={zonePane}>
        <div data-panel-header="">
          <PaneTab data-tree-tab={paneId} onClose={() => undefined} role="tab">
            <span data-testid="lead">icon</span>
            <span>label</span>
          </PaneTab>
        </div>
      </div>
    </>
  )

  return container
}

const closeOf = (container: HTMLElement) => {
  const close = container.querySelector<HTMLElement>('[data-slot="pane-tab-close"]')

  expect(close).toBeTruthy()

  return getComputedStyle(close!)
}

describe('side panel preview tab close', () => {
  it('keeps the preview close in the trailing lane and always visible', () => {
    const container = renderPanelTab('preview-tile:page', 'preview-tile:page')
    const style = closeOf(container)

    expect(style.getPropertyValue('inset-inline')).toBe('auto 0.375rem')
    expect(style.opacity).toBe('1')
    expect(style.pointerEvents).toBe('auto')
    expect(getComputedStyle(container.querySelector('[data-testid="lead"]')!).opacity).toBe('1')
  })

  it('still swaps to the leading lane on a normal side-panel tool tab', () => {
    const container = renderPanelTab('files', 'files')

    expect(closeOf(container).getPropertyValue('inset-inline')).toBe('0.375rem auto')
  })

  it('keeps preview tabs out of the lead swap even when Files is the active panel tab', () => {
    const container = renderPanelTab('files', 'preview-tile:page')
    const style = closeOf(container)

    // The side-panel block is active for this zone (`data-zone-pane='files'`),
    // yet the preview tab's close stays trailing: the `:not([data-tree-tab^=…])`
    // guards excluded it from the lead swap.
    expect(style.getPropertyValue('inset-inline')).toBe('auto 0.375rem')
    expect(getComputedStyle(container.querySelector('[data-testid="lead"]')!).opacity).toBe('1')
  })
})
