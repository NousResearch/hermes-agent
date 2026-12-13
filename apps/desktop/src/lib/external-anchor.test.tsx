// @vitest-environment jsdom
import { createRequire } from 'node:module'

import { fireEvent, render, screen } from '@testing-library/react'
import { RuleTester } from 'oxlint/plugins-dev'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { DocsLink } from '@/components/onboarding/flow'
import { handleExternalAnchorAuxClick, handleExternalAnchorClick } from '@/lib/external-link'

type OxlintRule = Parameters<RuleTester['run']>[1]

const desktopRules = createRequire(import.meta.url)('../../oxlint-plugins/desktop-rules.mjs') as {
  default: { rules: Record<string, OxlintRule> }
}

const originalDesktop = window.hermesDesktop

afterEach(() => {
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: originalDesktop,
    writable: true
  })
})

describe('DocsLink and external anchor click routing', () => {
  it('routes Re-open verification page clicks and middle-clicks through hermesDesktop.openExternal', () => {
    const openExternal = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { openExternal },
      writable: true
    })

    const url = 'https://portal.nousresearch.com/device?user_code=88Q1-ABCD'
    render(<DocsLink href={url}>Re-open verification page</DocsLink>)

    const link = screen.getByRole('link', { name: 'Re-open verification page' })
    expect(link.getAttribute('href')).toBe(url)

    const clickEvent = new MouseEvent('click', { bubbles: true, cancelable: true })
    link.dispatchEvent(clickEvent)
    expect(clickEvent.defaultPrevented).toBe(true)
    expect(openExternal).toHaveBeenCalledTimes(1)
    expect(openExternal).toHaveBeenCalledWith(url)

    const middleClick = new MouseEvent('auxclick', { bubbles: true, button: 1, cancelable: true })
    link.dispatchEvent(middleClick)
    expect(middleClick.defaultPrevented).toBe(true)
    expect(openExternal).toHaveBeenCalledTimes(2)

    // Right-click (button 2) must not trigger openExternal so the link context menu still works.
    const rightClick = new MouseEvent('auxclick', { bubbles: true, button: 2, cancelable: true })
    link.dispatchEvent(rightClick)
    expect(rightClick.defaultPrevented).toBe(false)
    expect(openExternal).toHaveBeenCalledTimes(2)
  })

  it('leaves native anchor navigation alone when no desktop bridge is installed', () => {
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: undefined,
      writable: true
    })

    const preventDefault = vi.fn()
    handleExternalAnchorClick({ defaultPrevented: false, preventDefault }, 'https://portal.nousresearch.com/device')
    expect(preventDefault).not.toHaveBeenCalled()

    handleExternalAnchorAuxClick(
      { button: 1, defaultPrevented: false, preventDefault },
      'https://portal.nousresearch.com/device'
    )
    expect(preventDefault).not.toHaveBeenCalled()
  })

  it('skips when already defaultPrevented or href is empty', () => {
    const openExternal = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { openExternal },
      writable: true
    })

    const preventDefault = vi.fn()
    handleExternalAnchorClick({ defaultPrevented: true, preventDefault }, 'https://example.com')
    handleExternalAnchorClick({ defaultPrevented: false, preventDefault }, '')
    handleExternalAnchorClick({ defaultPrevented: false, preventDefault }, undefined)

    expect(preventDefault).not.toHaveBeenCalled()
    expect(openExternal).not.toHaveBeenCalled()
  })

  it('fires on keyboard-synthesized click events via Testing Library fireEvent.click', () => {
    const openExternal = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { openExternal },
      writable: true
    })

    render(<DocsLink href="https://portal.nousresearch.com/device">Re-open</DocsLink>)
    fireEvent.click(screen.getByRole('link', { name: 'Re-open' }))
    expect(openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/device')
  })
})

RuleTester.describe = describe
RuleTester.it = it
RuleTester.itOnly = it.only

new RuleTester().run('no-bare-target-blank', desktopRules.default.rules['no-bare-target-blank'], {
  valid: [
    {
      code: '<a href={url} onClick={e => handleExternalAnchorClick(e, url)} target="_blank">Open</a>',
      filename: 'src/components/onboarding/flow.tsx'
    },
    {
      code: '<a href="#section">Jump</a>',
      filename: 'src/components/onboarding/flow.tsx'
    }
  ],
  invalid: [
    {
      code: '<a href={url} rel="noreferrer" target="_blank">Open</a>',
      errors: [{ messageId: 'bare' }],
      filename: 'src/components/onboarding/flow.tsx'
    },
    {
      code: '<a href={url} target={ok ? "_blank" : undefined}>Open</a>',
      errors: [{ messageId: 'bare' }],
      filename: 'src/components/onboarding/flow.tsx'
    }
  ]
})
