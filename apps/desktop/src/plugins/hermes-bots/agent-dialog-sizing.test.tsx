// @vitest-environment jsdom
/**
 * Edit Profile and New Agent are fixed-width dialogs. The native CSS resize
 * grip (and the resizable Capabilities viewport inside Edit Profile) is gone:
 * dragging it was laggy, and the dialog used to jump sideways when Advanced
 * expanded. These tests pin the replacement contract — no resize affordance,
 * one shared width, unchanged when Advanced opens.
 */

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import type * as HermesSdk from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { registerPluginLocales } from '@/i18n/plugin-i18n'
import { $imagenAvailable } from '@/plugins/hermes-bots/avatar-image'
import { CreateAgentDialog } from '@/plugins/hermes-bots/create-dialog'
import { AGENT_DIALOG_CLASS, CapabilitiesFrame } from '@/plugins/hermes-bots/dialog-parts'
import { EditProfileDialog } from '@/plugins/hermes-bots/edit-profile-dialog'
import { BOTS_LOCALES } from '@/plugins/hermes-bots/i18n'
import { translateBotsIn } from '@/plugins/hermes-bots/i18n-test-helper'
import type * as ProfileConfig from '@/plugins/hermes-bots/profile-config'

// The real advanced editor dials a bot socket and paints model pickers; this
// test is about the DIALOG's shell, so a marker keeps Advanced cheap and makes
// the open state unambiguous.
vi.mock('./profile-config', async importOriginal => ({
  ...(await importOriginal<typeof ProfileConfig>()),
  AdvancedProfileConfig: () => <div data-testid="advanced-config" />
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: {
      ...sdk.host,
      connections: vi.fn(async () => []),
      request: vi.fn(async () => ({ skills: [], toolsets: [], mcp_servers: [] }))
    }
  }
})

let dispose: (() => void) | undefined

function mount(children: React.ReactNode) {
  dispose = registerPluginLocales('hermes-bots', BOTS_LOCALES)

  return render(
    <I18nProvider configClient={null} initialLocale="zh">
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        {children}
      </QueryClientProvider>
    </I18nProvider>
  )
}

function dialogContent() {
  const content = window.document.querySelector<HTMLElement>('[data-slot="dialog-content"]')

  if (!content) {
    throw new Error('dialog content not rendered')
  }

  return content
}

function expectNoResizeAffordance(content: HTMLElement) {
  // The native grip is a CSS `resize` property; the old frame additionally
  // carried a `resize-y` class. Neither may survive.
  expect(content.style.resize).toBe('')
  expect(content.className).not.toMatch(/\bresize(-[xy])?\b/)
  expect(content.querySelector('[class*="resize-"]')).toBeNull()
  expect(content.querySelector('[style*="resize"]')).toBeNull()
}

function expectSharedWidth(content: HTMLElement) {
  expect(content.className).toContain(AGENT_DIALOG_CLASS)
  // Generous fixed width, capped by a 2rem viewport gutter on narrow screens.
  expect(AGENT_DIALOG_CLASS).toContain('48rem')
  expect(AGENT_DIALOG_CLASS).toContain('calc(100vw/var(--browser-ui-scale,1)-2rem)')
}

/** The footer closes the dialog body with a hairline and breathing room above its actions. */
function expectFooterSeparation() {
  const footer = window.document.querySelector<HTMLElement>('[data-slot="dialog-footer"]')

  expect(footer).toBeTruthy()
  expect(footer!.getAttribute('data-divider')).toBe('true')
  expect(footer!.className).toContain('border-t')
  expect(footer!.className).toContain('border-(--portal-stroke-divider,var(--ui-stroke-secondary))')
  expect(footer!.className).toContain('pt-4')
}

/** Advanced embeds the profile config in a token-radius card, never on the dialog edge. */
function expectAdvancedFrame() {
  const frame = window.document.querySelector<HTMLElement>('[data-slot="advanced-profile-frame"]')

  expect(frame).toBeTruthy()
  expect(frame!.className).toContain('p-[var(--portal-settings-card-pad,0.75rem)]')
  expect(frame!.className).toContain('rounded-[var(--portal-radius-card,0.375rem)]')
}

const editBot = { connectionId: 'local', name: 'fixture-bot' } as const

beforeAll(() => {
  Element.prototype.scrollIntoView = () => undefined
  $imagenAvailable.set(false)
})

afterEach(() => {
  cleanup()
  dispose?.()
})

describe('Edit Profile dialog sizing', () => {
  it('renders at the shared width with no drag/resize handle', () => {
    mount(<EditProfileDialog bot={editBot} onClose={() => undefined} open />)

    expectNoResizeAffordance(dialogContent())
    expectSharedWidth(dialogContent())
    expectFooterSeparation()
  })

  it('keeps the exact same width when Advanced expands', async () => {
    mount(<EditProfileDialog bot={editBot} onClose={() => undefined} open />)
    const zh = translateBotsIn('zh')
    const content = dialogContent()
    const widthBefore = content.className

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: zh('bot.advancedHint') }))
    })

    expect(screen.getByTestId('advanced-config')).toBeTruthy()
    expectAdvancedFrame()
    expect(dialogContent().className).toBe(widthBefore)
    expectSharedWidth(dialogContent())
    expectNoResizeAffordance(dialogContent())
  })
})

describe('New Agent dialog sizing', () => {
  it('renders at the shared width with no drag/resize handle', () => {
    mount(<CreateAgentDialog onClose={() => undefined} open roster={[{ connectionId: 'local', name: 'default' }]} />)

    expectNoResizeAffordance(dialogContent())
    expectSharedWidth(dialogContent())
    expectFooterSeparation()
  })

  it('keeps the exact same width when Advanced expands', async () => {
    mount(<CreateAgentDialog onClose={() => undefined} open roster={[{ connectionId: 'local', name: 'default' }]} />)
    const zh = translateBotsIn('zh')
    const content = dialogContent()
    const widthBefore = content.className

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: zh('bot.advanced') }))
    })

    expect(await screen.findByText(zh('editor.cloneFrom'))).toBeTruthy()
    expectAdvancedFrame()
    expect(dialogContent().className).toBe(widthBefore)
    expectSharedWidth(dialogContent())
    expectNoResizeAffordance(dialogContent())
  })
})

describe('embedded Capabilities frame', () => {
  it('scrolls at a fixed height instead of offering a resize grip', () => {
    render(
      <CapabilitiesFrame>
        <div>capabilities</div>
      </CapabilitiesFrame>
    )

    const frame = screen.getByText('capabilities').parentElement

    expect(frame).toBeTruthy()
    expect(frame!.getAttribute('data-slot')).toBe('capabilities-frame')
    expect(frame!.className).toContain('capabilities-frame')
    expect(frame!.className).toContain('rounded-[var(--portal-radius-card,0.375rem)]')
    expect(frame!.className).not.toMatch(/\bresize(-[xy])?\b/)
    expect(frame!.style.resize).toBe('')
    // jsdom drops `min()` values from the CSSOM; the raw attribute still shows
    // the fixed min-height, and the absence of `resize` is the real contract.
    expect(frame!.getAttribute('style')).toContain('min-height: 360px')
  })

  it('restores the Portal page inset inside the dialog frame', () => {
    // The PageCard primitive bleeds --portal-settings-inset and pads it back;
    // without the page text edge that cancels on the frame border. The rule is
    // scoped to the dialog frame class, so the standalone page is untouched.
    const css = readFileSync(resolve(process.cwd(), 'src/app/capabilities/ui/page.css'), 'utf8')
    const rule = /:root\[data-shell='portal'\] \.capabilities-frame \{([^}]*)\}/.exec(css)?.[1] ?? ''

    expect(rule).toContain('padding-block: var(--portal-settings-card-pad, 1rem)')
    expect(rule).toContain('padding-inline: var(--page-content-inset, 1.5rem)')
  })

  it('gives the frame the one scroller and unclips the embedded page shell', () => {
    const css = readFileSync(resolve(process.cwd(), 'src/app/capabilities/ui/page.css'), 'utf8')

    // The dialog frame scrolls; the shell inside must grow to its content or it
    // clips the card's 24px bleed.
    expect(css).toMatch(
      /:root\[data-shell='portal'\] \.capabilities-frame > section \{[^}]*height: auto;[^}]*overflow: visible;/s
    )
    expect(css).toMatch(
      /:root\[data-shell='portal'\] \.capabilities-frame \.page-search-body \{[^}]*flex: none;[^}]*overflow: visible;/s
    )
    // ClassicPageHeader's window-titlebar and page-gutter padding would double the
    // frame inset and knock the tab strip off the section text edge.
    expect(css).toMatch(
      /:root\[data-shell='portal'\] \.capabilities-frame > section > \.shrink-0 > div \{[^}]*padding-inline: 0;[^}]*padding-top: 0/s
    )
  })

  it('lets a divided dialog footer keep its 1rem above the actions', () => {
    const css = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-floating.css'), 'utf8')

    expect(css).toMatch(
      /:root\[data-shell='portal'\] \[data-slot='dialog-footer'\]\[data-divider\] \{\s*padding-top: var\(--portal-settings-card-pad\);/s
    )
  })
})
