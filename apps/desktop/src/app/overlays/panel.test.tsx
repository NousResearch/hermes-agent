import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $shellChoice } from '@/store/shell-variant'

import { Panel, PanelBlock, PanelHeader, PanelListRow, PanelRowMenu } from './panel'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  $shellChoice.set(null)
})

beforeAll(() => {
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.releasePointerCapture ??= () => undefined
  Element.prototype.setPointerCapture ??= () => undefined
  HTMLElement.prototype.scrollIntoView ??= () => undefined
})

describe('PanelRowMenu', () => {
  it('opens its actions menu from the kebab without a tooltip', async () => {
    const onSelect = vi.fn()

    render(<PanelRowMenu items={[{ label: 'Rename', onSelect }]} />)

    const trigger = screen.getByRole('button', { name: 'Actions' })

    expect(trigger.closest('[data-slot="tooltip-trigger"]')).toBeNull()

    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Rename' }))

    expect(onSelect).toHaveBeenCalledOnce()
  })
})

it('uses a default Portal page heading and preserves row selection when returning to classic', () => {
  $shellChoice.set(null)
  const select = vi.fn()
  render(
    <Panel onClose={vi.fn()}>
      <PanelHeader title={en.cron.title} />
      <PanelListRow active onSelect={select} title="Status report" />
    </Panel>
  )
  expect(screen.getByRole('heading', { level: 1 })).toBeTruthy()
  const row = screen.getByRole('button', { name: 'Status report' })
  expect(row.getAttribute('aria-current')).toBe('true')
  fireEvent.click(row)
  expect(select).toHaveBeenCalledOnce()

  act(() => $shellChoice.set(false))
  expect(screen.getByRole('heading', { level: 2 })).toBeTruthy()
  expect(screen.queryByRole('heading', { level: 1 })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Status report' }))
  expect(select).toHaveBeenCalledTimes(2)
})

it('keeps the default Portal heading for an empty page without changing classic empty states', () => {
  $shellChoice.set(false)
  const { rerender } = render(<PanelHeader hideInClassic title="Agents" />)
  expect(screen.queryByRole('heading')).toBeNull()
  act(() => $shellChoice.set(null))
  expect(screen.getByRole('heading', { level: 1, name: 'Agents' })).toBeTruthy()
  rerender(<PanelHeader hideInClassic={false} title="Agents" />)
  expect(screen.getAllByRole('heading')).toHaveLength(1)
})

it("sets the classic heading in main's metrics (14px, default leading) so nothing below it shifts", () => {
  $shellChoice.set(false)
  render(<PanelHeader subtitle="2 profiles" title="Profiles" />)

  const heading = screen.getByRole('heading', { level: 2, name: 'Profiles' })

  expect(heading.className.split(' ').sort()).toEqual(['font-semibold', 'text-foreground', 'text-sm'])
})

// Classic's overlay card rides its controls up under the floating titlebar drag
// band. Those controls are static (the lists below scroll), so they carve the
// band out explicitly; the band itself is only chrome.
it('carves its titlebar-row actions out of the overlay drag band', () => {
  $shellChoice.set(false)
  render(<PanelHeader actions={<button type="button">Refresh</button>} title="Reports" />)

  const actions = screen.getByRole('button', { name: 'Refresh' }).parentElement!

  expect(actions.className).toContain('[-webkit-app-region:no-drag]')
})

// jsdom's ResizeObserver is absent and scrollHeight stays 0, so the collapse
// hook never sees overflow on its own. This single observer reads the height a
// test sets; the hook's shared observer instance outlives a test, so the class
// cannot capture the height at construction.
let blockScrollHeight = 0

class PanelBlockResizeObserver {
  constructor(private readonly handler: ResizeObserverCallback) {}

  observe(target: Element) {
    Object.defineProperty(target, 'scrollHeight', { configurable: true, value: blockScrollHeight })
    Object.defineProperty(target, 'clientHeight', { configurable: true, value: 192 })
    this.handler([{ target } as ResizeObserverEntry], this as unknown as ResizeObserver)
  }

  unobserve() {}
  disconnect() {}
}

describe('PanelBlock (HADESK-575)', () => {
  it('renders a short prompt whole with no toggle', () => {
    blockScrollHeight = 80
    vi.stubGlobal('ResizeObserver', PanelBlockResizeObserver)

    render(<PanelBlock>Prepare a status report</PanelBlock>)

    expect(screen.queryByRole('button', { name: en.common.expand })).toBeNull()
  })

  it('expands a long cron prompt to its natural height instead of keeping an inner scroll box', () => {
    blockScrollHeight = 480
    vi.stubGlobal('ResizeObserver', PanelBlockResizeObserver)

    const { container } = render(<PanelBlock>{'step\n'.repeat(40)}</PanelBlock>)
    const block = container.querySelector('.panel-block')!
    expect(block.className).toContain('max-h-48')

    const expand = screen.getByRole('button', { name: en.common.expand })
    expect(expand.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(expand)

    const collapse = screen.getByRole('button', { name: en.common.collapse })
    expect(collapse.getAttribute('aria-expanded')).toBe('true')
    expect(block.className).toContain('max-h-none')
    expect(block.className).toContain('overflow-x-auto')
    expect(block.className).not.toContain('overflow-visible')
    expect(block.className).not.toContain('max-h-48')

    fireEvent.click(collapse)
    expect(screen.getByRole('button', { name: en.common.expand }).getAttribute('aria-expanded')).toBe('false')
    expect(block.className).toContain('max-h-48')
  })

  it('reopens collapsed when the selected prompt changes', () => {
    blockScrollHeight = 480
    vi.stubGlobal('ResizeObserver', PanelBlockResizeObserver)

    const { container, rerender } = render(<PanelBlock>{'long step\n'.repeat(40)}</PanelBlock>)
    fireEvent.click(screen.getByRole('button', { name: en.common.expand }))
    expect(screen.getByRole('button', { name: en.common.collapse }).getAttribute('aria-expanded')).toBe('true')
    const block = container.querySelector('.panel-block')!

    Object.defineProperty(block, 'scrollHeight', { configurable: true, value: 80 })
    rerender(<PanelBlock>Short job prompt</PanelBlock>)

    expect(screen.queryByRole('button')).toBeNull()
    expect(block.className).toContain('max-h-48')
  })

  it('re-measures when a prompt at the collapse boundary grows', () => {
    blockScrollHeight = 192
    vi.stubGlobal('ResizeObserver', PanelBlockResizeObserver)

    const { container, rerender } = render(<PanelBlock>{'fits\n'.repeat(12)}</PanelBlock>)
    expect(screen.queryByRole('button', { name: en.common.expand })).toBeNull()
    const block = container.querySelector('.panel-block')!

    Object.defineProperty(block, 'scrollHeight', { configurable: true, value: 480 })
    rerender(<PanelBlock>{'new step\n'.repeat(40)}</PanelBlock>)

    expect(screen.getByRole('button', { name: en.common.expand })).toBeTruthy()
  })
})
