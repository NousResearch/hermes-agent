import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { recordRecentPage } from '@/store/browser-recents'
import { $shellChoice } from '@/store/shell-variant'

import { PreviewBrowserBar } from './preview-browser-bar'
import { PreviewPane } from './preview-pane'
import { PreviewStartPage } from './preview-start-page'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

const props = {
  canGoBack: false,
  canGoForward: false,
  consoleOpen: false,
  devToolsOpen: false,
  loading: false,
  onBack: vi.fn(),
  onForward: vi.fn(),
  onNavigate: vi.fn(),
  onReload: vi.fn(),
  onStop: vi.fn(),
  onToggleConsole: vi.fn(),
  onToggleDevTools: vi.fn(),
  url: 'https://example.com'
}

const field = () => screen.getByRole<HTMLInputElement>('textbox', { name: 'Address' })
const options = () => screen.queryAllByRole('option').map(row => row.textContent)

function type(value: string) {
  fireEvent.focus(field())
  fireEvent.change(field(), { target: { value } })
}

beforeEach(() => {
  localStorage.clear()
  $shellChoice.set(true)
  recordRecentPage('default', 'https://garden.test/plan', 'Garden plan')
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $shellChoice.set(null)
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it('gives a page key to the page: what was typed stays, an address nobody touched follows the page', () => {
  const onPageKey = vi.fn((key: KeyboardEvent) => key.key === 'F5')
  const { rerender } = render(<PreviewBrowserBar {...props} onPageKey={onPageKey} />)

  fireEvent.focus(field())
  expect(fireEvent.keyDown(field(), { key: 'F5' })).toBe(false)
  rerender(<PreviewBrowserBar {...props} onPageKey={onPageKey} url="https://example.com/before" />)
  expect(field().value).toBe('https://example.com/before')

  type('half typed')
  fireEvent.keyDown(field(), { key: 'F5' })
  expect(field().value).toBe('half typed')
  expect(fireEvent.keyDown(field(), { key: 'x' })).toBe(true)

  fireEvent.blur(field())
  expect(field().value).toBe('https://example.com/before')
})

describe('address field suggestions', () => {
  it('opens what was typed on Enter, and a visited page only once it was chosen', () => {
    render(<PreviewBrowserBar {...props} />)

    type('garden')
    expect(options()).toEqual(['Search the web for “garden”', 'Garden plangarden.test/plan'])
    fireEvent.keyDown(field(), { key: 'Enter' })
    expect(props.onNavigate).toHaveBeenLastCalledWith('https://duckduckgo.com/?q=garden')

    type('garden')
    fireEvent.mouseMove(screen.getAllByRole('option')[1])
    fireEvent.keyDown(field(), { key: 'ArrowDown' })
    fireEvent.keyDown(field(), { key: 'Enter', keyCode: 229 })
    expect(props.onNavigate).toHaveBeenCalledTimes(1)
    fireEvent.keyDown(field(), { key: 'Enter' })
    expect(props.onNavigate).toHaveBeenLastCalledWith('https://garden.test/plan')

    type('plan')
    fireEvent.click(screen.getAllByRole('option')[1])
    expect(props.onNavigate).toHaveBeenCalledTimes(3)
  })

  it('closes the list on the first Escape and gives the address back on the second', () => {
    render(<PreviewBrowserBar {...props} />)
    type('garden')

    fireEvent.keyDown(field(), { key: 'Escape' })
    expect([options(), field().value]).toEqual([[], 'garden'])

    fireEvent.keyDown(field(), { key: 'Escape' })
    expect(field().value).toBe('https://example.com')
  })

  it('opens a search in a browser tab where the page is only a frame', () => {
    const openExternal = vi.fn()
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { openExternal }
    render(<PreviewBrowserBar {...props} nativeControls={false} />)
    type('best pizza near me')
    fireEvent.keyDown(field(), { key: 'Enter' })

    expect(openExternal).toHaveBeenCalledWith('https://duckduckgo.com/?q=best%20pizza%20near%20me')
    expect(props.onNavigate).not.toHaveBeenCalled()
    expect(field().value).toBe('https://example.com')
  })
})

describe('stopping a load', () => {
  it('turns Reload into Stop while loading and gives back the address of the page still there', () => {
    const view = render(<PreviewBrowserBar {...props} />)
    type('example.org')
    fireEvent.keyDown(field(), { key: 'Enter' })
    view.rerender(<PreviewBrowserBar {...props} loading />)
    expect(field().value).toBe('https://example.org')

    fireEvent.click(screen.getByRole('button', { name: 'Stop loading' }))
    expect(props.onStop).toHaveBeenCalledOnce()
    expect(field().value).toBe('https://example.com')

    view.rerender(<PreviewBrowserBar {...props} />)
    expect(screen.getByRole('button', { name: 'Reload page' })).toBeTruthy()
  })

  it('shows the page there once a load ends on the address it already had', () => {
    const view = render(<PreviewBrowserBar {...props} url="http://127.0.0.1:39177/notes" />)
    type('localhost:3000/notes')
    fireEvent.keyDown(field(), { key: 'Enter' })
    view.rerender(<PreviewBrowserBar {...props} loading url="http://127.0.0.1:39177/notes" />)
    expect(field().value).toBe('http://localhost:3000/notes')

    view.rerender(<PreviewBrowserBar {...props} url="http://127.0.0.1:39177/notes" />)
    expect(field().value).toBe('http://127.0.0.1:39177/notes')
  })

  it('keeps the address of a load that failed, to be corrected', () => {
    const view = render(<PreviewBrowserBar {...props} />)
    type('nas.local:8080/notes')
    fireEvent.keyDown(field(), { key: 'Enter' })
    view.rerender(<PreviewBrowserBar {...props} loading />)
    view.rerender(<PreviewBrowserBar {...props} loadFailed />)

    expect(field().value).toBe('http://nas.local:8080/notes')
  })

  it('ends the progress of a page that is not attached yet', () => {
    const url = 'https://example.com/one'
    const view = render(<PreviewPane tabId="early-stop" target={{ kind: 'url', label: 'Preview', source: url, url }} />)
    Object.assign(view.container.querySelector('webview')!, {
      stop: () => {
        throw new Error('The WebView must be attached to the DOM')
      }
    })

    fireEvent.click(screen.getByRole('button', { name: 'Stop loading' }))
    expect(screen.getByRole('button', { name: 'Reload page' })).toBeTruthy()
  })

  it('stops on Escape in the field only when nothing was typed', () => {
    render(<PreviewBrowserBar {...props} loading />)
    type('example.org')
    fireEvent.keyDown(field(), { key: 'Escape' })
    expect(props.onStop).not.toHaveBeenCalled()

    fireEvent.focus(field())
    fireEvent.keyDown(field(), { key: 'Escape' })
    expect(props.onStop).toHaveBeenCalledOnce()
  })
})

describe('empty page', () => {
  it('lists visited pages, opens one, and removes one or all', () => {
    const onOpen = vi.fn()
    act(() => void recordRecentPage('default', 'https://b.test/', 'Bread'))
    act(() => void recordRecentPage('default', 'https://c.test/', 'Cake'))
    render(<PreviewStartPage onOpen={onOpen} owner="default" />)

    fireEvent.click(screen.getByText('Garden plan'))
    expect(onOpen).toHaveBeenCalledWith('https://garden.test/plan')

    fireEvent.click(screen.getByRole('button', { name: 'Remove Bread' }))
    expect(screen.queryByText('Bread')).toBeNull()
    expect(screen.getByText('Cake')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Clear all' }))
    expect(screen.queryByText('Cake')).toBeNull()
    expect(screen.getByText(/Type an address above/)).toBeTruthy()
  })
})
