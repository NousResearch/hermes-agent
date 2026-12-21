import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { en } from '@/i18n/en'
import { isTopEscapeLayer } from '@/lib/escape-layers'
import { __resetGithubPrPreviewCache } from '@/lib/github-pr-links'
import { __resetLinearIssuePreviewCache, type LinearIssuePreview } from '@/lib/linear-issue-links'
import { $findInPage } from '@/store/find-in-page'
import { wipeSessionListsForGatewaySwitch } from '@/store/gateway-switch'

import { closeGithubPrCard, PR_CARD_OPEN_DELAY_MS } from './github-pr-link'
import {
  closeLinearIssueCard,
  LINEAR_CARD_HIDE_GRACE_MS,
  LINEAR_CARD_OPEN_DELAY_MS,
  LinearIssueCardBody
} from './linear-issue-link'
import { MarkdownTextContent } from './markdown-text'

const URL_455 = 'https://linear.app/hermes/issue/HADESK-455/linear-issue-link-previews'
const PR_URL = 'https://github.com/NousResearch/hermes-agent/pull/164443'

const STATES: Record<string, [LinearIssuePreview['stateType'], string]> = {
  'HADESK-1': ['backlog', 'Backlog'],
  'HADESK-2': ['unstarted', 'Todo'],
  'HADESK-3': ['completed', 'Done'],
  'HADESK-4': ['canceled', 'Canceled'],
  'HADESK-5': ['triage', 'Triage'],
  'HADESK-455': ['started', 'In Progress']
}

function preview(identifier: string, extra: Partial<LinearIssuePreview> = {}): LinearIssuePreview {
  const [stateType, stateName] = STATES[identifier] ?? ['unstarted', 'Todo']

  return {
    assignee: 'Mark',
    bodyExcerpt: 'Shorten Linear issue links in chat and show a hover card…',
    identifier,
    labels: [
      { color: '#5e6ad2', name: 'desktop' },
      { color: 'red; background: url(x)', name: 'ux' },
      { color: '#000000', name: 'third' }
    ],
    priority: 1,
    priorityLabel: 'Urgent',
    projectName: 'Desktop polish',
    stateColor: '#f2c94c',
    stateName,
    stateType,
    teamKey: 'HADESK',
    teamName: 'Hermes Desktop',
    title: `${identifier} title`,
    updatedAt: '2026-12-05T08:00:44Z',
    url: `https://linear.app/hermes/issue/${identifier}`,
    workspace: 'hermes',
    ...extra
  }
}

let api: Mock

function defaultAnswer(path: string): unknown {
  const params = new URLSearchParams(path.split('?')[1])

  if (path.startsWith('/api/git/github-pr')) {
    return {
      additions: 1,
      author: 'a',
      baseRef: 'main',
      bodyExcerpt: '',
      changedFiles: 1,
      deletions: 1,
      draft: false,
      headRef: 'feat',
      isPrivate: false,
      merged: true,
      number: Number(params.get('number')),
      owner: 'NousResearch',
      repo: 'hermes-agent',
      state: 'merged',
      title: 'PR title',
      updatedAt: '2026-12-05T08:00:44Z',
      url: PR_URL
    }
  }

  return preview(params.get('identifier')!)
}

function installApi(handler: (path: string) => unknown = defaultAnswer) {
  api = vi.fn(async ({ path }: { path: string }) => handler(path))
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api, openExternal: vi.fn().mockResolvedValue(undefined) },
    writable: true
  })
}

// The query layer batches its notifications on a zero-delay timer: let a few macrotasks run.
async function settle() {
  await act(async () => {
    for (let i = 0; i < 3; i++) {
      await new Promise(resolve => setTimeout(resolve, 0))
    }
  })
}

async function flush() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

function linkFor(href: string): HTMLElement {
  const anchor = screen.getAllByRole('link').find(link => link.getAttribute('href') === href)!

  return anchor.closest('[data-slot]') as HTMLElement
}

// jsdom has no layout, so the setup's observer never reports an element: stand in for the browser
// with every observed link on screen at once.
const realIntersectionObserver = globalThis.IntersectionObserver

class OnScreenObserver {
  readonly root = null
  readonly rootMargin = '0px'
  readonly thresholds = [0]

  constructor(readonly callback: IntersectionObserverCallback) {}

  observe(target: Element) {
    this.callback([{ isIntersecting: true, target } as IntersectionObserverEntry], this as never)
  }

  unobserve() {}

  disconnect() {}

  takeRecords(): IntersectionObserverEntry[] {
    return []
  }
}

beforeEach(() => {
  globalThis.IntersectionObserver = OnScreenObserver as unknown as typeof IntersectionObserver
  __resetLinearIssuePreviewCache()
  __resetGithubPrPreviewCache()
  installApi()
})

afterEach(() => {
  closeLinearIssueCard()
  closeGithubPrCard()
  cleanup()
  vi.useRealTimers()
  globalThis.IntersectionObserver = realIntersectionObserver
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: undefined, writable: true })
})

describe('Linear issue inline links', () => {
  it('shortens a bare issue URL to its identifier and names the live state on the glyph only', async () => {
    render(<MarkdownTextContent isRunning={false} text={`Tracking in ${URL_455} for now.`} />)

    const anchor = (await screen.findByRole('link')) as HTMLAnchorElement
    expect(anchor.getAttribute('href')).toBe(URL_455)
    expect(anchor.textContent).toBe('HADESK-455')

    const glyph = await screen.findByRole('img', { name: 'In Progress' })
    expect(anchor.contains(glyph)).toBe(true)
    expect(screen.queryByText('In Progress')).toBeNull()

    const link = anchor.closest('[data-slot="linear-issue-link"]')!
    expect(link.textContent).toBe('HADESK-455')
    expect(link.getAttribute('data-linear-state')).toBe('started')
    expect(link.getAttribute('data-shortened')).toBe('true')
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0].path).toBe('/api/linear/issue?identifier=HADESK-455&workspace=hermes')
  })

  it.each([
    ['HADESK-1', 'Backlog'],
    ['HADESK-2', 'Todo'],
    ['HADESK-3', 'Done'],
    ['HADESK-4', 'Canceled'],
    ['HADESK-5', 'Triage']
  ])('marks %s as %s on its glyph', async (identifier, label) => {
    render(<MarkdownTextContent isRunning={false} text={`See https://linear.app/hermes/issue/${identifier}`} />)

    expect(await screen.findByRole('img', { name: label })).toBeTruthy()
    expect(screen.queryByText(label)).toBeNull()
    expect(screen.getByRole('link').textContent).toBe(identifier)
  })

  it('falls back to the localized state-type name when the issue state has no name', async () => {
    installApi(() => preview('HADESK-455', { stateName: '' }))
    render(<MarkdownTextContent isRunning={false} text={`See ${URL_455}`} />)

    expect(await screen.findByRole('img', { name: en.linearIssueLink.stateStarted })).toBeTruthy()
  })

  it('keeps authored labels verbatim and shortens a label that only restates the identifier', async () => {
    render(
      <MarkdownTextContent
        isRunning={false}
        text={`[the link preview ticket](${URL_455}) and [hadesk-455](${URL_455}) and [comment on HADESK-455](${URL_455}#comment-3f2a)`}
      />
    )

    const links = (await screen.findAllByRole('link')) as HTMLAnchorElement[]
    expect(links.map(link => link.textContent)).toEqual([
      'the link preview ticket',
      'HADESK-455',
      'comment on HADESK-455'
    ])
    expect(links[2].getAttribute('href')).toBe(`${URL_455}#comment-3f2a`)
    await settle()
    expect(api).toHaveBeenCalledTimes(1)
    expect(screen.getAllByRole('img', { name: 'In Progress' })).toHaveLength(3)
  })

  it('stays a plain prose link with a quiet glyph when Linear is unavailable', async () => {
    installApi(() => {
      throw new Error('404 Not Found')
    })
    render(<MarkdownTextContent isRunning={false} text={`See ${URL_455}`} />)

    const anchor = (await screen.findByRole('link')) as HTMLAnchorElement
    await settle()
    expect(anchor.textContent).toBe('HADESK-455')
    const link = anchor.closest('[data-slot="linear-issue-link"]')!
    expect(link.hasAttribute('data-linear-state')).toBe(false)
    expect(screen.queryByRole('img')).toBeNull()
    expect(anchor.querySelector('svg')?.getAttribute('aria-hidden')).toBe('true')
    expect(anchor.getAttribute('title')).toBe(URL_455)

    fireEvent.click(anchor, { ctrlKey: true, metaKey: true })
    expect(window.hermesDesktop?.openExternal).toHaveBeenCalledWith(URL_455)
  })

  it('leaves non-issue Linear links alone', async () => {
    render(<MarkdownTextContent isRunning={false} text="See https://linear.app/hermes/project/desktop-polish" />)

    const anchor = await screen.findByRole('link')
    expect(anchor.closest('[data-slot="linear-issue-link"]')).toBeNull()
    expect(api).not.toHaveBeenCalled()
  })

  it('keeps only the shortened identifier on one line; an authored label wraps as prose', async () => {
    render(
      <MarkdownTextContent isRunning={false} text={`Short: ${URL_455}. Long: [the link preview ticket](${URL_455}).`} />
    )

    const [short, long] = (await screen.findAllByRole('link')) as HTMLAnchorElement[]
    expect(getComputedStyle(short).whiteSpace).toBe('nowrap')
    expect(getComputedStyle(long).whiteSpace).not.toBe('nowrap')
    expect(getComputedStyle(long.closest('[data-slot="linear-issue-link"]')!).whiteSpace).toBe('normal')
  })
})

describe('Linear issue hover card', () => {
  async function renderReady(text = `Tracking in ${URL_455} for now.`) {
    render(<MarkdownTextContent isRunning={false} text={text} />)
    await screen.findByRole('img', { name: 'In Progress' })
    vi.useFakeTimers()

    return linkFor(URL_455)
  }

  it('opens after the hover delay, survives the move into the card, and hides after the grace', async () => {
    const link = await renderReady()

    fireEvent.mouseEnter(link)
    act(() => {
      vi.advanceTimersByTime(LINEAR_CARD_OPEN_DELAY_MS - 20)
    })
    expect(screen.queryByRole('tooltip')).toBeNull()
    act(() => {
      vi.advanceTimersByTime(40)
    })

    const card = screen.getByRole('tooltip')
    expect(card.getAttribute('data-slot')).toBe('linear-issue-card')
    expect(card.getAttribute('data-linear-state')).toBe('started')
    expect(card.firstElementChild?.className).toBe('linear-issue-card-band')
    expect(card.querySelector('.linear-issue-card-state')?.textContent).toBe('In Progress')
    expect(card.querySelector('.linear-issue-card-identifier')?.textContent).toBe('HADESK-455')
    expect(card.querySelector('.linear-issue-card-context')?.textContent).toBe('Desktop polish')
    expect(card.querySelector('.linear-issue-card-title')?.textContent).toBe('HADESK-455 title')
    expect(card.textContent).toContain('Shorten Linear issue links')
    expect(card.querySelector('dl')).toBeNull()
    expect(screen.getByRole('link').getAttribute('aria-describedby')).toBe(card.id)

    fireEvent.mouseLeave(link)
    fireEvent.mouseEnter(card)
    act(() => {
      vi.advanceTimersByTime(LINEAR_CARD_HIDE_GRACE_MS * 2)
    })
    expect(screen.getByRole('tooltip')).toBeTruthy()

    fireEvent.mouseLeave(card)
    act(() => {
      vi.advanceTimersByTime(LINEAR_CARD_HIDE_GRACE_MS + 10)
    })
    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('never opens when the pointer leaves before the delay', async () => {
    const link = await renderReady()

    fireEvent.mouseEnter(link)
    act(() => {
      vi.advanceTimersByTime(LINEAR_CARD_OPEN_DELAY_MS / 2)
    })
    fireEvent.mouseLeave(link)
    act(() => {
      vi.advanceTimersByTime(LINEAR_CARD_OPEN_DELAY_MS * 2)
    })
    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('opens on keyboard focus and Escape closes it as the top layer', async () => {
    const link = await renderReady()
    const anchor = screen.getByRole('link')
    const matches = vi.spyOn(anchor, 'matches').mockImplementation(selector => selector === ':focus-visible')

    act(() => anchor.focus())
    expect(screen.getByRole('tooltip')).toBeTruthy()
    expect(isTopEscapeLayer(40)).toBe(false)

    const composerEscape = vi.fn()
    window.addEventListener('keydown', composerEscape)
    fireEvent.keyDown(link, { key: 'Escape' })
    window.removeEventListener('keydown', composerEscape)

    expect(screen.queryByRole('tooltip')).toBeNull()
    expect(composerEscape).not.toHaveBeenCalled()
    expect(isTopEscapeLayer(40)).toBe(true)
    matches.mockRestore()
  })

  it('Escape yields to an open Find in Page bar', async () => {
    const link = await renderReady()
    const anchor = screen.getByRole('link')
    const matches = vi.spyOn(anchor, 'matches').mockImplementation(selector => selector === ':focus-visible')

    act(() => anchor.focus())
    $findInPage.set({ ...$findInPage.get(), active: true })

    try {
      fireEvent.keyDown(link, { key: 'Escape' })
      expect(screen.getByRole('tooltip')).toBeTruthy()
    } finally {
      $findInPage.set({ ...$findInPage.get(), active: false })
      matches.mockRestore()
    }
  })

  it('shows one hover card at a time across Linear and GitHub PR links', async () => {
    await renderReady(`See ${URL_455} and ${PR_URL}.`)
    await flush()
    const anchor = screen.getAllByRole('link').find(link => link.getAttribute('href') === URL_455)!
    const matches = vi.spyOn(anchor, 'matches').mockImplementation(selector => selector === ':focus-visible')
    const slots = () => screen.queryAllByRole('tooltip').map(card => card.getAttribute('data-slot'))

    // Keyboard focus holds the Linear card open…
    act(() => anchor.focus())
    expect(slots()).toEqual(['linear-issue-card'])

    // …until a PR card opens under the pointer: it takes over.
    fireEvent.mouseEnter(linkFor(PR_URL))
    act(() => {
      vi.advanceTimersByTime(PR_CARD_OPEN_DELAY_MS + 1)
    })
    expect(slots()).toEqual(['github-pr-card'])

    // And back: re-focusing the Linear link opens its card at once and closes the PR card.
    act(() => anchor.blur())
    act(() => anchor.focus())
    expect(slots()).toEqual(['linear-issue-card'])
    matches.mockRestore()
  })

  it('a PR card drops a Linear request still loading, so the late preview never opens beside it', async () => {
    let resolveLinear: (value: LinearIssuePreview) => void = () => {}
    installApi(path =>
      path.startsWith('/api/git/github-pr')
        ? defaultAnswer(path)
        : new Promise<LinearIssuePreview>(resolve => {
            resolveLinear = resolve
          })
    )
    render(<MarkdownTextContent isRunning={false} text={`See ${URL_455} and ${PR_URL}.`} />)
    await settle()
    vi.useFakeTimers()
    const anchor = screen.getAllByRole('link').find(link => link.getAttribute('href') === URL_455)!
    const matches = vi.spyOn(anchor, 'matches').mockImplementation(selector => selector === ':focus-visible')
    const slots = () => screen.queryAllByRole('tooltip').map(card => card.getAttribute('data-slot'))

    // Keyboard focus asks for the Linear card while its preview is still loading…
    act(() => anchor.focus())
    expect(slots()).toEqual([])

    // …then a ready PR card opens under the pointer…
    fireEvent.mouseEnter(linkFor(PR_URL))
    act(() => {
      vi.advanceTimersByTime(PR_CARD_OPEN_DELAY_MS + 1)
    })
    expect(slots()).toEqual(['github-pr-card'])

    // …and the Linear preview arriving afterwards stays a glyph, not a second card.
    await act(async () => {
      resolveLinear(preview('HADESK-455'))
      await vi.advanceTimersByTimeAsync(0)
    })
    await flush()
    expect(screen.getByRole('img', { name: 'In Progress' })).toBeTruthy()
    expect(slots()).toEqual(['github-pr-card'])
    matches.mockRestore()
  })

  it('a PR card cancels a Linear card still waiting out its open delay', async () => {
    await renderReady(`See ${URL_455} and ${PR_URL}.`)
    await flush()
    const prAnchor = screen.getAllByRole('link').find(link => link.getAttribute('href') === PR_URL)!
    const matches = vi.spyOn(prAnchor, 'matches').mockImplementation(selector => selector === ':focus-visible')
    const slots = () => screen.queryAllByRole('tooltip').map(card => card.getAttribute('data-slot'))

    // The pointer rests on the Linear link, arming its open delay…
    fireEvent.mouseEnter(linkFor(URL_455))
    act(() => {
      vi.advanceTimersByTime(LINEAR_CARD_OPEN_DELAY_MS / 2)
    })
    expect(slots()).toEqual([])

    // …keyboard focus opens the PR card at once…
    act(() => prAnchor.focus())
    expect(slots()).toEqual(['github-pr-card'])

    // …and the Linear delay elapsing no longer opens a card over it.
    act(() => {
      vi.advanceTimersByTime(LINEAR_CARD_OPEN_DELAY_MS * 2)
    })
    expect(slots()).toEqual(['github-pr-card'])
    matches.mockRestore()
  })

  it('refreshes an expired preview when hovered, so an issue that closed changes its glyph', async () => {
    let stateType: LinearIssuePreview['stateType'] = 'started'
    installApi(() => preview('HADESK-455', { stateName: '', stateType }))
    vi.useFakeTimers()
    render(<MarkdownTextContent isRunning={false} text={`See ${URL_455}.`} />)
    await flush()
    expect(screen.getByRole('img', { name: 'In Progress' })).toBeTruthy()

    stateType = 'completed'
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5 * 60_000 + 10)
    })
    expect(api).toHaveBeenCalledTimes(1)

    fireEvent.mouseEnter(linkFor(`${URL_455}`))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(LINEAR_CARD_OPEN_DELAY_MS + 20)
    })
    await flush()
    expect(screen.getByRole('img', { name: 'Done' })).toBeTruthy()
    expect(api).toHaveBeenCalledTimes(2)
  })

  it('asks nothing in the background while a link sits idle', async () => {
    vi.useFakeTimers()
    render(<MarkdownTextContent isRunning={false} text={`See ${URL_455}.`} />)
    await flush()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2 * 60 * 60_000)
      window.dispatchEvent(new Event('focus'))
      window.dispatchEvent(new Event('online'))
      await vi.advanceTimersByTimeAsync(60_000)
    })
    expect(api).toHaveBeenCalledTimes(1)
  })
})

describe('LinearIssueCardBody', () => {
  const copy = en.linearIssueLink
  const now = Date.parse('2026-12-07T08:00:44Z')

  it('leads the footer with priority and up to two labels, then assignee and age', () => {
    const { container } = render(<LinearIssueCardBody copy={copy} data={preview('HADESK-455')} now={now} />)

    expect(screen.getByRole('img', { name: 'Priority' })).toBeTruthy()
    expect(container.querySelector('.linear-issue-card-priority')?.textContent).toBe('Urgent')
    expect(container.querySelector('.linear-issue-card-priority')?.getAttribute('data-priority')).toBe('1')

    const labels = screen.getByRole('group', { name: 'Labels' })
    expect([...labels.querySelectorAll('.linear-issue-card-label-name')].map(el => el.textContent)).toEqual([
      'desktop',
      'ux'
    ])
    // Only a plain hex colour reaches the style; anything else is a neutral pill.
    const dots = labels.querySelectorAll<HTMLElement>('.linear-issue-card-label-dot')
    expect(dots).toHaveLength(1)
    expect(dots[0].style.getPropertyValue('--linear-label-dot')).toBe('#5e6ad2')

    expect(screen.getByRole('img', { name: 'Assignee' })).toBeTruthy()
    expect(container.querySelector('.linear-issue-card-assignee')?.textContent).toBe('Mark')
    expect(container.querySelector('.linear-issue-card-age')?.textContent).toBe('2 days ago')
    // The workspace is in the link itself; the footer gives the assignee the room instead.
    expect(container.querySelector('.linear-issue-card-workspace')).toBeNull()
  })

  it('omits the priority row without a priority or labels, and names the workspace in the header', () => {
    const data = preview('HADESK-455', { assignee: '', labels: [], priority: 0, projectName: '', teamName: '' })
    const { container } = render(<LinearIssueCardBody copy={copy} data={data} now={now} />)

    expect(screen.queryByRole('img', { name: 'Priority' })).toBeNull()
    expect(screen.queryByRole('group', { name: 'Labels' })).toBeNull()
    expect(screen.queryByRole('img', { name: 'Assignee' })).toBeNull()
    expect(container.querySelector('.linear-issue-card-context')?.textContent).toBe('hermes')
    expect(container.querySelector('.linear-issue-card-workspace')).toBeNull()
    expect(container.querySelectorAll('.linear-issue-card-row')).toHaveLength(1)
  })

  it.each([
    [2, 'High'],
    [3, 'Medium'],
    [4, 'Low']
  ])('names priority %i as %s', (priority, label) => {
    const { container } = render(<LinearIssueCardBody copy={copy} data={preview('HADESK-455', { priority })} />)

    expect(container.querySelector('.linear-issue-card-priority')?.textContent).toBe(label)
  })
})

describe('Linear issue link owner', () => {
  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestProfile(null)
  })

  it("asks a session tile's own gateway and profile, not the foreground window's", async () => {
    setApiRequestConnection('local')
    setApiRequestProfile('default')

    render(
      <ComposerScopeProvider
        value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'remote-1', profile: 'work', target: 'tile:session-1' }}
      >
        <MarkdownTextContent isRunning={false} text={`See ${URL_455}.`} />
      </ComposerScopeProvider>
    )
    await settle()

    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0]).toMatchObject({ connectionId: 'remote-1', profile: 'work' })
  })

  it("a gateway switch drops the previous gateway's preview when the new one cannot see it", async () => {
    installApi(() => preview('HADESK-455', { title: 'Gateway A private title' }))

    const first = render(<MarkdownTextContent isRunning={false} text={`See ${URL_455}.`} />)
    await settle()
    expect(screen.getByRole('img', { name: 'In Progress' })).toBeTruthy()
    first.unmount()

    api.mockRejectedValue(new Error('404 Not Found'))
    act(() => wipeSessionListsForGatewaySwitch())

    const second = render(<MarkdownTextContent isRunning={false} text={`See ${URL_455}.`} />)
    await settle()

    expect(api).toHaveBeenCalledTimes(2)
    expect(linkFor(URL_455).hasAttribute('data-linear-state')).toBe(false)
    expect(second.baseElement.textContent).not.toContain('Gateway A private title')
  })
})
