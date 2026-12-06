import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import { isTopEscapeLayer } from '@/lib/escape-layers'
import { __resetGithubPrPreviewCache } from '@/lib/github-pr-links'

import { closeGithubPrCard, placeGithubPrCard, PR_CARD_HIDE_GRACE_MS, PR_CARD_OPEN_DELAY_MS } from './github-pr-link'
import { MarkdownTextContent } from './markdown-text'

const URL_164443 = 'https://github.com/NousResearch/hermes-agent/pull/164443'

function preview(number: number, state: string, extra: Record<string, unknown> = {}) {
  return {
    additions: 660,
    author: 'unsupportedpastels',
    baseRef: 'main',
    bodyExcerpt: 'When the web dashboard relays its sessions through the background gateway…',
    changedFiles: 6,
    deletions: 45,
    draft: state === 'draft',
    headRef: 'fix/relayed-cron-run-now-and-docker-docs',
    isPrivate: false,
    merged: state === 'merged',
    number,
    owner: 'NousResearch',
    repo: 'hermes-agent',
    state,
    title: `PR ${number} title`,
    updatedAt: '2026-12-05T08:00:44Z',
    url: `https://github.com/NousResearch/hermes-agent/pull/${number}`,
    ...extra
  }
}

const STATES: Record<number, string> = { 1: 'open', 2: 'draft', 3: 'closed', 164443: 'merged' }

let api: Mock

function installApi(handler?: (path: string) => unknown) {
  api = vi.fn(async ({ path }: { path: string }) => {
    if (handler) {
      return handler(path)
    }

    const number = Number(new URLSearchParams(path.split('?')[1]).get('number'))

    return preview(number, STATES[number] ?? 'open')
  })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api, openExternal: vi.fn().mockResolvedValue(undefined) },
    writable: true
  })
}

async function settle() {
  await act(async () => {
    for (let i = 0; i < 6; i++) {
      await Promise.resolve()
    }
  })
}

beforeEach(() => {
  __resetGithubPrPreviewCache()
  installApi()
})

afterEach(() => {
  closeGithubPrCard()
  cleanup()
  vi.useRealTimers()
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: undefined, writable: true })
})

describe('GitHub PR inline links', () => {
  it('shortens a bare PR URL to PR #N and names its live state on the glyph only', async () => {
    render(<MarkdownTextContent isRunning={false} text={`Threads on ${URL_164443} were resolved.`} />)

    const anchor = (await screen.findByRole('link')) as HTMLAnchorElement
    expect(anchor.getAttribute('href')).toBe(URL_164443)
    expect(anchor.textContent).toBe('PR #164443')

    const glyph = await screen.findByRole('img', { name: 'Merged' })
    expect(anchor.contains(glyph)).toBe(true)
    // The glyph is the only visible state in prose: no state word beside the link.
    expect(anchor.textContent).toBe('PR #164443')
    expect(screen.queryByText('Merged')).toBeNull()
    const chip = anchor.closest('[data-slot="github-pr-link"]')!
    expect(chip.textContent).toBe('PR #164443')
    expect(chip.getAttribute('data-pr-state')).toBe('merged')
    expect(api).toHaveBeenCalledTimes(1)
  })

  it.each([
    [1, 'Open'],
    [2, 'Draft'],
    [3, 'Closed']
  ])('marks PR #%i as %s on its glyph', async (number, label) => {
    render(
      <MarkdownTextContent isRunning={false} text={`See https://github.com/NousResearch/hermes-agent/pull/${number}`} />
    )

    expect(await screen.findByRole('img', { name: label })).toBeTruthy()
    expect(screen.queryByText(label)).toBeNull()
    expect(screen.getByRole('link').textContent).toBe(`PR #${number}`)
  })

  it('shortens owner/repo#N labels and keeps other authored labels', async () => {
    render(
      <MarkdownTextContent
        isRunning={false}
        text={`[NousResearch/hermes-agent#164443](${URL_164443}) and [discussion_r4809715896](${URL_164443}#discussion_r4809715896) and [my fix](${URL_164443}/files)`}
      />
    )

    const links = (await screen.findAllByRole('link')) as HTMLAnchorElement[]
    expect(links.map(link => link.textContent)).toEqual(['PR #164443', 'discussion_r4809715896', 'my fix'])
    expect(links[1].getAttribute('href')).toBe(`${URL_164443}#discussion_r4809715896`)
    await settle()
    // One backend call for three links to the same PR; each glyph, authored labels included, names the state.
    expect(api).toHaveBeenCalledTimes(1)
    expect(screen.getAllByRole('img', { name: 'Merged' })).toHaveLength(3)
    expect(screen.queryByText('Merged')).toBeNull()
  })

  it('stays a working shortened link without status when the endpoint is unavailable', async () => {
    installApi(() => {
      throw new Error('404 Not Found')
    })
    render(<MarkdownTextContent isRunning={false} text={`See ${URL_164443}`} />)

    const anchor = (await screen.findByRole('link')) as HTMLAnchorElement
    await settle()
    expect(anchor.textContent).toBe('PR #164443')
    expect(anchor.closest('[data-slot="github-pr-link"]')!.hasAttribute('data-pr-state')).toBe(false)
    expect(screen.queryByRole('img', { name: 'Merged' })).toBeNull()

    // ⌘/Ctrl-click still hands the PR to the system browser (ExternalLink behavior is untouched).
    fireEvent.click(anchor, { ctrlKey: true, metaKey: true })
    expect(window.hermesDesktop?.openExternal).toHaveBeenCalledWith(URL_164443)
  })

  it('leaves non-PR GitHub links alone', async () => {
    render(<MarkdownTextContent isRunning={false} text="See https://github.com/NousResearch/hermes-agent/issues/12" />)

    const anchor = await screen.findByRole('link')
    expect(anchor.textContent).toContain('github.com/NousResearch/hermes-agent/issues/12')
    expect(api).not.toHaveBeenCalled()
  })
})

describe('GitHub PR hover card', () => {
  async function renderReady() {
    render(<MarkdownTextContent isRunning={false} text={`Threads on ${URL_164443} were resolved.`} />)
    await screen.findByRole('img', { name: 'Merged' })
    vi.useFakeTimers()

    return screen.getByRole('link').closest('[data-slot="github-pr-link"]') as HTMLElement
  }

  it('opens after the hover delay, survives the move into the card, and hides after the grace', async () => {
    const chip = await renderReady()

    fireEvent.mouseEnter(chip)
    act(() => {
      vi.advanceTimersByTime(PR_CARD_OPEN_DELAY_MS - 20)
    })
    expect(screen.queryByRole('tooltip')).toBeNull()
    act(() => {
      vi.advanceTimersByTime(40)
    })

    const card = screen.getByRole('tooltip')
    expect(card.textContent).toContain('NousResearch/hermes-agent')
    expect(card.textContent).toContain('#164443')
    expect(card.textContent).toContain('PR 164443 title')
    expect(card.textContent).toContain('fix/relayed-cron-run-now-and-docker-docs')
    expect(card.textContent).toContain('@unsupportedpastels')
    expect(card.textContent).toContain('+660')
    expect(card.textContent).toContain('−45')
    // State leads the card; the metadata is an icon-led footer, not a label/value table.
    expect(card.firstElementChild?.className).toBe('github-pr-card-band')
    expect(card.querySelector('.github-pr-card-state')?.textContent).toBe('Merged')
    expect(card.querySelector('dl')).toBeNull()
    expect(screen.getByRole('img', { name: 'Branch' })).toBeTruthy()
    expect(screen.getByRole('link').getAttribute('aria-describedby')).toBe(card.id)

    fireEvent.mouseLeave(chip)
    fireEvent.mouseEnter(card)
    act(() => {
      vi.advanceTimersByTime(PR_CARD_HIDE_GRACE_MS * 2)
    })
    expect(screen.getByRole('tooltip')).toBeTruthy()

    fireEvent.mouseLeave(card)
    act(() => {
      vi.advanceTimersByTime(PR_CARD_HIDE_GRACE_MS + 10)
    })
    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('never opens when the pointer leaves before the delay', async () => {
    const chip = await renderReady()

    fireEvent.mouseEnter(chip)
    act(() => {
      vi.advanceTimersByTime(PR_CARD_OPEN_DELAY_MS / 2)
    })
    fireEvent.mouseLeave(chip)
    act(() => {
      vi.advanceTimersByTime(PR_CARD_OPEN_DELAY_MS * 2)
    })
    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('opens on keyboard focus and Escape closes it as the top layer', async () => {
    const chip = await renderReady()
    const anchor = screen.getByRole('link')
    const matches = vi.spyOn(anchor, 'matches').mockImplementation(selector => selector === ':focus-visible')

    act(() => anchor.focus())
    expect(screen.getByRole('tooltip')).toBeTruthy()
    expect(isTopEscapeLayer(40)).toBe(false)

    const composerEscape = vi.fn()
    window.addEventListener('keydown', composerEscape)
    fireEvent.keyDown(chip, { key: 'Escape' })
    window.removeEventListener('keydown', composerEscape)

    expect(screen.queryByRole('tooltip')).toBeNull()
    expect(composerEscape).not.toHaveBeenCalled()
    expect(isTopEscapeLayer(40)).toBe(true)
    matches.mockRestore()
  })

  it('shows a lock for a private repository', async () => {
    installApi(path => {
      const number = Number(new URLSearchParams(path.split('?')[1]).get('number'))

      return preview(number, 'open', { isPrivate: true, owner: 'me', repo: 'secret' })
    })
    render(<MarkdownTextContent isRunning={false} text="See https://github.com/me/secret/pull/5" />)
    await screen.findByRole('img', { name: 'Open' })
    vi.useFakeTimers()

    act(() => {
      fireEvent.mouseEnter(screen.getByRole('link').closest('[data-slot="github-pr-link"]')!)
      vi.advanceTimersByTime(PR_CARD_OPEN_DELAY_MS + 1)
    })
    expect(screen.getByRole('img', { name: 'Private repository' })).toBeTruthy()
  })
})

describe('placeGithubPrCard', () => {
  const viewport = { height: 800, width: 1200 }
  const card = { height: 200, width: 336 }

  it('sits below the link when it fits', () => {
    expect(placeGithubPrCard({ bottom: 120, left: 100, right: 180, top: 100 }, card, viewport)).toEqual({
      left: 100,
      placement: 'below',
      top: 126
    })
  })

  it('flips above near the bottom edge and clamps to the right margin', () => {
    expect(placeGithubPrCard({ bottom: 760, left: 1100, right: 1180, top: 740 }, card, viewport)).toEqual({
      left: 1200 - 336 - 8,
      placement: 'above',
      top: 740 - 6 - 200
    })
  })

  it('aligns to the end edge in RTL', () => {
    expect(placeGithubPrCard({ bottom: 120, left: 500, right: 600, top: 100 }, card, viewport, true).left).toBe(264)
  })
})
