import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { $diskPluginsScanPending } from '@/contrib/plugins-store'
import { registry } from '@/contrib/registry'
import { TRANSCRIPT_DIRECTIVE_AREA, type TranscriptDirectiveContribution } from '@/lib/transcript-directives'

import { MarkdownTextContent } from './markdown-text'

const api = vi.hoisted(() => vi.fn())
vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApiAs: api
}))

const id = '1234abcd'
const marker = `::blocks{id="${id}"}`
const owner = { connectionId: 'nas', profile: 'project' }

const reply = (text: string, isRunning = false) => (
  <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ...owner }}>
    <MarkdownTextContent isRunning={isRunning} text={text} />
  </ComposerScopeProvider>
)

afterEach(() => {
  cleanup()
  $diskPluginsScanPending.set(false)
  api.mockReset()
})

describe('board transcript fallback', () => {
  it('keeps projected sources clickable in the same transcript as opaque references', async () => {
    const raw = '\uE200citeturn8view0\uE201'
    const { container } = render(reply(`Read this.${raw} ([Reviewed source](<https://example.com/source?year=2026>))`))
    const link = await screen.findByRole('link', { name: 'Reviewed source' })
    expect(link.getAttribute('href')).toBe('https://example.com/source?year=2026')
    expect(container.textContent).not.toContain('turn8view0')
  })

  it('fetches a settled board as text from the owning backend, without executing markup', async () => {
    api.mockResolvedValue({
      markdown: '**Board contents**\n\n<em>literal markup</em>\n\n![Photo](https://example.com/image.jpg)'
    })
    const japanese = '次の会議の資料をまとめる'
    const { container } = render(reply(`- ${japanese}\n\n${marker}`))
    const title = await screen.findByText('Board contents', {}, { timeout: 2500 })
    expect(title.getAttribute('data-streamdown')).toBe('strong')
    expect(screen.getByText(japanese).getAttribute('lang')).toBe('ja')
    expect(container.querySelector('em')).toBeNull()
    expect(container.querySelector('img')).toBeNull()
    expect(container.textContent).not.toContain(id)
    expect(api).toHaveBeenCalledWith(
      owner,
      expect.objectContaining({ path: `/api/plugins/hermes-genui/blocks/${id}/markdown` })
    )
  })

  it('does not request partially streamed boards or expose a missing board identifier', async () => {
    api.mockRejectedValue(new Error('not available'))
    const { container, rerender } = render(reply('Read this.\n\n::blocks{id="1234', true))
    expect(container.textContent).not.toContain('::blocks')
    expect(api).not.toHaveBeenCalled()
    rerender(reply(`Read this.\n\n${marker}`))
    await waitFor(() => expect(api).toHaveBeenCalledTimes(1))
    expect(container.textContent).not.toContain(id)
    expect(screen.getByText('Read this.')).toBeTruthy()
  })

  it('waits for the renderer scan before requesting the text fallback', async () => {
    $diskPluginsScanPending.set(true)
    api.mockResolvedValue({ markdown: 'Board after scan' })
    const { container } = render(reply(marker))
    expect(container.querySelector('[data-directive-pending]')).not.toBeNull()
    expect(api).not.toHaveBeenCalled()

    act(() => $diskPluginsScanPending.set(false))
    expect(await screen.findByText('Board after scan')).toBeTruthy()
    expect(container.querySelector('[data-directive-pending]')).toBeNull()
    expect(api).toHaveBeenCalledTimes(1)
  })

  it('discards a late board fallback from the previous profile', async () => {
    let deliverOldBoard!: (value: { markdown: string }) => void
    const oldBoard = new Promise<{ markdown: string }>(resolve => {
      deliverOldBoard = resolve
    })
    api.mockReturnValueOnce(oldBoard).mockResolvedValueOnce({ markdown: 'Current profile board' })
    const { rerender } = render(reply(marker))
    await waitFor(() => expect(api).toHaveBeenCalledTimes(1))

    rerender(
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ...owner, profile: 'other' }}>
        <MarkdownTextContent isRunning={false} text={marker} />
      </ComposerScopeProvider>
    )
    expect(await screen.findByText('Current profile board')).toBeTruthy()
    await act(async () => deliverOldBoard({ markdown: 'Previous profile board' }))
    expect(screen.queryByText('Previous profile board')).toBeNull()
    expect(screen.getByText('Current profile board')).toBeTruthy()
  })

  it('honors a registered renderer and preserves literal directives in inline code', async () => {
    const dispose = registry.register({
      area: TRANSCRIPT_DIRECTIVE_AREA,
      data: { name: 'blocks', render: () => <div>Interactive board</div> } satisfies TranscriptDirectiveContribution,
      id: 'test:blocks',
      source: 'plugin:test'
    })
    try {
      render(reply(`${marker}\n\n\`${marker}\``))
      expect(await screen.findByText('Interactive board')).toBeTruthy()
      expect(screen.getByText(marker).tagName).toBe('CODE')
      expect(api).not.toHaveBeenCalled()
    } finally {
      dispose()
    }
  })
})
