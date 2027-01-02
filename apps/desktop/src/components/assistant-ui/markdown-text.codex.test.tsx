import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

const thread = 'codex://threads/01234567-89ab-4def-8123-456789abcdef'

const host = window.document.documentElement.dataset
const originalHost = host.hermesDesktopHost

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  if (originalHost === undefined) {
    delete host.hermesDesktopHost
  } else {
    host.hermesDesktopHost = originalHost
  }
})

describe('Codex thread links', () => {
  it('shows the actual Webapp destination before handing off, even with a misleading label', async () => {
    host.hermesDesktopHost = 'browser'
    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true)
    const open = vi.spyOn(window, 'open').mockReturnValue(null)

    render(<MarkdownTextContent isRunning={false} text={`[**Read docs**](${thread})`} />)
    const button = await screen.findByRole('button', { name: /Read docs/ })
    expect(screen.queryByRole('link')).toBeNull()
    expect(confirm).not.toHaveBeenCalled()
    fireEvent.click(button)
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining(thread))
    expect(open).not.toHaveBeenCalled()
    fireEvent.click(button)
    expect(open).toHaveBeenCalledExactlyOnceWith(thread, '_self', 'noopener,noreferrer')
  })

  it('keeps other actions, malformed targets, previews and native transcripts inert', async () => {
    const targets = [
      thread + '?prompt=run',
      thread + '#extra',
      thread + '/extra',
      thread + '%20',
      thread.replace('threads', 'new'),
      thread.replace('threads', 'user@threads'),
      thread.replace('threads', 'threads:80'),
      thread.replace('/0123', '/%30123'),
      thread.slice(0, -1),
      'javascript:alert(1)'
    ]
    const text = `[reference](${thread})`
    host.hermesDesktopHost = 'native'
    const view = render(<MarkdownTextContent isRunning={false} text={text} />)
    await screen.findByText('reference')
    expect(screen.queryByRole('button')).toBeNull()
    host.hermesDesktopHost = 'browser'
    view.rerender(<MarkdownTextContent isRunning={false} previewOnly text={text} />)
    expect(screen.queryByRole('button')).toBeNull()
    expect(screen.queryByRole('link')).toBeNull()
    view.rerender(<MarkdownTextContent isRunning={false} text={targets.map(url => `[invalid](${url})`).join(' ')} />)
    expect(await screen.findAllByText('invalid')).toHaveLength(targets.length)
    expect(screen.queryByRole('button')).toBeNull()
    expect(screen.queryByRole('link')).toBeNull()
  })
})
