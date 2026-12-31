import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type * as RadixUi from 'radix-ui'
import { cloneElement, createElement, forwardRef, type ReactElement, type ReactNode, type Ref } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SyntaxHighlighter } from '@/components/chat/shiki-highlighter'
import { $shellChoice } from '@/store/shell-variant'

import { TooltipIconButton } from '../assistant-ui/tooltip-icon-button'

import { CopyButton } from './copy-button'

const { contentProps } = vi.hoisted(() => ({ contentProps: vi.fn() }))

vi.mock('radix-ui', async importOriginal => {
  const actual = await importOriginal<typeof RadixUi>()
  const passthrough = ({ children }: { children: ReactNode }) => children

  return {
    ...actual,
    Tooltip: {
      Arrow: passthrough,
      Content: ({ children, ...props }: { children: ReactNode }) => {
        contentProps(props)

        return createElement('div', { role: 'tooltip' }, children)
      },
      Portal: passthrough,
      Provider: passthrough,
      Root: passthrough,
      Trigger: forwardRef<HTMLButtonElement, { asChild?: boolean; children: ReactNode }>(
        ({ asChild, children, ...props }, ref) =>
          asChild
            ? cloneElement(children as ReactElement<{ ref?: Ref<HTMLButtonElement> }>, { ...props, ref })
            : createElement('button', { ...props, ref }, children)
      )
    }
  }
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.useRealTimers()
  contentProps.mockClear()
  act(() => $shellChoice.set(null))
})

describe('CopyButton feedback', () => {
  it.each(['inline', 'icon', 'tool-row', 'button'] as const)(
    'keeps feedback on the current %s item when the earlier write finishes first',
    async appearance => {
      const first = Promise.withResolvers<boolean>()
      const second = Promise.withResolvers<boolean>()
      const writeClipboard = vi.fn().mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
      vi.stubGlobal('hermesDesktop', { writeClipboard })
      const control = (text: string) => <CopyButton appearance={appearance} text={text} />
      const { rerender } = render(control('first'))
      const button = screen.getByRole('button', { name: 'Copy' })
      act(() => button.focus())
      fireEvent.click(button)
      expect(button.dataset.copyFeedback).toBe('copying')
      rerender(control('next'))
      expect(button.dataset.copyFeedback).toBeUndefined()
      fireEvent.click(button)
      fireEvent.click(button)
      expect(writeClipboard.mock.calls).toEqual([['first'], ['next']])
      await act(async () => first.resolve(true))
      fireEvent.pointerLeave(button)
      expect(button.dataset.copyFeedback).toBe('copying')
      await act(async () => second.resolve(true))
      expect(button.dataset.copyFeedback).toBe('copied')
      expect(button.ownerDocument.activeElement).toBe(button)
      rerender(control('another'))
      expect(screen.getByRole('button', { name: 'Copy' })).toBe(button)
    }
  )

  it.each([true, false])('accepts A again after B, even when the old A finishes first: %s', async oldFirst => {
    const old = Promise.withResolvers<string>()
    const next = Promise.withResolvers<string>()
    const supplier = vi.fn().mockReturnValueOnce(old.promise).mockReturnValueOnce(next.promise)
    const writeClipboard = vi.fn().mockResolvedValue(true)
    vi.stubGlobal('hermesDesktop', { writeClipboard })
    render(
      <>
        <CopyButton label="Copy tool output" text={supplier} />
        <CopyButton label="Copy code" text="code" />
      </>
    )
    const tool = screen.getByRole('button', { name: 'Copy tool output' })
    fireEvent.click(tool)
    await act(async () => screen.getByRole('button', { name: 'Copy code' }).click())
    fireEvent.click(tool)
    fireEvent.click(tool)
    expect(supplier).toHaveBeenCalledTimes(2)
    if (oldFirst) {
      await act(async () => old.resolve('obsolete'))
      expect(tool.dataset.copyFeedback).toBe('copying')
    }
    await act(async () => next.resolve('latest'))
    if (!oldFirst) {
      await act(async () => old.resolve('obsolete'))
    }
    expect(writeClipboard.mock.calls).toEqual([['code'], ['latest']])
    expect(tool.dataset.copyFeedback).toBe('copied')
  })

  it('ignores a recreated supplier for the same source and discards stale text after a newer copy', async () => {
    const old = Promise.withResolvers<string>()
    const supplier = vi.fn(() => old.promise)
    const writeClipboard = vi.fn().mockResolvedValue(true)
    vi.stubGlobal('hermesDesktop', { writeClipboard })
    const control = (item: number) => <CopyButton copyKey={[item]} text={() => (item === 1 ? supplier() : 'new')} />
    const { rerender } = render(control(1))
    const button = screen.getByRole('button', { name: 'Copy' })
    expect(supplier).not.toHaveBeenCalled()
    fireEvent.click(button)
    rerender(control(1))
    expect(button.dataset.copyFeedback).toBe('copying')
    fireEvent.click(button)
    expect(supplier).toHaveBeenCalledTimes(1)
    rerender(control(2))
    await act(async () => button.click())
    await act(async () => old.resolve('stale'))
    expect(writeClipboard.mock.calls).toEqual([['new']])
    expect(button.dataset.copyFeedback).toBe('copied')
  })

  it.each([false, true])('keeps the code button busy until a single write completes (portal %s)', async portal => {
    act(() => $shellChoice.set(portal))
    const write = Promise.withResolvers<boolean>()
    const writeClipboard = vi.fn(() => write.promise)
    vi.stubGlobal('hermesDesktop', { writeClipboard })
    render(
      <SyntaxHighlighter
        code={'  curl @url:`https://example.com`\n'}
        components={{
          Code: ({ node: _node, ...props }) => <code {...props} />,
          Pre: ({ node: _node, ...props }) => <pre {...props} />
        }}
        defer
        language="bash"
      />
    )

    const button = screen.getByRole('button', { name: 'Copy code' })
    act(() => button.focus())
    fireEvent.click(button)
    expect(writeClipboard).toHaveBeenCalledWith('  curl https://example.com\n')
    fireEvent.click(button)
    expect(writeClipboard).toHaveBeenCalledTimes(1)
    expect(button.getAttribute('aria-busy')).toBe('true')
    expect(screen.queryByRole('button', { name: 'Copied' })).toBeNull()

    await act(async () => write.resolve(true))
    expect(button.hasAttribute('aria-busy')).toBe(false)
    expect(screen.getByRole('button', { name: 'Copied' })).toBe(button)
    expect(button.ownerDocument.activeElement).toBe(button)
  })

  it('keeps a live code fence busy and reports the real write through later tokens', async () => {
    const pending = Promise.withResolvers<boolean>()
    const writeClipboard = vi.fn(() => pending.promise)
    vi.stubGlobal('hermesDesktop', { writeClipboard })
    const fence = (code: string) => (
      <SyntaxHighlighter
        code={code}
        components={{
          Code: ({ node: _node, ...props }) => <code {...props} />,
          Pre: ({ node: _node, ...props }) => <pre {...props} />
        }}
        defer
        language="bash"
      />
    )
    const { rerender } = render(fence('echo a'))
    const button = screen.getByRole('button', { name: 'Copy code' })
    fireEvent.click(button)
    rerender(fence('echo abc'))
    expect(button.dataset.copyFeedback).toBe('copying')
    await act(async () => pending.resolve(true))
    rerender(fence('echo abcdef'))
    expect(button.dataset.copyFeedback).toBe('copied')
    expect(writeClipboard.mock.calls).toEqual([['echo a']])
  })

  it('a second click can copy a longer live reply while unchanged clicks share one write', async () => {
    const first = Promise.withResolvers<boolean>()
    const second = Promise.withResolvers<boolean>()
    const writeClipboard = vi.fn().mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
    vi.stubGlobal('hermesDesktop', { writeClipboard })
    let reply = 'partial'
    const copied = vi.fn()
    render(<CopyButton onCopied={copied} text={() => reply} />)
    const button = screen.getByRole('button', { name: 'Copy' })
    fireEvent.click(button)
    fireEvent.click(button)
    reply = 'partial complete'
    fireEvent.click(button)
    fireEvent.click(button)
    expect(writeClipboard.mock.calls).toEqual([['partial'], ['partial complete']])
    await act(async () => first.resolve(true))
    expect(button.dataset.copyFeedback).toBe('copying')
    await act(async () => second.resolve(true))
    expect(button.dataset.copyFeedback).toBe('copied')
    expect(copied).toHaveBeenCalledTimes(1)
  })

  it.each([false, true])('a different failed button does not hide an earlier write result (%s)', async success => {
    const first = Promise.withResolvers<boolean>()
    const writeClipboard = vi.fn().mockReturnValueOnce(first.promise).mockRejectedValueOnce(new Error('denied'))
    vi.stubGlobal('hermesDesktop', { writeClipboard })
    const copied = vi.fn()
    const error = vi.fn()
    render(
      <>
        <CopyButton label="first" onCopied={copied} onCopyError={error} text="A" />
        <CopyButton label="second" text="B" />
      </>
    )
    const button = screen.getByRole('button', { name: 'first' })
    fireEvent.click(button)
    await act(async () => screen.getByRole('button', { name: 'second' }).click())
    await act(async () => first.resolve(success))
    expect(button.dataset.copyFeedback).toBe(success ? 'copied' : 'error')
    expect(copied).toHaveBeenCalledTimes(success ? 1 : 0)
    expect(error).toHaveBeenCalledTimes(success ? 0 : 1)
  })

  it('keeps a slow retry pending past the last success timer and reports a rejected payload', async () => {
    vi.useFakeTimers()
    const retry = Promise.withResolvers<string>()
    const text = vi.fn().mockReturnValueOnce('value').mockReturnValueOnce(retry.promise)
    const failed = vi.fn()
    const copied = vi.fn()
    vi.stubGlobal('hermesDesktop', { writeClipboard: vi.fn().mockResolvedValue(true) })
    render(<CopyButton onCopied={copied} onCopyError={failed} text={text} />)
    const button = screen.getByRole('button', { name: 'Copy' })
    await act(async () => button.click())
    expect(screen.getByRole('button', { name: 'Copied' })).toBe(button)

    fireEvent.click(button)
    fireEvent.click(button)
    expect(text).toHaveBeenCalledTimes(2)
    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(button.getAttribute('aria-busy')).toBe('true')

    const error = new Error('Text unavailable')
    await act(async () => retry.reject(error))
    expect(failed).toHaveBeenCalledWith(error)
    expect(copied).toHaveBeenCalledTimes(1)
    expect(button.dataset.copyFeedback).toBe('error')
    expect(screen.getByRole('button', { name: 'Copy failed' })).toBe(button)
    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(screen.getByRole('button', { name: 'Copy' })).toBe(button)
    expect(button.dataset.copyFeedback).toBeUndefined()
  })
})

const sides = () => contentProps.mock.calls.map(([props]) => (props as { side?: string }).side)

function renderActionRow() {
  render(
    <div>
      <CopyButton appearance="icon" label="Copy" text="hello" />
      <TooltipIconButton tooltip="Refresh">↻</TooltipIconButton>
    </div>
  )

  // The tips attach on the first hover.
  screen.getAllByRole('button').forEach(button => fireEvent.pointerMove(button))
}

describe('CopyButton tooltip side', () => {
  it('opens on the same side as the icon buttons beside it in the redesign', () => {
    act(() => $shellChoice.set(true))
    renderActionRow()

    const [copy, neighbour] = sides()

    expect(copy).toBe('top')
    expect(copy).toBe(neighbour)
  })

  it('keeps classic opening below', () => {
    act(() => $shellChoice.set(false))
    renderActionRow()

    expect(sides()[0]).toBe('bottom')
  })
})
