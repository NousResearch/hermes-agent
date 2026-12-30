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
    expect(screen.getByRole('button', { name: 'Copy failed' })).toBe(button)
    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(screen.getByRole('button', { name: 'Copy' })).toBe(button)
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
