import { act, cleanup, render, screen } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { noteGatewaySocketState } from '@/store/gateway-socket-states'

import { HistoryGhost, useHistorySuggestion } from './history-ghost'
import { RICH_INPUT_SLOT } from './rich-editor'

function Composer({ gateway }: { gateway: HermesGateway }) {
  const editorRef = useRef<HTMLDivElement>(null)
  const { candidates } = useHistorySuggestion({ gateway, profile: 'default', sessionId: null })

  return (
    <>
      <div contentEditable data-slot={RICH_INPUT_SLOT} ref={editorRef} role="textbox" tabIndex={0} />
      <HistoryGhost
        candidates={candidates}
        disabled={false}
        editorRef={editorRef}
        onBeforeAccept={vi.fn()}
        trigger={null}
      />
    </>
  )
}

const nextFrame = () =>
  act(async () => {
    await new Promise(resolve => window.requestAnimationFrame(resolve))
  })

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

it.each(['disconnect', 'pick'])('clears the painted suffix on %s without editing the draft', async change => {
  const client = (entries: string[]) => ({
    socketIdentity: {} as object | null,
    request: vi.fn().mockResolvedValue({ entries })
  })
  const a = client(['private on A'])
  // jsdom does not lay out the two spans on a line.
  vi.spyOn(Element.prototype, 'getClientRects').mockReturnValue([new DOMRect()] as unknown as DOMRectList)
  const { rerender } = render(<Composer gateway={a as unknown as HermesGateway} />)
  const editor = screen.getByRole('textbox')
  editor.focus()
  editor.textContent = 'priv'
  window.getSelection()!.collapse(editor.firstChild, 4)
  // Let selectionchange and the editor mutation settle before switching sockets.
  await nextFrame()
  await nextFrame()
  expect(screen.queryByText('ate on A')).not.toBeNull()

  if (change === 'disconnect') {
    a.socketIdentity = null
    act(() => noteGatewaySocketState())
  } else {
    rerender(<Composer gateway={client([]) as unknown as HermesGateway} />)
  }

  await nextFrame()
  expect(screen.queryByText('ate on A')).toBeNull()
  expect(editor.textContent).toBe('priv')
  expect(editor.ownerDocument.activeElement).toBe(editor)
})
