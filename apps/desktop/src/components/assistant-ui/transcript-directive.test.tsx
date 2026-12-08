// @vitest-environment jsdom
import { cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { useEffect } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile, setSessionOwnerResolver } from '@/api/client'
import { ackComposerInsert } from '@/app/chat/composer/focus'
import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { createPluginContext } from '@/contrib/plugin'
import { registry } from '@/contrib/registry'
import { TRANSCRIPT_DIRECTIVE_AREA, type TranscriptDirectiveContribution } from '@/lib/transcript-directives'
import { composerHost } from '@/sdk/composer'
import { $selectedStoredSessionId, setActiveSessionId } from '@/store/session'

import { paragraphPlainText, TranscriptDirectiveLeaf, useResolvedParagraph } from './transcript-directive'

describe('paragraphPlainText', () => {
  it('passes through a plain string', () => {
    expect(paragraphPlainText('::tasks')).toBe('::tasks')
  })

  it('joins an all-string child array (streamed text chunks)', () => {
    expect(paragraphPlainText(['::preview{file=', '"a.html"}'])).toBe('::preview{file="a.html"}')
  })

  it('disqualifies paragraphs with element children', () => {
    expect(paragraphPlainText(['::tasks ', <b key="x">bold</b>])).toBeNull()
    expect(paragraphPlainText(null)).toBeNull()
    expect(paragraphPlainText([])).toBeNull()
  })
})

describe('TranscriptDirectiveLeaf', () => {
  afterEach(cleanup)

  const contribution = (over?: Partial<TranscriptDirectiveContribution>) =>
    registry.register({
      id: 'test:demo',
      area: TRANSCRIPT_DIRECTIVE_AREA,
      source: 'plugin:test',
      data: {
        name: 'demo',
        render: ({ attrs }) => <div data-testid="demo-card">{attrs.label ?? 'demo'}</div>,
        ...over
      } satisfies TranscriptDirectiveContribution
    })

  it('renders the registered component for a claimed directive', () => {
    const dispose = contribution()

    try {
      render(<TranscriptDirectiveLeaf text='::demo{label="hi"}' />)
      expect(screen.getByTestId('demo-card').textContent).toBe('hi')
    } finally {
      dispose()
    }
  })

  it('renders every claimed directive in one paragraph, in order', () => {
    const dispose = contribution()

    try {
      render(<TranscriptDirectiveLeaf text='::demo{label="one"} ::demo{label="two"}' />)
      expect(screen.getAllByTestId('demo-card').map(card => card.textContent)).toEqual(['one', 'two'])
    } finally {
      dispose()
    }
  })

  it('renders nothing for an unclaimed directive', () => {
    const { container } = render(<TranscriptDirectiveLeaf text="::nobody-home" />)

    expect(container.firstChild).toBeNull()
  })

  it('renders nothing for plain prose', () => {
    const { container } = render(<TranscriptDirectiveLeaf text="just some text" />)

    expect(container.firstChild).toBeNull()
  })

  it('contains a throwing plugin render to its own boundary', () => {
    const dispose = contribution({
      render: () => {
        throw new Error('plugin bug')
      }
    })

    try {
      render(<TranscriptDirectiveLeaf text="::demo" />)
      // The chip fallback renders the contribution id, not a dead subtree.
      expect(screen.getByRole('button')).toBeTruthy()
    } finally {
      dispose()
    }
  })

  it("routes a card's action to the chat that renders it, not to the active composer", async () => {
    // Primary pane shows A (and holds the active composer); a tile shows B.
    setActiveSessionId('rt-a')
    $selectedStoredSessionId.set('sess-a')

    const tileB: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $runtimeId: atom<null | string>('rt-b'),
      $storedId: atom<null | string>('sess-b'),
      kind: 'tile'
    }

    const targets: string[] = []

    const onInsert = (event: Event) => {
      const { target, token } = (event as CustomEvent<{ target: string; token: number }>).detail

      targets.push(target)
      ackComposerInsert(token, true)
    }

    // What a plugin card does: its own chat when the host names it, else the
    // active composer (the pre-`sessionId` call, unchanged).
    const dispose = contribution({
      render: props => (
        <button
          data-testid={`next-${props.attrs.label}`}
          onClick={() => void composerHost.insertText(props.sessionId ?? null, 'next step')}
          type="button"
        />
      )
    })

    window.addEventListener('hermes:composer-insert', onInsert)

    try {
      render(
        <>
          <TranscriptDirectiveLeaf text='::demo{label="a"}' />
          <SessionViewProvider value={tileB}>
            <TranscriptDirectiveLeaf text='::demo{label="b"}' />
          </SessionViewProvider>
        </>
      )

      fireEvent.click(screen.getByTestId('next-b'))
      fireEvent.click(screen.getByTestId('next-a'))
      await waitFor(() => expect(targets).toHaveLength(2))

      expect(targets).toEqual(['tile:sess-b', 'main'])
    } finally {
      window.removeEventListener('hermes:composer-insert', onInsert)
      dispose()
      setActiveSessionId(null)
      $selectedStoredSessionId.set(null)
    }
  })

  it('routes a directive card ctx.rest({ sessionId }) call to its owning machine and profile', async () => {
    const api = vi.fn(async (_req: Record<string, unknown>) => ({ ok: true }))
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

    // Window ambient scope is on byte-vps / ops, while the rendered tile belongs to local / default.
    setApiRequestConnection('byte-vps')
    setApiRequestProfile('ops')
    setActiveSessionId('rt-vps')
    $selectedStoredSessionId.set('sess-vps')
    setSessionOwnerResolver(id => {
      if (id === 'sess-local') {
        return { connectionId: 'local', profile: 'default' }
      }

      if (id === 'sess-vps') {
        return { connectionId: 'byte-vps', profile: 'ops' }
      }

      return undefined
    })

    const localTile: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $runtimeId: atom<null | string>('rt-local'),
      $storedId: atom<null | string>('sess-local'),
      kind: 'tile'
    }

    const disposers: Array<() => void> = []
    const ctx = createPluginContext('hermes-genui', fn => disposers.push(fn))

    function BoardProbe({ blockId, sessionId }: { blockId: string; sessionId: null | string }) {
      useEffect(() => {
        void ctx.rest(`/blocks/${blockId}`, { sessionId })
      }, [blockId, sessionId])

      return <div data-testid={`board-${blockId}`} />
    }

    ctx.register({
      id: 'blocks-tag',
      area: TRANSCRIPT_DIRECTIVE_AREA,
      data: {
        name: 'blocks',
        render: ({ attrs, sessionId }) => <BoardProbe blockId={attrs.id} sessionId={sessionId} />
      } satisfies TranscriptDirectiveContribution
    })

    try {
      render(
        <>
          <TranscriptDirectiveLeaf text='::blocks{id="aaaa1111"}' />
          <SessionViewProvider value={localTile}>
            <TranscriptDirectiveLeaf text='::blocks{id="bfd85b67"}' />
          </SessionViewProvider>
        </>
      )

      await waitFor(() => expect(api).toHaveBeenCalledTimes(2))

      expect(api).toHaveBeenCalledWith(
        expect.objectContaining({
          connectionId: 'byte-vps',
          path: '/api/plugins/hermes-genui/blocks/aaaa1111',
          profile: 'ops'
        })
      )
      expect(api).toHaveBeenCalledWith(
        expect.objectContaining({
          connectionId: 'local',
          path: '/api/plugins/hermes-genui/blocks/bfd85b67',
          profile: 'default'
        })
      )
    } finally {
      for (const dispose of disposers) {
        dispose()
      }

      setSessionOwnerResolver(null)
      setApiRequestConnection(null)
      setApiRequestProfile(null)
      setActiveSessionId(null)
      $selectedStoredSessionId.set(null)
      Reflect.deleteProperty(window, 'hermesDesktop')
    }
  })
})

describe('useResolvedParagraph', () => {
  it('lifts a claimed directive out of the sentence around it', () => {
    const dispose = registry.register({
      id: 'test:inline',
      area: TRANSCRIPT_DIRECTIVE_AREA,
      source: 'plugin:test',
      data: { name: 'inline', render: () => null } satisfies TranscriptDirectiveContribution
    })

    try {
      const { result } = renderHook(() => useResolvedParagraph('See ::inline{x="1"} and ::other here'))

      expect(result.current).toEqual([
        { kind: 'prose', text: 'See ' },
        { kind: 'directive', source: '::inline{x="1"}' },
        { kind: 'prose', text: ' and ::other here' }
      ])
    } finally {
      dispose()
    }
  })
})
