// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'
import { TRANSCRIPT_DIRECTIVE_AREA, type TranscriptDirectiveContribution } from '@/lib/transcript-directives'

import { TranscriptDirectiveLeaf } from './transcript-directive'
import { WidgetDirective } from './widget-directive'

const props = (attrs: Record<string, string>, streaming = false) => ({
  attrs,
  sessionId: null,
  source: '',
  streaming
})

describe('WidgetDirective', () => {
  afterEach(cleanup)

  it("renders the card's own summary, not the directive", () => {
    const { container } = render(<WidgetDirective {...props({ alt: 'Revenue: $1,284 today, up 12%', id: 'w_abc' })} />)

    expect(screen.getByText('Revenue: $1,284 today, up 12%')).toBeTruthy()
    expect(container.textContent).not.toContain('::widget')
  })

  it('says where the card lives rather than pretending to be it', () => {
    render(<WidgetDirective {...props({ alt: 'Three apartments in Brooklyn', id: 'w_abc' })} />)

    expect(screen.getByText(/open this chat in the Hermes app/)).toBeTruthy()
  })

  it('does not claim a finished card while the message is still streaming', () => {
    render(<WidgetDirective {...props({ alt: 'Three apartments', id: 'w_abc' }, true)} />)

    expect(screen.getByText(/drawing/)).toBeTruthy()
    expect(screen.queryByText(/open this chat/)).toBeNull()
  })

  it('falls back to the id when the card carries no summary', () => {
    render(<WidgetDirective {...props({ id: 'w_abc' })} />)

    expect(screen.getByText('Widget w_abc')).toBeTruthy()
  })

  it('renders nothing at all when the directive says nothing', () => {
    const { container } = render(<WidgetDirective {...props({})} />)

    expect(container.firstChild).toBeNull()
  })

  it('escapes a summary that carries markup', () => {
    const { container } = render(<WidgetDirective {...props({ alt: '<img src=x onerror=alert(1)>', id: 'w_abc' })} />)

    expect(container.querySelector('img')).toBeNull()
    expect(screen.getByText('<img src=x onerror=alert(1)>')).toBeTruthy()
  })
})

describe('the widget directive, claimed by the app itself', () => {
  afterEach(cleanup)

  it('claims the name so a card written for the phone survives here', () => {
    // The regression: a chat read on the phone and then on the desktop showed
    // `::widget{…}` literally, because nothing here claimed the name.
    const dispose = registry.register({
      id: 'test:transcript.widget',
      area: TRANSCRIPT_DIRECTIVE_AREA,
      source: 'core:test',
      data: {
        name: 'widget',
        render: ({ attrs }) => <WidgetDirective {...props(attrs)} />
      } satisfies TranscriptDirectiveContribution
    })

    try {
      const { container } = render(
        <TranscriptDirectiveLeaf text='::widget{id="w_9rkimJohMe" alt="Media models on the Mac Mini"}' />
      )

      expect(screen.getByText('Media models on the Mac Mini')).toBeTruthy()
      expect(container.textContent).not.toContain('::widget')
    } finally {
      dispose()
    }
  })
})
