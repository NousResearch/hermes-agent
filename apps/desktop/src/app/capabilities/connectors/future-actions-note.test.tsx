import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { hostedFutureActions } from './derive-tools'
import { FutureActionsNote } from './future-actions-note'
import { ToolRow } from './tool-row'

afterEach(cleanup)

const note = () => screen.getByText('New actions').parentElement!.textContent ?? ''

describe('the hosted new-actions note', () => {
  it('leads with the organisation rule instead of saying new actions turn on and taking it back', () => {
    render(
      <FutureActionsNote appName="Linear" future={hostedFutureActions([{ disable: [], enable: ['readOnlyHint'] }])} />
    )

    expect(note()).toContain('New Linear actions stay off unless they’re marked Read only')
    expect(note()).not.toContain('New actions Linear adds later turn on by themselves')
  })

  it('calls the outcome unknown when the rules could not be read, never on', () => {
    render(<FutureActionsNote appName="Linear" future={hostedFutureActions(null)} />)

    expect(note()).toContain('Whether new Linear actions turn on is unknown')
    expect(note()).not.toContain('turn on by themselves')
  })
})

describe('a hosted tool whose state is unknown', () => {
  it('shows Unknown in place of a switch', () => {
    const tool = {
      categories: [],
      deprecated: false,
      description: '',
      facet: 'write',
      hints: [],
      lockedBy: null,
      name: 'create_issue',
      on: true,
      slug: 'create_issue'
    }

    render(<ToolRow expanded={false} on onExpand={() => {}} onToggle={() => {}} tool={tool} unknown />)

    expect(screen.queryByRole('switch')).toBeNull()
    expect(screen.getByRole('status', { name: 'Whether create_issue is on is unknown' }).textContent).toBe('Unknown')
  })
})
