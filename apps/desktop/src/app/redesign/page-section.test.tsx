// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { PageCard, PageSection, PageSectionHeader } from './page-section'

afterEach(cleanup)

describe('PageSection / PageSectionHeader / PageCard', () => {
  it('bleeds PageCard by default, marks bleed={false}, and supports polymorphic containers', () => {
    render(
      <>
        <PageCard data-testid="default-card">Default</PageCard>
        <PageCard as="section" bleed={false} data-testid="inline-card">
          Inline
        </PageCard>
        <PageCard as="fieldset" data-testid="fieldset-card">
          Fields
        </PageCard>
      </>
    )

    const defaultCard = screen.getByTestId('default-card')
    const inlineCard = screen.getByTestId('inline-card')
    const fieldsetCard = screen.getByTestId('fieldset-card')

    expect(defaultCard.tagName).toBe('DIV')
    expect(defaultCard.getAttribute('data-slot')).toBe('portal-card')
    expect(defaultCard.getAttribute('data-bleed')).toBeNull()

    expect(inlineCard.tagName).toBe('SECTION')
    expect(inlineCard.getAttribute('data-slot')).toBe('portal-card')
    expect(inlineCard.getAttribute('data-bleed')).toBe('false')

    expect(fieldsetCard.tagName).toBe('FIELDSET')
    expect(fieldsetCard.getAttribute('data-slot')).toBe('portal-card')
  })

  it('pairs section heading with trailing meta, action, and full-width description', () => {
    render(
      <PageSection
        action={<button type="button">See all</button>}
        aria-labelledby="sec-head"
        description="Runs every weekday morning."
        headingId="sec-head"
        meta={4}
        title="Scheduled"
      >
        <PageCard>Body</PageCard>
      </PageSection>
    )

    const heading = screen.getByRole('heading', { level: 2, name: 'Scheduled' })
    const head = heading.closest('[data-slot="portal-section-head"]')
    const trailing = head?.querySelector('.portal-section-trailing')

    expect(heading.id).toBe('sec-head')
    expect(heading.closest('section')?.getAttribute('data-slot')).toBe('portal-section')
    expect(heading.closest('section')?.getAttribute('aria-labelledby')).toBe('sec-head')
    expect(trailing?.querySelector('.portal-section-meta')?.textContent).toBe('4')
    expect(screen.getByRole('button', { name: 'See all' }).closest('.portal-section-trailing')).toBe(trailing)
    expect(head?.querySelector('.portal-section-description')?.textContent).toBe('Runs every weekday morning.')
  })

  it('omits trailing wrapper when meta and action are absent and respects heading level', () => {
    render(<PageSectionHeader heading="h3" title="Advanced" />)

    const heading = screen.getByRole('heading', { level: 3, name: 'Advanced' })
    const head = heading.closest('[data-slot="portal-section-head"]')

    expect(head?.querySelector('.portal-section-trailing')).toBeNull()
    expect(head?.querySelector('.portal-section-description')).toBeNull()
  })
})
