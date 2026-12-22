import { fireEvent, render, screen, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { CatalogFilterBar, CatalogToolbar } from './catalog-filter-bar'
import { EMPTY_FACETS } from './catalog-query'

const renderBar = (sources: string[], onSource = vi.fn(), updateCount = 0) => {
  render(
    <CatalogFilterBar
      actions={null}
      categories={[]}
      facets={{ ...EMPTY_FACETS, sources }}
      kind="plugins"
      onCategory={vi.fn()}
      onClear={vi.fn()}
      onInstalled={vi.fn()}
      onLocked={vi.fn()}
      onSource={onSource}
      onTag={vi.fn()}
      onUpdates={vi.fn()}
      resultCount={0}
      sortControl={null}
      sources={['official', 'verified', 'community']}
      tags={[]}
      updateCount={updateCount}
    />
  )
  fireEvent.click(screen.getByRole('button', { name: /^tier$/i }))

  return onSource
}

describe('tier chips', () => {
  it('collapses to All when the last unselected tier is picked', () => {
    const onSource = renderBar(['official', 'verified'])

    fireEvent.click(screen.getByRole('button', { name: 'Community' }))
    expect(onSource).toHaveBeenCalledWith(null)
  })

  it('toggles a tier normally while others stay unselected', () => {
    const onSource = renderBar(['official'])

    fireEvent.click(screen.getByRole('button', { name: 'Verified' }))
    expect(onSource).toHaveBeenCalledWith('verified')
    fireEvent.click(screen.getByRole('button', { name: 'Official' }))
    expect(onSource).toHaveBeenCalledWith('official')
  })
})

describe('updates chip', () => {
  it('stays hidden with nothing to update', () => {
    renderBar([])
    expect(screen.queryByRole('button', { name: /^updates/i })).toBeNull()
  })

  it('shows the count when installed entries have updates', () => {
    renderBar([], vi.fn(), 3)
    expect(screen.getByRole('button', { name: 'Updates · 3' })).toBeTruthy()
  })
})

const skillsCategories = [
  ['science', { label: 'science', count: 526 }],
  ['Simulation and Modeling', { label: 'Simulation and Modeling', count: 20 }],
  ['Data Science', { label: 'Data Science', count: 16 }],
  ['Robotics', { label: 'Robotics', count: 14 }],
  ['research', { label: 'research', count: 11 }],
  ['Robotics Simulation', { label: 'Robotics Simulation', count: 9 }],
  ['Quantum Computing', { label: 'Quantum Computing', count: 4 }],
  ['reference', { label: 'reference', count: 2 }],
  ['AV Simulation', { label: 'AV Simulation', count: 1 }],
  ['photonics', { label: 'photonics', count: 1 }],
  ['astronomy', { label: 'astronomy', count: 1 }],
  ['gpu-development', { label: 'gpu-development', count: 53 }],
  ['vision-ai', { label: 'Vision AI', count: 85 }],
  ['b2b-marketplace', { label: 'B2b Marketplace', count: 4 }],
  ['ecommerce', { label: 'ecommerce', count: 23 }],
  ['e-commerce', { label: 'e-commerce', count: 2 }],
  ['ats', { label: 'Ats', count: 7 }],
  ['mystery', { label: 'Mystery', count: 1_000 }]
] as const

const renderSkills = (
  categories: ReadonlyArray<readonly [string, { label: string; count: number }]> = skillsCategories,
  selectedCategories: string[] = []
) => {
  const onCategory = vi.fn()
  render(
    <CatalogFilterBar
      actions={null}
      categories={categories}
      facets={{ ...EMPTY_FACETS, categories: selectedCategories }}
      kind="skills"
      onCategory={onCategory}
      onClear={vi.fn()}
      onInstalled={vi.fn()}
      onLocked={vi.fn()}
      onSource={vi.fn()}
      onTag={vi.fn()}
      onUpdates={vi.fn()}
      resultCount={0}
      sortControl={null}
      sources={[]}
      tags={[]}
      updateCount={0}
    />
  )
  fireEvent.click(screen.getByRole('button', { name: /^filters/i }))
  const panel = screen.getByRole('dialog', { name: 'Filters' })

  return { onCategory, panel: within(panel) }
}

describe('skills category groups', () => {
  it('lists parents largest first with Other last and offers inline search', () => {
    const { panel } = renderSkills()

    expect(screen.getByRole('textbox', { name: 'Search categories' })).toBeTruthy()
    expect(panel.getByText('Category')).toBeTruthy()
    expect(
      panel
        .getAllByRole('button')
        .filter(button => button.hasAttribute('aria-expanded'))
        .map(button => button.getAttribute('aria-label'))
    ).toEqual(['Science & research', 'AI', 'Shopping', 'Jobs & learning', 'Other'])
  })

  it('shows the top five subcategories, then Show all N expands the rest', () => {
    const { panel } = renderSkills()

    fireEvent.click(panel.getByRole('button', { name: 'Science & research' }))

    expect(panel.queryByText('Astronomy')).toBeNull()
    expect(panel.getByRole('checkbox', { name: 'Science' })).toBeTruthy()
    fireEvent.click(panel.getByRole('button', { name: 'Show all 11' }))
    expect(panel.getByText('Astronomy')).toBeTruthy()
    expect(panel.getByText('Photonics')).toBeTruthy()
  })

  it('toggles every raw key under a parent and reports mixed', () => {
    const { onCategory, panel } = renderSkills(skillsCategories, ['gpu-development'])

    expect(panel.getByRole('checkbox', { name: 'AI' }).getAttribute('aria-checked')).toBe('mixed')
    fireEvent.click(panel.getByRole('checkbox', { name: 'AI' }))
    expect(onCategory).toHaveBeenCalledWith(['gpu-development', 'vision-ai'])
  })

  it('reports a parent as checked only when every raw key is selected', () => {
    const { panel } = renderSkills(skillsCategories, ['gpu-development', 'vision-ai'])

    expect(panel.getByRole('checkbox', { name: 'AI' }).getAttribute('aria-checked')).toBe('true')
  })

  it('leaves an unselected parent unchecked', () => {
    const { panel } = renderSkills()

    expect(panel.getByRole('checkbox', { name: 'AI' }).getAttribute('aria-checked')).toBe('false')
  })

  it('toggles one subcategory’s raw values on its row', () => {
    const { onCategory, panel } = renderSkills()

    fireEvent.click(panel.getByRole('button', { name: 'Science & research' }))
    fireEvent.click(panel.getByRole('checkbox', { name: 'Science' }))

    expect(onCategory).toHaveBeenCalledWith(['science'])
  })

  it('selects every raw key behind a merged category', () => {
    const { onCategory, panel } = renderSkills()

    fireEvent.click(panel.getByRole('button', { name: 'Shopping' }))
    fireEvent.click(panel.getByRole('checkbox', { name: 'E-commerce' }))

    expect(onCategory).toHaveBeenCalledWith(['ecommerce', 'e-commerce'])
  })

  it('filters to a flat list with the parent name underneath, and clears without losing selections', () => {
    const { onCategory, panel } = renderSkills(skillsCategories, ['science'])

    fireEvent.change(screen.getByRole('textbox', { name: 'Search categories' }), {
      target: { value: 'robotics' }
    })

    expect(panel.getByRole('checkbox', { name: 'Robotics' })).toBeTruthy()
    expect(panel.getByRole('checkbox', { name: 'Robotics Simulation' })).toBeTruthy()
    expect(panel.getAllByText('Science & research')).toHaveLength(2)
    expect(onCategory).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: 'Clear search' }))
    expect((screen.getByRole('textbox', { name: 'Search categories' }) as HTMLInputElement).value).toBe('')
    expect(panel.getByRole('checkbox', { name: 'Science & research' }).getAttribute('aria-checked')).toBe('mixed')
    expect(onCategory).not.toHaveBeenCalled()
  })

  it('shows the no-match copy and clears the search back to groups', () => {
    const { panel } = renderSkills()

    fireEvent.change(screen.getByRole('textbox', { name: 'Search categories' }), { target: { value: 'zzz' } })
    expect(panel.getByText('No categories match “zzz”.')).toBeTruthy()

    fireEvent.click(panel.getByText('Clear search'))
    expect(panel.getByRole('checkbox', { name: 'AI' })).toBeTruthy()
  })

  it('shows a drilled merged category as checked across its folded keys', () => {
    const { onCategory, panel } = renderSkills(skillsCategories, ['ecommerce', 'e-commerce'])

    fireEvent.click(panel.getByRole('button', { name: 'Shopping' }))
    const box = panel.getByRole('checkbox', { name: 'E-commerce' })

    expect(box.getAttribute('aria-checked')).toBe('true')
    fireEvent.click(box)
    expect(onCategory).toHaveBeenCalledWith(['ecommerce', 'e-commerce'])
  })

  it('counts one merged category in the active filter badge', () => {
    renderSkills(skillsCategories, ['ecommerce', 'e-commerce'])

    expect(screen.getByRole('button', { name: 'Filters · 1' })).toBeTruthy()
  })

  it('expands or collapses a parent from its label and count', () => {
    const { panel } = renderSkills()

    const parentRow = panel.getByText('Science & research').closest('div')!
    expect(panel.getByText('Science & research').closest('button')?.querySelector('button')).toBeNull()

    fireEvent.click(panel.getByText('Science & research'))
    expect(panel.getByRole('checkbox', { name: 'Science' })).toBeTruthy()
    expect(panel.getByRole('button', { name: 'Science & research' }).getAttribute('aria-expanded')).toBe('true')
    expect(panel.getByText('605').closest('button')).toBe(panel.getByText('Science & research').closest('button'))
    expect(panel.getByText('605').closest('div')).toBe(parentRow)

    fireEvent.click(panel.getByText('Science & research'))
    expect(panel.queryByRole('checkbox', { name: 'Science' })).toBeNull()
  })

  it('uses logical start alignment for grouped and flat rows', () => {
    const { panel } = renderSkills()

    fireEvent.click(panel.getByRole('button', { name: 'Science & research' }))
    const subcategory = panel.getByRole('checkbox', { name: 'Science' })
    expect(subcategory.className).toContain('text-start')
    expect(subcategory.className).not.toContain('text-left')

    fireEvent.change(screen.getByRole('textbox', { name: 'Search categories' }), {
      target: { value: 'robotics' }
    })
    const searchRow = panel.getByRole('checkbox', { name: 'Robotics' })
    expect(searchRow.className).toContain('text-start')
    expect(searchRow.className).not.toContain('text-left')
  })

  it('leaves the classic skills category group on its chips', () => {
    $shellChoice.set(false)

    try {
      const { panel } = renderSkills()

      expect(screen.queryByRole('textbox', { name: 'Search categories' })).toBeNull()
      expect(panel.queryByRole('checkbox')).toBeNull()
      expect(panel.getByRole('button', { name: 'Science' })).toBeTruthy()
    } finally {
      $shellChoice.set(true)
    }
  })

  it('opens and closes a parent with ArrowRight and ArrowLeft', () => {
    const { panel } = renderSkills()
    const chevron = panel.getByRole('button', { name: 'Science & research' })

    expect(chevron.getAttribute('aria-expanded')).toBe('false')
    fireEvent.keyDown(chevron, { key: 'ArrowRight' })
    expect(chevron.getAttribute('aria-expanded')).toBe('true')
    fireEvent.keyDown(chevron, { key: 'ArrowLeft' })
    expect(chevron.getAttribute('aria-expanded')).toBe('false')
  })

  it('stays on chips at ten options, below the grouping threshold', () => {
    const categories = Array.from(
      { length: 10 },
      (_, index) => [`extra-${index}`, { label: `Extra ${index}`, count: 1 }] as const
    )

    const { panel } = renderSkills(categories)

    expect(screen.queryByRole('textbox', { name: 'Search categories' })).toBeNull()
    expect(panel.queryByRole('checkbox')).toBeNull()
    expect(panel.getByRole('button', { name: 'Extra 0' })).toBeTruthy()
  })
})

describe('plugins category group stays untouched', () => {
  it('keeps nine chips and no category search', () => {
    const categories = Array.from(
      { length: 9 },
      (_, index) => [`cat-${index}`, { label: `cat-${index}`, count: 1 }] as const
    )

    render(
      <CatalogFilterBar
        actions={null}
        categories={categories}
        facets={EMPTY_FACETS}
        kind="plugins"
        onCategory={vi.fn()}
        onClear={vi.fn()}
        onInstalled={vi.fn()}
        onLocked={vi.fn()}
        onSource={vi.fn()}
        onTag={vi.fn()}
        onUpdates={vi.fn()}
        resultCount={0}
        sortControl={null}
        sources={[]}
        tags={[]}
        updateCount={0}
      />
    )
    fireEvent.click(screen.getByRole('button', { name: /^filters/i }))

    expect(screen.queryByRole('button', { name: 'Locked' })).toBeNull()
    expect(screen.queryByRole('textbox', { name: 'Search categories' })).toBeNull()
    expect(screen.queryByRole('checkbox', { name: 'AI' })).toBeNull()
  })
})

describe('registered source labels on the redesigned toolbar', () => {
  const sourceId = 'plugin.0123456789abcdef.team'

  it('names a registered source by its provider label in the constraint chip and the facet picker', () => {
    render(
      <CatalogToolbar
        categories={[]}
        facets={{ ...EMPTY_FACETS, sources: [sourceId] }}
        installedCount={0}
        kind="skills"
        onCategory={vi.fn()}
        onClear={vi.fn()}
        onClearSort={vi.fn()}
        onInstalled={vi.fn()}
        onSource={vi.fn()}
        onTag={vi.fn()}
        onUpdates={vi.fn()}
        resultCount={0}
        sortActive={false}
        sortLabel="Relevance"
        sortMenu={null}
        sourceLabels={{ [sourceId]: 'Team skills' }}
        sources={[sourceId, 'official']}
        tags={[]}
        updateCount={0}
      />
    )

    expect(screen.getByRole('button', { name: 'Remove: Team skills' })).toBeTruthy()
    expect(screen.queryByText(sourceId)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /^filters/i }))
    expect(screen.getByRole('button', { name: 'Team skills', pressed: true })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Official', pressed: false })).toBeTruthy()
  })
})
