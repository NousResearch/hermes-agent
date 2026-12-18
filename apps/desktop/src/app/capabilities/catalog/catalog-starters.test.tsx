// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { parseCatalog } from './catalog-data'
import { CatalogDetail } from './catalog-detail'

afterEach(cleanup)

const feedRow = {
  name: 'meshy',
  description: 'Text and image to 3D models.',
  repo: 'https://github.com/NousResearch/hermes-meshy',
  sha: '38fe0fb53eff98d477f807432e965429e665ca33',
  tier: 'official',
  // An older or hand-edited feed: only short single lines survive, at most three.
  starterPrompts: ['Make a low-poly ceramic teapot', 'two\nlines', 'x'.repeat(241), 'Rig it', 'Animate it', 'Fourth']
}

it('counts a starter by characters, as the catalog validator does, so an emoji at the limit survives', () => {
  const atLimit = `${'x'.repeat(239)}🎵`
  const [row] = parseCatalog('plugins', [{ ...feedRow, starterPrompts: [atLimit, `${atLimit}x`] }])

  expect(row.starterPrompts).toEqual([atLimit])
})

const [entry] = parseCatalog('plugins', [feedRow])

const renderDetail = (starters?: Parameters<typeof CatalogDetail>[0]['starters']) =>
  render(<CatalogDetail dialog={false} entry={entry} kind="plugins" related={[]} starters={starters} />)

it.each([
  ['checking', 'Checking whether meshy is installed.'],
  ['uninstalled', 'meshy isn’t installed.'],
  ['off', 'meshy is turned off for this agent.']
] as const)(
  'a %s plugin still offers its starters, says why it would not work yet, and only stages the draft',
  (readiness, note) => {
    const onChoose = vi.fn()
    const { container } = renderDetail({ prompts: entry.starterPrompts ?? [], readiness, onChoose })

    expect(screen.getByText(/Try asking/)).toBeTruthy()
    expect(container.querySelector('[data-starter-readiness]')?.textContent).toContain(note)
    const prompts = [...container.querySelectorAll('[data-starter-prompt]')].map(node => node.textContent)
    expect(prompts).toEqual(['Make a low-poly ceramic teapot', 'Rig it', 'Animate it'])

    fireEvent.click(screen.getByText('Make a low-poly ceramic teapot'))

    // The prompt text is handed over verbatim; installing or enabling is not this section's to do.
    expect(onChoose).toHaveBeenCalledExactlyOnceWith('Make a low-poly ceramic teapot')
  }
)

it('shows no starters where the surface cannot open a chat, or for an entry without any', () => {
  expect(renderDetail().container.querySelector('[data-catalog-starters]')).toBeNull()
  cleanup()

  const [plain] = parseCatalog('plugins', [{ ...feedRow, starterPrompts: undefined }])
  const { container } = render(
    <CatalogDetail
      dialog={false}
      entry={plain}
      kind="plugins"
      related={[]}
      starters={{ prompts: plain.starterPrompts ?? [], readiness: 'ready', onChoose: vi.fn() }}
    />
  )
  expect(container.querySelector('[data-catalog-starters]')).toBeNull()
})
