import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { parseCatalog } from './catalog-data'
import { CatalogDetail } from './catalog-detail'

const PIN = 'a'.repeat(40)
const OLD = 'b'.repeat(40)

afterEach(cleanup)

/** A feed row as apps/docs/scripts/extract-plugins.py emits it. */
const row = (name: string, components?: unknown) => ({
  name,
  tier: 'community',
  repo: `https://github.com/example/${name}`,
  sha: PIN,
  description: `${name} does things.`,
  capabilities: { providesHooks: ['pre_tool_call'] },
  ...(components === undefined ? {} : { components })
})

const bundle = {
  sha: PIN,
  current: true,
  skills: [
    {
      name: 'triage',
      path: 'skills/triage/SKILL.md',
      summary: 'Sort incoming issues.',
      previewUrl: `https://raw.githubusercontent.com/example/bundle/${PIN}/skills/triage/SKILL.md`
    },
    { name: 'release-notes', path: 'skills/release-notes/SKILL.md', summary: '', previewUrl: '' }
  ],
  hooks: ['pre_tool_call'],
  mcpServers: null,
  rules: null
}

function renderDetail(feedRow: object) {
  const [entry] = parseCatalog('plugins', [feedRow])

  return render(
    <CatalogDetail
      action={<button type="button">Install</button>}
      dialog={false}
      entry={entry}
      kind="plugins"
      related={[]}
    />
  ).container
}

let view: HTMLElement

const kind = (label: string) => view.querySelector(`[data-catalog-component-kind="${label}"]`)

describe('plugin contents before install', () => {
  it('lists two skills and a hook from the feed alone, and keeps unlisted kinds unknown, not empty', () => {
    view = renderDetail(row('bundle', bundle))

    expect(screen.getByText('triage')).toBeTruthy()
    expect(screen.getByText('release-notes')).toBeTruthy()
    expect(screen.getByText('Sort incoming issues.')).toBeTruthy()
    expect(kind('Skills')?.getAttribute('data-state')).toBe('listed')
    expect(kind('Hooks')?.getAttribute('data-state')).toBe('listed')
    expect(kind('MCP servers')?.getAttribute('data-state')).toBe('unknown')
    expect(kind('Rules')?.getAttribute('data-state')).toBe('unknown')
    // The listed hook shows once, in the inventory, not again in the capability lists.
    expect(screen.getAllByText('pre_tool_call')).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Install' })).toBeTruthy()
  })

  it('says a listing without an inventory is unknown', () => {
    view = renderDetail(row('plain'))

    expect(view.querySelector('[data-catalog-components]')?.getAttribute('data-catalog-components')).toBe('unknown')
    expect(screen.getByText(/unknown, not none/)).toBeTruthy()
  })

  it('an explicit empty list reads as none', () => {
    view = renderDetail(row('hookless', { ...bundle, hooks: [] }))

    expect(kind('Hooks')?.getAttribute('data-state')).toBe('none')
  })

  it('holds Install while the listed contents describe an older commit, until the change is reviewed', () => {
    // The feed's own `current` is ignored: only the listed commit vs. the pin decides.
    renderDetail(row('moved', { ...bundle, sha: OLD, current: true }))

    expect(screen.queryByRole('button', { name: 'Install' })).toBeNull()
    expect(screen.getByText('Review changes first')).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Compare the changes' }).getAttribute('href')).toBe(
      `https://github.com/example/moved/compare/${OLD}...${PIN}`
    )

    fireEvent.click(screen.getByRole('checkbox'))

    expect(screen.getByRole('button', { name: 'Install' })).toBeTruthy()
  })
})
