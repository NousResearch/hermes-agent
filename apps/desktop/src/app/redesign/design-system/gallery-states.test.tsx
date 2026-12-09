// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { GALLERY } from './registry'
import type { GalleryExample } from './registry/types'

afterEach(cleanup)

function entry(title: string) {
  const found = GALLERY.find(item => item.title === title)

  if (!found) {
    throw new Error(`no gallery entry ${title}`)
  }

  return found
}

/** Mounts an example as its own component, as the gallery page does, so its hooks are its own. */
function Example({ example }: { example: GalleryExample }) {
  const Specimen = example.render

  return <Specimen />
}

function renderExamples(title: string, only?: (label: string) => boolean) {
  const examples = entry(title).examples.filter(example => !only || only(example.label))

  return render(
    <div data-page-surface="">
      {examples.map(example => (
        <Example example={example} key={example.label} />
      ))}
    </div>
  ).container
}

const attrs = (root: Element, selector: string, name: string) =>
  [...root.querySelectorAll(selector)].map(el => el.getAttribute(name))

describe('design system gallery: badges, alerts, keycaps and fields', () => {
  it('shows every Badge variant with the hook the redesign paints it by', () => {
    const page = renderExamples('Badge', label => !label.startsWith('size'))

    expect(attrs(page, "[data-slot='badge']", 'data-variant')).toEqual([
      'default',
      'muted',
      'success',
      'warn',
      'destructive',
      'outline',
      'solid'
    ])
  })

  it('shows every Alert variant, each carrying its own variant hook', () => {
    const page = renderExamples('Alert')

    expect(attrs(page, "[data-slot='alert']", 'data-variant')).toEqual(['default', 'warning', 'success', 'destructive'])
  })

  it('shows every Kbd variant with its variant hook', () => {
    const page = renderExamples('Kbd', label => !label.startsWith('size') && !label.startsWith('Kbd'))

    expect(attrs(page, "[data-slot='kbd']", 'data-variant')).toEqual(['default', 'ghost', 'capturing', 'inverted'])
  })

  it('shows each field size for Input and Select, and an invalid state for Input, Textarea and Select', () => {
    for (const title of ['Input', 'Select']) {
      const page = renderExamples(title, label => label.startsWith('size'))
      const sizes = attrs(page, "[data-field-size]:not([data-field='bare'])", 'data-field-size')

      expect(sizes, title).toEqual(['xs', 'sm', 'default', 'lg'])
    }

    for (const title of ['Input', 'Textarea', 'Select']) {
      const page = renderExamples(title, label => label === 'invalid')

      expect(page.querySelector("[aria-invalid='true']"), title).toBeTruthy()
    }
  })

  it('no longer lists the keycap, badge, alert and field rows as still to unify', () => {
    const design = readFileSync(resolve(process.cwd(), 'DESIGN.md'), 'utf8')
    const section = design.split('### Still to unify')[1]?.split('\n### ')[0] ?? ''
    const rows = [...section.matchAll(/^\| (U\d+) \|/gm)].map(match => match[1])

    expect(rows.length).toBeGreaterThan(0)
    expect(rows).not.toContain('U9')
    expect(rows).not.toContain('U21')
    expect(rows).not.toContain('U22')
    expect(rows).not.toContain('U23')
  })
})
