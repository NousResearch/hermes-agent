// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { SourceView } from './preview-file'

afterEach(cleanup)

const TEXT = `short\n\n${'a long paragraph '.repeat(40)}\nlast`

function show(filePath: string, language: string) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SourceView filePath={filePath} language={language} text={TEXT} />
    </I18nProvider>
  ).container
}

describe('file preview word wrap', () => {
  it.each([
    ['/tmp/goal.txt', 'text'],
    ['/tmp/notes.md', 'markdown']
  ])('%s wraps, with each line number in the same row as its line', (filePath, language) => {
    const rows = [...show(filePath, language).querySelectorAll('[data-find-row-start]')]

    expect(rows.map(row => row.textContent!.trimEnd())).toEqual(TEXT.split('\n').map(line => line.trimEnd()))
    expect(rows.map(row => row.previousElementSibling!.textContent)).toEqual(['1', '2', '3', '4'])
    expect(rows[2]!.querySelector('pre')!.className).toContain('whitespace-break-spaces')
  })

  it('code keeps one unwrapped block that scrolls sideways', () => {
    const container = show('/tmp/app.ts', 'typescript')

    expect(container.querySelectorAll('[data-find-row-start]')).toHaveLength(1)
    expect(container.querySelector('.whitespace-break-spaces')).toBeNull()
  })
})
