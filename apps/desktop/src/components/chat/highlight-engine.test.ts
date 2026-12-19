import { describe, expect, it } from 'vitest'

import { shikiLanguageForFilename } from '@/lib/markdown-code'

import { highlightToHtml } from './highlight-engine'

const colored = (html: string) => (html.match(/<span style="[^"]*color:/g) ?? []).length

describe('highlightToHtml language fallbacks', () => {
  it.each([
    ['dotenv', '# api\nAPI_KEY="abc"\nURL=https://x.test/$API_KEY'],
    ['env', 'export DEBUG=1 # on'],
    ['fish', 'function greet\n  echo "hi $USER"\nend'],
    ['ini', '[core]\neditor = "vim"\nretries = 3'],
    ['cfg', '[flake8]\nmax-line-length = 100']
  ])('colors %s through the closest grammar the lexer has', (language, code) => {
    const html = highlightToHtml(language, code)

    expect(colored(html)).toBeGreaterThan(code.split('\n').length)
    expect(html.replace(/<[^>]+>/g, '').replace(/&quot;/g, '"')).toBe(code)
  })

  it.each([
    ['setup.cfg', '[metadata]\nname = demo'],
    ['config.ini', '[core]\neditor = vim'],
    ['deploy.fish', 'set -x PATH $HOME/bin $PATH'],
    ['changes.diff', '@@ -1 +1 @@\n-previous\n+updated'],
    ['changes.patch', '@@ -1 +1 @@\n-previous\n+updated']
  ])('colors %s in previews and edit diffs, which resolve the language by file name', (path, code) => {
    const language = shikiLanguageForFilename(path)

    expect(language).not.toBe('')
    expect(colored(highlightToHtml(language, code))).toBeGreaterThan(1)
  })

  it('renders a language with no grammar and no fallback as plain lines', () => {
    const html = highlightToHtml('bibtex', '@article{key,\n  title={T}\n}')

    expect(html.match(/<span class="line">/g)).toHaveLength(3)
    expect(html.replace(/<[^>]+>/g, '')).toBe('@article{key,\n  title={T}\n}')
  })
})
