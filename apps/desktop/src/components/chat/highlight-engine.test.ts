import { describe, expect, it } from 'vitest'

import { shikiLanguageForFilename } from '@/lib/markdown-code'

import { highlightDualTokens, highlightToHtml, highlightTokens } from './highlight-engine'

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
    ['deploy.fish', 'set -x PATH $HOME/bin $PATH']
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

// One element per token: a library or base64 asset packed into one line would mount hundreds of thousands
// of elements in a single line box and freeze the renderer.
describe('a very long line', () => {
  const long = `const a = [${'"b", '.repeat(20_000)}]`
  const code = `let x = 1\n${long}\nlet y = 2`

  it('keeps a bounded number of colored tokens and all of its text', () => {
    for (const lines of [highlightDualTokens(code, 'javascript').tokens, highlightTokens(code, 'javascript', 'github-dark-dimmed')]) {
      expect(lines).toHaveLength(3)
      expect(lines[1]!.length).toBeLessThanOrEqual(1_001)
      expect(lines.map(line => line.map(token => token.content).join('')).join('\n')).toBe(code)
    }
  })

  it('still colors its start and the lines around it', () => {
    const [before, middle, after] = highlightToHtml('javascript', code).split('\n')

    expect(colored(before!)).toBeGreaterThan(1)
    expect(colored(middle!)).toBeGreaterThan(100)
    expect(colored(after!)).toBeGreaterThan(1)
  })
})
