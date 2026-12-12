import { describe, expect, it } from 'vitest'

import { highlightToHtml } from './highlight-engine'

const colored = (html: string) => (html.match(/<span style="[^"]*color:/g) ?? []).length

describe('highlightToHtml language fallbacks', () => {
  it.each([
    ['dotenv', '# api\nAPI_KEY="abc"\nURL=https://x.test/$API_KEY'],
    ['env', 'export DEBUG=1 # on'],
    ['fish', 'function greet\n  echo "hi $USER"\nend'],
    ['ini', '[core]\neditor = "vim"\nretries = 3'],
    ['conf', '[server]\nport = 8080']
  ])('colors %s through the closest grammar the lexer has', (language, code) => {
    const html = highlightToHtml(language, code)

    expect(colored(html)).toBeGreaterThan(code.split('\n').length)
    expect(html.replace(/<[^>]+>/g, '').replace(/&quot;/g, '"')).toBe(code)
  })

  it('renders a language with no grammar and no fallback as plain lines', () => {
    const html = highlightToHtml('bibtex', '@article{key,\n  title={T}\n}')

    expect(html.match(/<span class="line">/g)).toHaveLength(3)
    expect(html.replace(/<[^>]+>/g, '')).toBe('@article{key,\n  title={T}\n}')
  })
})
