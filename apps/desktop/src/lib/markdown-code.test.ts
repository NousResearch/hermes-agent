import { describe, expect, it } from 'vitest'

import {
  isLikelyProseCodeBlock,
  isLikelyProseFence,
  isLikelyStructuredText,
  shikiLanguageForFilename,
  wrapsLongLines
} from './markdown-code'

describe('wrapsLongLines', () => {
  it('keeps long lines of an environment file on screen, as before it had colours', () => {
    expect(['.env.example', 'notes.txt', 'app.ts'].map(name => wrapsLongLines(shikiLanguageForFilename(name)))).toEqual([true, true, false])
  })
})

describe('shikiLanguageForFilename', () => {
  it('highlights dotenv files and their variants, but not look-alike names', () => {
    const cases: Array<[string, string]> = [
      ['.env', 'dotenv'],
      ['/repo/.env.local', 'dotenv'],
      ['C:\\app\\.env.production', 'dotenv'],
      ['.env-sample', 'dotenv'],
      ['config/production.env', 'dotenv'],
      ['.envrc', 'bash'],
      ['.env.json', 'json'],
      ['.environment', ''],
      ['.envoy', ''],
      ['notes.local', ''],
      ['bin/csh', ''],
      ['src/app.ts', 'typescript']
    ]

    expect(cases.map(([path]) => [path, shikiLanguageForFilename(path)])).toEqual(cases)
  })
})

describe('isLikelyProseCodeBlock', () => {
  it('detects prose that Streamdown mislabels as an unknown language', () => {
    expect(
      isLikelyProseCodeBlock(
        'heads',
        [
          '- Pure white (`#ffffff`), roughness 0.55, no emissive',
          '- Black wireframe edges at 35% opacity',
          '',
          'Want the bunny gone, or want me to keep riffing on it?'
        ].join('\n')
      )
    ).toBe(true)
  })

  it('keeps real code blocks', () => {
    expect(isLikelyProseCodeBlock('ts', 'const value = { bunny: true };\nreturn value')).toBe(false)
  })

  it('keeps a code-language fence whose lines start with "- " (#164657)', () => {
    expect(isLikelyProseCodeBlock('python', ['Решено:', '- первый пункт', '- второй пункт'].join('\n'))).toBe(false)
    expect(isLikelyProseCodeBlock('yaml', ['Steps:', '- install deps', '- run build'].join('\n'))).toBe(false)
  })

  it('still unwraps a markdown-tagged bullet list', () => {
    expect(isLikelyProseCodeBlock('markdown', ['Notes:', '- **one** thing', '- another'].join('\n'))).toBe(true)
  })

  it('keeps an SSH config block fenced (regression: rendered as flat prose)', () => {
    const ssh = ['Host 192.168.0.159', '    HostName 192.168.0.159', '    User teknium', '    Port 22'].join('\n')

    expect(isLikelyProseCodeBlock('', ssh)).toBe(false)
    expect(isLikelyProseCodeBlock('text', ssh)).toBe(false)
  })

  it('keeps a flat key-value config fenced', () => {
    expect(isLikelyProseCodeBlock('', ['Host myserver', 'User teknium', 'Port 22'].join('\n'))).toBe(false)
  })

  it('keeps an .env-style dump fenced', () => {
    expect(isLikelyProseCodeBlock('', ['API_KEY=abc123', 'PORT=8080', 'DEBUG=true'].join('\n'))).toBe(false)
  })
})

describe('isLikelyStructuredText', () => {
  it('does NOT flag prose without a config shape', () => {
    expect(
      isLikelyStructuredText(
        ['the quick brown fox jumps', 'over the lazy sleeping dog', 'while the sun sets slowly'].join('\n')
      )
    ).toBe(false)
  })

  it('ignores single-line blocks', () => {
    expect(isLikelyStructuredText('Port 22')).toBe(false)
  })
})

describe('isLikelyProseFence', () => {
  it('keeps an SSH config block fenced', () => {
    const ssh = ['Host 192.168.0.159', '    HostName 192.168.0.159', '    User teknium', '    Port 22'].join('\n')

    expect(isLikelyProseFence('', ssh)).toBe(false)
    expect(isLikelyProseFence('text', ssh)).toBe(false)
  })

  it('still unwraps a plain-language paragraph fence', () => {
    expect(
      isLikelyProseFence(
        '',
        [
          'This is the first sentence of a paragraph.',
          'Here is a second line that continues the thought.',
          'And a third concluding line follows here.'
        ].join('\n')
      )
    ).toBe(true)
  })
})
