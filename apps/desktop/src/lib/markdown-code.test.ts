import { describe, expect, it } from 'vitest'

import { isLikelyProseCodeBlock, isLikelyProseFence, isLikelyStructuredText, isTextDiagram } from './markdown-code'

describe('isTextDiagram', () => {
  it.each([
    [undefined, '周一 ███ 3\n周二 █████ 5'],
    ['text', 'A  ### 3\nB  ##### 5'],
    ['txt', 'Input\n  │\n  ▼\nProcess\n  │\n  ▼\nOutput'],
    ['txt', 'Input\n  ┌──┴──┐\n  ▼     ▼\n  A     B'],
    ['console', 'src\n├── app\n└── tests'],
    ['plaintext', '┌──────┐\n│ Name │\n└──────┘']
  ])('recognizes diagrams in %s fences', (language, body) => {
    expect(isTextDiagram(language, body)).toBe(true)
  })

  it.each([
    ['python', 'print("A ███ 3")\nprint("B █████ 5")'],
    ['console', 'Downloading ███ 30%\nDownloading █████ 50%'],
    ['text', '### Chapter 1\n### Chapter 2'],
    ['txt', 'Start\n  ▼\nEnd'],
    ['', 'INFO connected\nWARN slow\nINFO finished']
  ])('leaves code, logs and isolated symbols folded in %s fences', (language, body) => {
    expect(isTextDiagram(language, body)).toBe(false)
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
