import { describe, expect, it } from 'vitest'

import {
  isLikelyProseCodeBlock,
  isLikelyProseFence,
  isLikelyStructuredText,
  sanitizeLanguageTag
} from './markdown-code'
import { preprocessMarkdown } from './markdown-preprocess'

// The heuristics stop early and resume across streaming flushes. These are the
// plain full-scan originals; the two must agree on every input, because a flip
// strips or keeps the fence around a user's code.

const NON_CODE_FENCE_LANGUAGES = new Set(['', 'text', 'plain', 'plaintext', 'md', 'markdown'])

const COMMON_CODE_LANGUAGES = new Set([
  'bash',
  'c',
  'cpp',
  'css',
  'diff',
  'go',
  'html',
  'java',
  'javascript',
  'js',
  'json',
  'jsx',
  'markdown',
  'md',
  'php',
  'python',
  'py',
  'ruby',
  'rust',
  'rs',
  'sh',
  'sql',
  'swift',
  'tsx',
  'ts',
  'typescript',
  'xml',
  'yaml',
  'yml'
])

function proseLineCount(body: string): number {
  return body.split('\n').filter(line => {
    const trimmed = line.trim()

    return Boolean(trimmed) && /^[A-Za-z0-9"'`*-]/.test(trimmed)
  }).length
}

const CODE_SIGNAL_RE = [
  /(^|\s)(const|let|var|function|class|import|export|return|if|for|while|switch)\b/gim,
  /=>|==|===|!=|!==|\{|\}|;|<\/?[a-z][^>]*>/gi,
  /^\s*(#include|SELECT|INSERT|UPDATE|DELETE|CREATE|DROP)\b/gim
]

function codeSignalCount(body: string): number {
  return CODE_SIGNAL_RE.reduce((total, pattern) => total + (body.match(pattern)?.length ?? 0), 0)
}

function codeSignals(body: string) {
  const trimmed = body.trim()
  const markdownSignals = (trimmed.match(/\*\*[^*]+\*\*/g) || []).length + (trimmed.match(/`[^`\n]+`/g) || []).length

  return {
    bulletLines: (trimmed.match(/^\s*[-*]\s+\S+/gm) || []).length,
    codeSignals: codeSignalCount(trimmed),
    hasMarkdown: markdownSignals > 0,
    proseLines: proseLineCount(trimmed),
    trimmed,
    urlLines: (trimmed.match(/^\s*https?:\/\/\S+\s*$/gim) || []).length
  }
}

const SENTENCE_PUNCTUATION_RE = /[.!?](?:\s|$)/
const CONFIG_SEPARATOR_LINE_RE = /^[A-Za-z0-9_][\w.-]*\s*[:=]\s*\S/
const CONFIG_KEY_RE = /^[A-Za-z0-9_][\w.-]*$/

function isConfigDirectiveLine(line: string): boolean {
  const trimmed = line.trim()

  if (CONFIG_SEPARATOR_LINE_RE.test(trimmed)) {
    return true
  }

  const tokens = trimmed.split(/\s+/)

  return tokens.length >= 2 && tokens.length <= 3 && CONFIG_KEY_RE.test(tokens[0])
}

function oracleStructured(body: string): boolean {
  const lines = body.split('\n').filter(line => line.trim())

  if (lines.length < 2) {
    return false
  }

  if (lines.some(line => /^\s+\S/.test(line))) {
    return true
  }

  if (lines.some(line => SENTENCE_PUNCTUATION_RE.test(line.trim()))) {
    return false
  }

  const configLines = lines.filter(line => isConfigDirectiveLine(line)).length

  return configLines >= Math.max(2, Math.ceil(lines.length * 0.6))
}

function oracleFence(info: string, body: string): boolean {
  const trimmedInfo = info.trim()
  const rawInfo = trimmedInfo.toLowerCase()
  const language = sanitizeLanguageTag(info)
  const infoToken = trimmedInfo.split(/\s+/, 1)[0] || ''
  const hasInfoTail = Boolean(trimmedInfo) && trimmedInfo !== infoToken

  if (/^[-*+]\s/.test(rawInfo) || /^https?:\/\//.test(rawInfo)) {
    return true
  }

  const signals = codeSignals(body)

  if (!signals.trimmed) {
    return false
  }

  if (
    hasInfoTail &&
    signals.codeSignals <= 2 &&
    (signals.proseLines >= 2 || signals.bulletLines >= 1 || signals.urlLines >= 1)
  ) {
    return true
  }

  if (!NON_CODE_FENCE_LANGUAGES.has(language)) {
    return false
  }

  if (oracleStructured(body)) {
    return false
  }

  return (
    (signals.bulletLines >= 2 && signals.hasMarkdown && signals.codeSignals <= 2) ||
    (signals.proseLines >= 3 && signals.codeSignals === 0)
  )
}

function oracleCodeBlock(language: string | undefined, code: string | undefined): boolean {
  const cleanLanguage = sanitizeLanguageTag(language || '')
  const signals = codeSignals(code || '')

  if (!signals.trimmed || signals.codeSignals >= 3) {
    return false
  }

  if (signals.bulletLines >= 1 && (signals.hasMarkdown || signals.proseLines >= 2)) {
    return true
  }

  if (oracleStructured(code || '')) {
    return false
  }

  if (NON_CODE_FENCE_LANGUAGES.has(cleanLanguage)) {
    return signals.proseLines >= 3 && signals.codeSignals === 0
  }

  return !COMMON_CODE_LANGUAGES.has(cleanLanguage) && signals.proseLines >= 2 && signals.codeSignals <= 1
}

const INFOS = [
  '',
  'text',
  'TEXT',
  'plain',
  'md',
  'markdown',
  'ts',
  'typescript',
  'python title="a.py"',
  'text some words',
  'ts:src/a.ts',
  'heads',
  'heads up now',
  '- item',
  '* [x] done',
  'https://example.com',
  '  text  ',
  'a-language-tag-that-is-too-long'
]

const BODIES = [
  '',
  '   \n\t\n',
  'one line',
  'one\ntwo\nthree',
  'one.\ntwo.\nthree.',
  'const a = 1\nconst b = 2;\nreturn a',
  'if you go\nwhile it rains\nfor a walk',
  'plain prose here\nmore words follow on\nlet me know',
  'uses { braces\nand } closes\nand ends here',
  'a => b\nplain\nplain',
  '- one\n- two\n- three',
  '- **one**\n- two\n- three',
  '- `one`\n* two',
  '-\n\nnot a bullet but the regex crosses lines',
  '- **bold\nacross lines** end\n- next',
  '**not closed\nplain text\nmore text',
  'before <div\nclass="x"> after\nplain\nplain',
  '<b>x</b> plain\nplain\nplain',
  '<unclosed tag\nplain words here\nmore plain words',
  'https://example.com\nplain',
  '  https://example.com  \n\nother words go here',
  'see https://example.com\nfor more\nthanks',
  'Host a\nPort 22\nUser b',
  'Host a\n    Port 22\n    User b.',
  'API_KEY=abc\nPORT=8080\nDEBUG=true',
  'key: value\nother: value\na sentence with many words in it',
  'key: value\nother: value.\nthird: value',
  '\tindented\nplain',
  '    all indented\n    all indented',
  'SELECT * FROM t\nWHERE x\nplain',
  'select a colour\ncreate a thing\ndrop it here',
  '#include <stdio.h>\nint main',
  '```\ninner fence\n```\nafter it all',
  '~~~\ntilde inner\n~~~',
  '`a`\n`b`\n`c`',
  'windows\r\nline endings\r\nin here\r\n',
  'nbsp\u00a0start\n\u00a0indented by nbsp\nplain',
  'unicode\u2028separator\n- bullet **b**\n- c',
  '日本語の文章です\nもう一行\nさらに一行',
  '"quoted"\n\'single\'\n*star',
  '1. first\n2. second\n3. third',
  'trailing blank lines\nplain\nplain\n\n\n',
  '\n\n\nleading blank lines\nplain\nplain',
  '== x ==\n!== y',
  'classy words\nimporting goods\nexported wares',
  'Dr. Smith went\nto the shop\nand came back',
  '| a | b |\n|---|---|\n| 1 | 2 |'
]

function expectSame(info: string, body: string) {
  const seen = { body, info }

  expect({ ...seen, is: isLikelyProseFence(info, body) }).toEqual({ ...seen, is: oracleFence(info, body) })
  expect({ ...seen, is: isLikelyProseCodeBlock(info, body) }).toEqual({ ...seen, is: oracleCodeBlock(info, body) })
  expect({ ...seen, is: isLikelyStructuredText(body) }).toEqual({ ...seen, is: oracleStructured(body) })
}

// Deterministic PRNG so failures reproduce.
function mulberry32(seed: number) {
  let a = seed

  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

describe('fence heuristics agree with a full scan', () => {
  it(`on every info string with every body (${INFOS.length * BODIES.length} cases)`, () => {
    for (const info of INFOS) {
      for (const body of BODIES) {
        expectSame(info, body)
      }
    }
  })

  it('at every character of a streamed fence, with several fences interleaved', () => {
    const fences = BODIES.map((body, index) => ({
      body: `${body}\n${BODIES[(index + 7) % BODIES.length]}`,
      info: INFOS[index % INFOS.length]
    }))
    const longest = Math.max(...fences.map(fence => fence.body.length))

    for (let group = 0; group < fences.length; group += 6) {
      for (let end = 0; end <= longest; end += 1) {
        for (const { body, info } of fences.slice(group, group + 6)) {
          expectSame(info, body.slice(0, end))
        }
      }
    }
  })

  it('on seeded random documents, streamed in random chunks', () => {
    const words = BODIES.flatMap(body => body.split(/(\s)/)).concat([
      '\n',
      '\n',
      '  ',
      '**',
      '`',
      '<a',
      '>',
      '- ',
      ': ',
      '. ',
      'if ',
      ';'
    ])

    for (let seed = 1; seed <= 60; seed += 1) {
      const rand = mulberry32(seed)
      const info = INFOS[Math.floor(rand() * INFOS.length)]
      let body = ''

      for (let step = 0; step < 60; step += 1) {
        for (let n = Math.floor(rand() * 4); n >= 0; n -= 1) {
          body += words[Math.floor(rand() * words.length)]
        }

        expectSame(info, body)
      }
    }
  })

  // The calls as the transcript makes them: marker, indentation and nesting
  // decide which body and info reach the heuristics.
  it('keeps the fence decision across marker styles while a reply streams', () => {
    const code = 'const a = 1\nconst b = 2;\nexport { a, b }'
    const prose = 'This is a sentence.\nHere is another one.\nAnd a third one.'

    for (const [open, close] of [
      ['```', '```'],
      ['````', '````'],
      ['~~~', '~~~'],
      ['~~~~', '~~~~'],
      ['  ```', '  ```']
    ]) {
      const inner = `Before.\n\n${open}ts\n${code}\n${close}\n\n${open}text\n${prose}\n${close}\n\nAfter.`

      for (let end = 0; end <= inner.length; end += 1) {
        preprocessMarkdown(inner.slice(0, end))
      }

      const done = preprocessMarkdown(inner)

      expect(done).toContain(code)
      expect(done).toMatch(/(`{3,}|~{3,})ts/)
      expect(done).not.toMatch(/(`{3,}|~{3,})text/)
    }
  })
})
