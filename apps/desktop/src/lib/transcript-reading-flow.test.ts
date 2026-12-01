import { strFromU8, unzipSync } from 'fflate'
import remarkGfm from 'remark-gfm'
import remarkParse from 'remark-parse'
import { unified } from 'unified'
import { describe, expect, it } from 'vitest'

import { DEFAULT_TRANSCRIPT_OPTIONS, type TranscriptDocument } from './transcript-document'
import { renderTranscript } from './transcript-render'

const transcript: TranscriptDocument = {
  version: 1,
  session_id: 'fictional-session',
  title: 'Fictional transcript: library opening hours',
  exported_at: '2026-12-01T15:10:00Z',
  options: { ...DEFAULT_TRANSCRIPT_OPTIONS, include_tools: true, include_reasoning: true },
  warnings: [],
  messages: [
    { role: 'user', speaker: 'User', text: 'When does the library open on Saturday?' },
    {
      role: 'assistant', speaker: 'Hermes', timestamp: '2026-12-01T15:02:00Z',
      text: 'I’ll check the Saturday schedule.', reasoning: 'Check the library calendar for weekend hours.',
      tool_calls: [
        { id: 'call-1', name: 'lookup', arguments: '{\n  "calendar": "weekend"\n}' },
        { id: 'call-2', name: 'lookup', arguments: '{"calendar":"holiday"}' }
      ]
    },
    { role: 'tool', speaker: 'lookup', timestamp: '2026-12-01T15:02:01Z', tool_call_id: 'call-1', text: 'Saturday: 10:00–16:00' },
    { role: 'user', speaker: 'User', text: 'Is there a holiday exception?' },
    { role: 'tool', speaker: 'lookup', timestamp: '2026-12-01T15:02:02Z', tool_call_id: 'call-2', text: 'No holiday closure listed.' },
    { role: 'assistant', speaker: 'Hermes', text: 'It opens at 10:00 a.m. Saturday.' }
  ]
}

const xml = new DOMParser()
const word = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
const odf = 'urn:oasis:names:tc:opendocument:xmlns:text:1.0'
const firstCall = 'Tool: lookup · Call 1'
const secondCall = 'Tool: lookup · Call 2'
const matched = 'Saturday: 10:00–16:00'
const delayed = 'No holiday closure listed.'

function office(format: 'docx' | 'odt', name: string, doc = transcript): Document {
  const out = renderTranscript(doc, format)
  const parts = unzipSync(Uint8Array.from(atob(out.content), c => c.charCodeAt(0)))

  return xml.parseFromString(strFromU8(parts[name]), 'application/xml')
}

it('HTML puts calls and adjacent results into one named activity section without moving delayed results', () => {
  const page = xml.parseFromString(renderTranscript(transcript, 'html').content, 'text/html')
  const section = page.querySelector('article > section[aria-label="Tool activity"]')!
  expect(section).not.toBeNull()
  expect([...section.querySelectorAll('summary')].map(node => node.textContent)).toEqual([firstCall, secondCall, 'Tool result'])
  expect(section.textContent).toContain(matched)
  expect(section.textContent).not.toContain(delayed)
  expect(section.querySelector('article.tool time')!.textContent).toBe('2026-12-01T15:02:01Z')
  const turns = [...page.querySelectorAll('main > article')]
  expect(turns[2].textContent).toContain('Is there a holiday exception?')
  expect(turns[3].textContent).toContain(delayed)
  expect(turns[3].textContent).toContain('Result for assistant turn 2, call 2')
  expect(turns[4].textContent).toContain('It opens at 10:00 a.m. Saturday.')
})

it('Markdown keeps tool arguments and the matched output in one parsed activity quote', () => {
  const parse = unified().use(remarkParse).use(remarkGfm)
  const tree = parse.parse(renderTranscript(transcript, 'md').content)
  const blocks = tree.children.map(node => transcriptNode(node))
  const activity = blocks.find(block => block.includes('Tool activity'))!
  expect(activity).toBeDefined()
  expect(activity).toContain('"type":"blockquote"')

  for (const text of [firstCall, secondCall, 'weekend', 'holiday', matched]) {
    expect(activity).toContain(text)
  }

  expect(activity).not.toContain(delayed)
  expect(blocks.findIndex(block => block.includes('Is there a holiday exception?'))).toBeLessThan(blocks.findIndex(block => block.includes(delayed)))
  expect(blocks.at(-1)).toContain('It opens at 10:00 a.m. Saturday.')
})

it('retains literal call arguments stored on a grouped tool result', () => {
  const result = { ...transcript.messages[2], tool_calls: [{ name: 'followup', arguments: 'nested <payload>' }] }
  const sample = { ...transcript, messages: [transcript.messages[1], result] }
  const tree = unified().use(remarkParse).use(remarkGfm).parse(renderTranscript(sample, 'md').content)
  const activity = tree.children.find(node => node.type === 'blockquote' && transcriptNode(node).includes('Tool activity'))
  const content = transcriptNode(activity)

  expect(content).toContain(matched)
  expect(content).toContain('Tool: followup')
  expect(content).toContain('nested &lt;payload&gt;')
  expect(content.indexOf(matched)).toBeLessThan(content.indexOf('nested &lt;payload&gt;'))
})

function transcriptNode(node: unknown): string {
  return JSON.stringify(node, (key, value: unknown) => key === 'position' ? undefined : value)
}

const noResult = { ...transcript, messages: transcript.messages.slice(0, 2) }

describe('static Office headings', () => {
  it('Word puts even calls without a result under one Tool activity heading', () => {
    const doc = office('docx', 'word/document.xml', noResult)
    const rows = [...doc.getElementsByTagNameNS(word, 'p')]
    const lookup = (text: string) => rows.find(row => row.textContent === text)
    const style = (row: Element | undefined) => row?.getElementsByTagNameNS(word, 'pStyle')[0]?.getAttributeNS(word, 'val')
    expect(style(lookup('Tool activity'))).toBe('Heading2')
    expect(style(lookup(firstCall))).toBe('Heading3')
    expect(rows.indexOf(lookup('Reply')!)).toBeLessThan(rows.indexOf(lookup('Tool activity')!))
  })

  it('ODT separates the reply from reasoning and nests calls under Tool activity', () => {
    const doc = office('odt', 'content.xml', noResult)
    const headings = [...doc.getElementsByTagNameNS(odf, 'h')]
    expect(headings.slice(-5).map(heading => [heading.textContent, heading.getAttributeNS(odf, 'outline-level')])).toEqual([
      ['Reasoning', '3'], ['Reply', '3'], ['Tool activity', '3'], [firstCall, '4'], [secondCall, '4']
    ])
  })
})

it('JSON lists reasoning before reply and calls but preserves every stored field and row', () => {
  const out = renderTranscript(transcript, 'json').content
  const parsed = JSON.parse(out) as TranscriptDocument
  expect(parsed).toEqual(transcript)
  expect(Object.keys(parsed.messages[1])).toEqual(['role', 'speaker', 'timestamp', 'reasoning', 'text', 'tool_calls'])
  expect(out.endsWith('\n')).toBe(true)
})
