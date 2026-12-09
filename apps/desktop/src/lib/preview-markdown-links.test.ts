// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import {
  findPreviewHeading,
  isPreviewFileHref,
  noteDirectory,
  previewHeadingSlug,
  rehypePreviewHeadingIds,
  remarkPreviewFileLinks
} from './preview-markdown-links'

describe('previewHeadingSlug', () => {
  it('matches the GitHub slug a generated table of contents links to', () => {
    expect(previewHeadingSlug('Managed Tiered KV Cache')).toBe('managed-tiered-kv-cache')
    expect(previewHeadingSlug('  Hello, World!  ')).toBe('hello-world')
    expect(previewHeadingSlug('a -- b')).toBe('a-b')
  })

  it('slugs composed and decomposed spellings alike', () => {
    const composed = '\u30D3'
    const decomposed = '\u30D2\u3099'

    expect(previewHeadingSlug(decomposed)).toBe(previewHeadingSlug(composed))
  })
})

describe('rehypePreviewHeadingIds', () => {
  const heading = (tagName: string, text: string) => ({
    children: [{ type: 'text', value: text }],
    properties: {},
    tagName,
    type: 'element'
  })

  it('stamps ids and numbers duplicates', () => {
    const tree = {
      children: [heading('h2', 'Setup'), heading('h3', 'Setup'), heading('h2', '!!!'), heading('p', 'Setup')],
      type: 'root'
    }

    rehypePreviewHeadingIds()(tree)

    const [first, second, empty, paragraph] = tree.children

    expect(first.properties).toEqual({ id: 'setup' })
    expect(second.properties).toEqual({ id: 'setup-1' })
    expect(empty.properties).toEqual({})
    expect(paragraph.properties).toEqual({})
  })
})

describe('remarkPreviewFileLinks', () => {
  const link = (url: string) => ({ children: [], type: 'link', url })

  it('wraps file links in the preview hash and leaves web and anchor links alone', () => {
    const tree = {
      children: [
        link('../other.md'),
        link('../other.md#todo'),
        link('notes.xyz#backup.xyz'),
        link('/abs/note.md'),
        link('file:///tmp/a.md'),
        link('https://example.com'),
        link('mailto:a@b.c'),
        link('#heading'),
        link('www.example.com'),
        link('//cdn.example.com/x')
      ],
      type: 'root'
    }

    remarkPreviewFileLinks()(tree)

    expect(tree.children.map(node => node.url)).toEqual([
      `#preview/${encodeURIComponent('../other.md')}`,
      `#preview/${encodeURIComponent('../other.md')}`,
      `#preview/${encodeURIComponent('notes.xyz#backup.xyz')}`,
      `#preview/${encodeURIComponent('/abs/note.md')}`,
      `#preview/${encodeURIComponent('file:///tmp/a.md')}`,
      'https://example.com',
      'mailto:a@b.c',
      '#heading',
      'www.example.com',
      '//cdn.example.com/x'
    ])
  })

  it('classifies hrefs and rejects remote network, UNC, control-char, and oversized targets', () => {
    for (const valid of ['notes/a.md', 'C:\\notes\\a.md', 'file:///tmp/a.md', 'file:///C:/docs/a.md']) {
      expect(isPreviewFileHref(valid)).toBe(true)
    }

    for (const rejected of [
      '',
      '#heading',
      'javascript:alert(1)',
      'www.example.com',
      '//cdn.example.com/a.md',
      String.raw`\\server\share\a.md`,
      String.raw`\windows\a.md`,
      String.raw`/\server/share/a.md`,
      String.raw`\/server/share/a.md`,
      '/%2f/server/a.md',
      '/%5c/server/a.md',
      '/docs/..//archive/guide.md',
      '/docs/%2e%2e//evil.com/a.md',
      'file://server/share/a.md',
      'file://localhost/tmp/a.md',
      'file:////server/share/a.md',
      'file:///%2f/server/a.md',
      'file:///%5c/server/a.md',
      '\u00a0//server/share/a.md',
      '\u00a0notes/a.md',
      '\u00ad//server/share/a.md',
      '\u180e//server/share/a.md',
      '\u200b//server/share/a.md',
      '\u200bnotes/a.md',
      '\u200bfile://server/share/a.md',
      '\u200bhttps://example.com/a.md',
      '\u200bjavascript:alert(1)',
      '\u200bwww.example.com',
      '\u200b#heading',
      '\u202e//server/share/a.md',
      '\u2066notes/a.md',
      '\ufefffile://server/share/a.md',
      '\ufeffnotes/a.md',
      'notes/\ta.md',
      `${'a'.repeat(4097)}.md`
    ]) {
      expect(isPreviewFileHref(rejected), rejected).toBe(false)
    }
  })

  it('rewrites same-tree linkReference nodes without mutating shared definitions used by images', () => {
    const tree = {
      children: [
        {
          children: [{ type: 'text', value: 'Guide' }],
          identifier: 'doc',
          type: 'linkReference'
        },
        {
          identifier: 'doc',
          type: 'imageReference'
        },
        {
          identifier: 'doc',
          title: 'Sibling guide',
          type: 'definition',
          url: '../guide.md#intro'
        }
      ],
      type: 'root'
    }

    remarkPreviewFileLinks()(tree)

    expect(tree.children[0]).toEqual({
      children: [{ type: 'text', value: 'Guide' }],
      title: 'Sibling guide',
      type: 'link',
      url: `#preview/${encodeURIComponent('../guide.md')}`
    })
    expect(tree.children[1]).toEqual({ identifier: 'doc', type: 'imageReference' })
    expect(tree.children[2]).toEqual({
      identifier: 'doc',
      title: 'Sibling guide',
      type: 'definition',
      url: '../guide.md#intro'
    })
  })

  it('honors an empty first definition per CommonMark 4.7 instead of falling through to a later definition', () => {
    const tree = {
      children: [
        {
          children: [{ type: 'text', value: 'Empty' }],
          identifier: 'doc',
          type: 'linkReference'
        },
        {
          identifier: 'doc',
          type: 'definition',
          url: ''
        },
        {
          identifier: 'doc',
          type: 'definition',
          url: '../secret.md'
        }
      ],
      type: 'root'
    }

    remarkPreviewFileLinks()(tree)

    expect(tree.children[0]).toEqual({
      children: [{ type: 'text', value: 'Empty' }],
      identifier: 'doc',
      type: 'linkReference'
    })
  })
})

describe('noteDirectory', () => {
  it('returns the directory the note lives in', () => {
    expect(noteDirectory('/vault/notes/index.md')).toBe('/vault/notes')
    expect(noteDirectory('/index.md')).toBe('/')
    expect(noteDirectory('C:\\vault\\index.md')).toBe('C:\\vault')
    expect(noteDirectory('index.md')).toBeUndefined()
    expect(noteDirectory(undefined)).toBeUndefined()
  })
})

describe('findPreviewHeading', () => {
  it('finds a heading by id, by re-slugged text, and across Unicode normalization', () => {
    const root = document.createElement('div')

    root.innerHTML = `<h2 id="setup">Setup</h2><h2 id="${previewHeadingSlug('\u30D3')}">ビ</h2>`

    expect(findPreviewHeading(root, 'setup')?.textContent).toBe('Setup')
    expect(findPreviewHeading(root, 'Setup')?.textContent).toBe('Setup')
    expect(findPreviewHeading(root, encodeURIComponent('\u30D2\u3099'))?.textContent).toBe('ビ')
    expect(findPreviewHeading(root, 'missing')).toBeNull()
  })
})
