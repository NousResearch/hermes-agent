import { describe, expect, it } from 'vitest'

import { resolveTypedAddress } from './preview-address'

const search = (text: string) => `https://duckduckgo.com/?q=${encodeURIComponent(text)}`
const opened = (host: string) => (host === 'devbox' ? 'http://devbox' : host === 'wiki' ? 'https://wiki' : null)

describe('resolveTypedAddress', () => {
  it.each([
    'best pizza near me',
    'weather',
    'is example.com down?',
    'example.com?',
    'what is localhost:3000',
    'c++',
    'node:fs',
    'node.js',
    'index.html',
    'about: the film',
    '16:9',
    '3.14',
    '24/7',
    'tcp/ip',
    'e.g',
    'wait...',
    'me@example.com',
    'mailto:me@example.com',
    '://broken',
    '東京の天気'
  ])('searches for %s', text => {
    expect(resolveTypedAddress(`  ${text} `, opened)).toEqual({ search: true, url: search(text) })
  })

  it.each([
    // A scheme the user typed is always respected.
    ['https://192.168.1.20:3000', 'https://192.168.1.20:3000'],
    ['http://example.com/a b', 'http://example.com/a b'],
    ['https://example.com/?', 'https://example.com/?'],
    ['about:blank', 'about:blank'],
    ['file:///etc/hosts', 'file:///etc/hosts'],
    // Public hosts.
    ['example.com', 'https://example.com'],
    ['example.com/a?b=c', 'https://example.com/a?b=c'],
    ['example.com:8443', 'https://example.com:8443'],
    ['münchen.de', 'https://münchen.de'],
    ['8.8.8.8', 'https://8.8.8.8'],
    ['172.32.0.1', 'https://172.32.0.1'],
    ['node.js/docs', 'https://node.js/docs'],
    // Hosts only this network answers.
    ['localhost', 'http://localhost'],
    ['app.localhost:3000', 'http://app.localhost:3000'],
    ['127.0.0.1:8080/app', 'http://127.0.0.1:8080/app'],
    ['[::1]:5173', 'http://[::1]:5173'],
    ['192.168.1.20:3000', 'http://192.168.1.20:3000'],
    ['10.1.2.3', 'http://10.1.2.3'],
    ['172.16.0.4', 'http://172.16.0.4'],
    ['172.31.9.9:81/x', 'http://172.31.9.9:81/x'],
    ['100.101.102.103:9119', 'http://100.101.102.103:9119'],
    ['nas.local:8080', 'http://nas.local:8080'],
    ['devbox:5173', 'http://devbox:5173'],
    ['router/', 'http://router/'],
    // A bare word is a host once it has been opened as one.
    ['devbox', 'http://devbox'],
    ['wiki', 'https://wiki'],
    ['wiki/page', 'https://wiki/page'],
    // A sign-in goes to its host, never to the search site.
    ['ada:hunter2@nas', 'http://ada:hunter2@nas']
  ])('opens %s', (text, url) => {
    expect(resolveTypedAddress(text, opened)).toEqual({ search: false, url })
  })

  it.each([
    '',
    '  ',
    'http://',
    'javascript:alert(1)',
    'JavaScript: alert(document.cookie) now',
    'java\tscript:alert(1)',
    '\u0001javascript:alert(1)',
    'view-source:javascript:alert(1)',
    'data:text/html,<b>hi there</b>'
  ])('neither opens nor searches for %j', text => {
    expect(resolveTypedAddress(text, opened)).toBeNull()
  })
})
