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
    'node.js',
    'index.html',
    'about: the film',
    '3.14',
    '24/7',
    'tcp/ip',
    'e.g',
    'wait...',
    'what is node.js?',
    'node.js?',
    'tcp/ip?',
    'localhost:3000 not working',
    '192.168.1.1 admin page',
    'note: buy milk',
    'tel: how to call abroad',
    '東京の天気',
    'C#',
    "rock'n'roll",
    'AT&T',
    'wi-fi',
    'really?!',
    '1/2',
    'and/or/both',
    'MM/DD/YYYY',
    '24/7/365',
    'CI/CD/CT',
    // A leading word makes a search, as in every browser.
    'open /home/ada/salary.xlsx',
    'check ~/keys/id_rsa',
    'open C:\\Users\\ada\\salary.xlsx',
    'open //nas.local/private/report',
    'see intranet/reset?token=abc',
    'open devbox:3000/notes?token=abc',
    'see intranet/reset-password/abc123def456',
    'otp otpauth:totp/x',
    'run javascript:alert(1)'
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
    ['ada:hunter2@nas', 'http://ada:hunter2@nas'],
    ['ada:example@nas.local:8080/notes?', 'http://ada:example@nas.local:8080/notes?'],
    ['user:fake@dev:8080/?', 'http://user:fake@dev:8080/?'],
    ['token123@nas.local:8080/private', 'http://token123@nas.local:8080/private'],
    ['ada@example.com/inbox', 'https://ada@example.com/inbox'],
    // Without a scheme, but nothing else is missing.
    ['//nas.local:8080/report?token=example123', 'http://nas.local:8080/report?token=example123'],
    ['//localhost:5173/?access_token=fake', 'http://localhost:5173/?access_token=fake'],
    ['//example.com/a?', 'https://example.com/a?'],
    // A host with a port, path or query is an address, `?` at the end included.
    ['127.1:5173/notes?token=test', 'http://127.1:5173/notes?token=test'],
    ['localhost:8080/path?token=abc?', 'http://localhost:8080/path?token=abc?'],
    ['localhost:8080?', 'http://localhost:8080?'],
    ['localhost?', 'http://localhost?'],
    ['devbox:8080/notes?', 'http://devbox:8080/notes?'],
    ['10.1.2.3?', 'http://10.1.2.3?'],
    ['nas.local:8080/#/reports?', 'http://nas.local:8080/#/reports?'],
    ['example.com/pricing?', 'https://example.com/pricing?'],
    ['intranet/reset?token=abc', 'http://intranet/reset?token=abc'],
    ['localhost:3000/my file', 'http://localhost:3000/my file'],
    ['example.com/s?q=my secret', 'https://example.com/s?q=my secret'],
    // Not plainly words, so an address, even on a host nobody opened before.
    ['me@example.com', 'https://me@example.com'],
    ['intranet/reset-password/abc123def456', 'http://intranet/reset-password/abc123def456'],
    ['devbox/#access_token=secret123', 'http://devbox/#access_token=secret123'],
    ['devbox#access_token=secret123', 'http://devbox#access_token=secret123'],
    ['intranet/#secret123', 'http://intranet/#secret123'],
    ['devbox/reset?secret', 'http://devbox/reset?secret'],
    ['nas?secret', 'http://nas?secret'],
    ['nas#secret', 'http://nas#secret'],
    ['a/b/c/d', 'http://a/b/c/d'],
    ['intranet/a_b', 'http://intranet/a_b'],
    ['intranet/team/', 'http://intranet/team/'],
    ['127.1/admin/reports/2026', 'http://127.1/admin/reports/2026']
  ])('opens %s', (text, url) => {
    expect(resolveTypedAddress(text, opened)).toEqual({ search: false, url })
  })

  it.each([
    '',
    '  ',
    'http://',
    '://broken',
    'postgresql://test:sample@db.internal:5432/db',
    'jdbc:postgresql://test:sample@db/x',
    'ssh://ada@nas.local',
    's3://bucket/key?',
    'see https://nas.local/x?token=abc',
    'mailto:me@example.com',
    'tel:5551234',
    'magnet:?xt=urn:btih:abc',
    'otpauth:totp/x?secret=abc',
    'git@github.com:ada/private.git',
    'ada:my pass@nas.local',
    'ada:hunter2@',
    'ada:p/w@nas.local:8080',
    'git clone ada:hunter2@nas.local/repo',
    '//not a host',
    '\\\\nas\\share\\salary.xlsx',
    'C:\\Users\\ada\\salary.xlsx',
    '/home/ada/salary.xlsx',
    'vscode:extension/ms-python.python',
    'spotify:track:4uLU6hMCjMI75M1A2tKUQC',
    'node:fs',
    '16:9',
    '16:9?',
    '4:3/16:9',
    '24/7/365/1',
    'password=hunter2',
    'my_secret',
    '@ada',
    '~/keys/id_rsa',
    '../private/notes',
    '/home/ada/my salary.xlsx',
    'C:\\Users\\ada\\my salary.xlsx',
    'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJhZGEifQ.c2lnbmF0dXJlLWZvci1hLXRlc3Q3',
    'mail me@example.com',
    'meet at 10:30 with ada@example.com',
    'login ada:my pass@nas.local',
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
