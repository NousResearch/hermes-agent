import { expect, test } from 'vitest'

import { commandName } from './foreground-command'

test.each([
  ['npm run dev', ['npm run dev']],
  ['npm run test:unit', ['node', '/usr/lib/node_modules/npm/bin/npm-cli.js', 'run', 'test:unit', '--', '--key', 'SECRET']],
  ['pnpm dev', ['node', '/opt/pnpm/bin/pnpm.cjs', 'dev']],
  ['vite', ['node', '/repo/node_modules/.bin/vite', '--port', '5173']],
  ['python3 app.py', ['python3', '-u', './src/app.py', 'SECRET']],
  ['python3 -m http.server', ['python3', '-m', 'http.server', '8123']],
  ['bash', ['-bash']],
  ['tail notes.log', ['tail', '-n', '50', '-f', '/var/log/notes.log']],
  ['vim my notes.md', ['vim', 'my notes.md']],
  ['docker compose up', ['docker', 'compose', 'up']],
  ['ssh nas', ['ssh', 'me@nas']],
  ['sudo vim hosts', ['sudo', 'vim', '/etc/hosts']]
])('names a command by what it runs: %s', (name, argv) => {
  expect(commandName(argv)).toBe(name)
})

test.each([
  ['mysql', ['mysql', '-pSECRET', 'SECRET']],
  ['curl', ['curl', '-H', 'Authorization: Bearer SECRET', 'https://me:SECRET@host/SECRET']],
  ['deploy.sh', ['/opt/deploy.sh', 'SECRET']],
  ['git', ['git', '-c', 'http.extraHeader=SECRET', 'fetch']],
  ['git clone', ['git', 'clone', 'https://me:SECRET@host/repo']],
  ['make', ['make', 'TOKEN=a/SECRET']],
  ['npx', ['npx', '--token', 'SECRET', 'tool']],
  ['python3', ['python3', '-c', 'SECRET']],
  ['node', ['node', '-r', 'SECRET', 'app.js']],
  ['vim', ['vim', '-c', 'SECRET', 'notes.md']],
  ['sudo', ['sudo', '-u', 'SECRET', 'vim']],
  ['psql', ['psql postgres://me:SECRET@host/db']],
  ['evil[31m', ['/bin/ev\u001bil[31m\u202e']]
])('shows no argument that could be a secret, and no control characters: %s', (name, argv) => {
  expect(commandName(argv)).toBe(name)
})
