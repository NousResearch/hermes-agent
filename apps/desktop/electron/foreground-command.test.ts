import { execFile } from 'node:child_process'

import { afterEach, expect, test, vi } from 'vitest'

import { commandName, readForegroundCommand } from './foreground-command'

vi.mock('node:child_process', async original => ({ ...(await original<object>()), execFile: vi.fn() }))

afterEach(() => vi.unstubAllGlobals())

test.each([
  ['npm run dev', ['npm run dev']],
  ['npm run test:unit', ['node', '/usr/lib/node_modules/npm/bin/npm-cli.js', 'run', 'test:unit', '--', '--key', 'SECRET']],
  ['pnpm dev', ['node', '/opt/pnpm/bin/pnpm.cjs', 'dev']],
  ['vite', ['node', '/repo/node_modules/.bin/vite', '--port', '5173']],
  ['python3 app.py', ['python3', '-u', './src/app.py', 'SECRET']],
  ['python3 -m http.server', ['python3', '-m', 'http.server', '8123']],
  ['python3.12 app.py', ['python3.12', 'app.py']],
  ['ruby3.2 app.rb', ['ruby3.2', 'app.rb']],
  ['pip3.12 list', ['python3', '/usr/bin/pip3.12', 'list']],
  ['bash', ['-bash']],
  ['tail notes.log', ['tail', '-n', '50', '-f', '/var/log/notes.log']],
  ['vim my notes.md', ['vim', 'my notes.md']],
  ['vim 2024', ['vim', '2024']],
  ['man crontab', ['man', '5', 'crontab']],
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
  // A rewritten title: one string, whatever it starts with and wherever it sits.
  ['tool', ['/usr/bin/tool --url https://me:pw@host/SECRET']],
  ['tool', ['/usr/bin/tool --flag SECRET', 'extra']],
  ['sudo', ['sudo', '/usr/bin/tool --flag SECRET']],
  ['ssh', ['/usr/bin/ssh --token=a@SECRET']],
  ['ssh', ['ssh', '-i/home/me/.ssh/SECRET@id_rsa', 'nas']],
  // Free text, and options that take a value in one program only.
  ['hermes', ['hermes', 'SECRET']],
  ['make', ['make', 'correct SECRET']],
  ['git compose', ['git', 'compose', 'SECRET']],
  ['php', ['php', '-B', 'SECRET', 'x.php']],
  ['lua', ['lua', '-l', 'SECRET', 'app.lua']],
  ['nano', ['nano', '-X', 'SECRET', 'notes.md']],
  ['man', ['man', '-R', 'SECRET', 'ls']],
  ['vim', ['vim', '+SECRET', 'notes.md']],
  ['evil[31m', ['/bin/ev\u001bil[31m\u202e']]
])('shows no argument that could be a secret, and no control characters: %s', (name, argv) => {
  expect(commandName(argv)).toBe(name)
})

test('names each macOS process from its own `ps` answer, however quickly it follows the last one', async () => {
  vi.stubGlobal('process', { ...process, platform: 'darwin' })
  const framework = '/opt/homebrew/Frameworks/Python.framework/Versions/3.13/Resources/Python.app/Contents/MacOS/Python'
  const commands: Record<number, string> = { 11: 'node a.js', 12: 'node b.js', 13: `${framework} -m http.server 8123` }
  const pty = { pid: 10, process: 'node' }
  let front = 11
  vi.mocked(execFile).mockImplementation(((_file: string, args: string[], _options: object, done: (...answer: unknown[]) => void) =>
    done(null, args.includes('tpgid=') ? `   ${front}\n` : `${commands[Number(args.at(-1))]}\n`)) as never)

  expect(await readForegroundCommand(pty)).toBe('node a.js')
  front = 12
  expect(await readForegroundCommand(pty)).toBe('node b.js')
  front = 13
  expect(await readForegroundCommand(pty)).toBe('python3 -m http.server')
  front = pty.pid
  expect(await readForegroundCommand(pty)).toBeNull()
})
