import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { describe, expect, test, vi } from 'vitest'

import { SshConnection } from './ssh-connection'
import { createChildLineStream, createSshLineChannel, MAX_LINE_BYTES, type RemoteLineStream } from './ssh-line-channel'

// A fake ssh child: stdout/stderr are streams the test writes; stdin collects what was sent.
function fakeChild() {
  const child: any = new EventEmitter()
  child.stdout = new PassThrough()
  child.stderr = new PassThrough()
  child.stdin = new PassThrough()
  child.sent = [] as string[]
  child.stdin.setEncoding('utf8')
  child.stdin.on('data', (chunk: string) => child.sent.push(...chunk.split('\n').filter(Boolean)))
  child.killed = false
  child.kill = vi.fn(() => {
    child.killed = true
    child.emit('close', null)
  })
  child.exit = (code: number) => child.emit('close', code)

  return child
}

const tick = () => new Promise(resolve => setTimeout(resolve, 5))

// A scripted `tickets --serve`: hello on open, then one reply per request.
function scriptedStream(opts: { hello?: any; reply?: (req: any) => any } = {}) {
  const child = fakeChild()
  const stream = createChildLineStream(child)
  const hello = opts.hello ?? { type: 'hello', protocol: 1, endpoint: { instance_id: 'i1' } }
  setTimeout(() => child.stdout.write(`${JSON.stringify(hello)}\n`), 1)
  child.stdin.on('data', (chunk: string) => {
    for (const line of chunk.split('\n').filter(Boolean)) {
      const req = JSON.parse(line)
      const reply = opts.reply ? opts.reply(req) : { id: req.id, ok: true, ticket: `t-${req.purpose}-${req.id}` }

      if (reply !== undefined) {
        child.stdout.write(`${JSON.stringify(reply)}\n`)
      }
    }
  })

  return { child, stream }
}

describe('createChildLineStream', () => {
  test('splits stdout into lines across chunks and CRLF, and writes lines to stdin', async () => {
    const child = fakeChild()
    const stream = createChildLineStream(child)
    const lines: string[] = []
    stream.onLine(line => lines.push(line))
    child.stdout.write('{"a":')
    child.stdout.write('1}\r\n{"b":2}\n\n{"c"')
    await tick()
    expect(lines).toEqual(['{"a":1}', '{"b":2}'])
    stream.write('{"x":1}')
    await tick()
    expect(child.sent).toEqual(['{"x":1}'])
  })

  test('reports close once with the stderr tail, and refuses writes afterwards', async () => {
    const child = fakeChild()
    const stream = createChildLineStream(child)
    const closes: any[] = []
    stream.onClose(info => closes.push(info))
    child.stderr.write('hermes: error: argument\n')
    await tick()
    child.exit(2)
    child.exit(2)
    expect(closes).toEqual([{ code: 2, stderr: 'hermes: error: argument' }])
    expect(() => stream.write('x')).toThrow('closed')
    // A listener added after close still hears it.
    const late: any[] = []
    stream.onClose(info => late.push(info))
    expect(late).toHaveLength(1)
  })

  test('an over-long line ends the stream', async () => {
    const child = fakeChild()
    const stream = createChildLineStream(child)
    const closes: any[] = []
    stream.onClose(info => closes.push(info))
    child.stdout.write('x'.repeat(MAX_LINE_BYTES + 10))
    await tick()
    // stdin was ended; the fake exits when asked to stop.
    child.exit(0)
    expect(closes[0].stderr).toContain('exceeded')
  })

  test('close() ends stdin and kills a command that does not exit', async () => {
    vi.useFakeTimers()

    try {
      const child = fakeChild()
      const stream = createChildLineStream(child)
      const done = stream.close()
      await vi.advanceTimersByTimeAsync(2000)
      await done
      expect(child.kill).toHaveBeenCalledWith('SIGTERM')
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('createSshLineChannel', () => {
  test('opens lazily, waits for hello, and correlates replies by id', async () => {
    const opened: any[] = []

    const channel = createSshLineChannel({
      open: () => {
        const s = scriptedStream({ reply: req => ({ id: req.id, ok: true, ticket: req.purpose }) })
        opened.push(s)

        return s.stream
      }
    })

    expect(opened).toHaveLength(0)
    expect((await channel.hello()).protocol).toBe(1)
    const [a, b] = await Promise.all([channel.request({ purpose: 'native-http' }), channel.request({ purpose: 'interactive' })])
    expect([a.ticket, b.ticket]).toEqual(['native-http', 'interactive'])
    expect(opened).toHaveLength(1)
    expect(channel.generation).toBe(1)
    await channel.close()
  })

  test('out-of-order replies reach their own request', async () => {
    let held: any[] = []
    let child: any

    const channel = createSshLineChannel({
      open: () => {
        const s = scriptedStream({ reply: req => { held.push(req) } })
        child = s.child

        return s.stream
      }
    })

    const first = channel.request({ purpose: 'native-http' })
    const second = channel.request({ purpose: 'interactive' })
    await tick()
    await tick()
    expect(held).toHaveLength(2)
    child.stdout.write(`${JSON.stringify({ id: held[1].id, ok: true, ticket: 'two' })}\n`)
    child.stdout.write(`${JSON.stringify({ id: held[0].id, ok: true, ticket: 'one' })}\n`)
    expect((await first).ticket).toBe('one')
    expect((await second).ticket).toBe('two')
    held = []
    await channel.close()
  })

  test('a dropped command rejects pending requests, and the next request reopens it', async () => {
    const children: any[] = []

    const channel = createSshLineChannel({
      open: () => {
        const s = scriptedStream({ reply: req => (children.length === 1 ? undefined : { id: req.id, ok: true, ticket: 'again' }) })
        children.push(s.child)

        return s.stream
      }
    })

    const pending = channel.request({ purpose: 'native-http' })
    await tick()
    await tick()
    children[0].stderr.write('Connection to box closed by remote host.\n')
    await tick()
    children[0].exit(255)
    await expect(pending).rejects.toMatchObject({ kind: 'line-channel-closed', message: expect.stringContaining('closed by remote host') })

    const reply = await channel.request({ purpose: 'native-http' })
    expect(reply.ticket).toBe('again')
    expect(children).toHaveLength(2)
    expect(channel.generation).toBe(2)
    await channel.close()
  })

  test('a request that outlives its bound fails and ends the stream so the next one reopens', async () => {
    const children: any[] = []

    const channel = createSshLineChannel({
      requestTimeoutMs: 30,
      open: () => {
        const s = scriptedStream({ reply: req => (children.length === 1 ? undefined : { id: req.id, ok: true }) })
        children.push(s.child)

        return s.stream
      }
    })

    await expect(channel.request({ purpose: 'x' })).rejects.toMatchObject({ kind: 'line-channel-timeout' })
    children[0].exit(0)
    expect((await channel.request({ purpose: 'x' })).ok).toBe(true)
    expect(children).toHaveLength(2)
    await channel.close()
  })

  test('a hello the caller refuses fails the open and closes that stream', async () => {
    let child: any

    const channel = createSshLineChannel({
      onHello: hello => {
        if (hello.endpoint?.instance_id !== 'expected') {
          throw Object.assign(new Error('another gateway'), { kind: 'gateway-changed' })
        }
      },
      open: () => {
        const s = scriptedStream()
        child = s.child

        return s.stream
      }
    })

    await expect(channel.request({ purpose: 'x' })).rejects.toMatchObject({ kind: 'gateway-changed' })
    await tick()
    child.exit(0)
    await channel.close()
  })

  test('no hello in time and a non-JSON hello both fail', async () => {
    const silent = createSshLineChannel({
      helloTimeoutMs: 20,
      open: () => {
        const child = fakeChild()
        child.stdin.on('finish', () => child.exit(0))

        return createChildLineStream(child)
      }
    })

    await expect(silent.hello()).rejects.toMatchObject({ kind: 'line-channel-timeout' })

    const garbled = createSshLineChannel({
      open: () => {
        const child = fakeChild()
        child.stdin.on('finish', () => child.exit(0))
        setTimeout(() => child.stdout.write('usage: hermes\n'), 1)

        return createChildLineStream(child)
      }
    })

    await expect(garbled.hello()).rejects.toMatchObject({ kind: 'line-channel-protocol' })
  })

  test('close() rejects pending requests and refuses new ones without reopening', async () => {
    let opens = 0

    const channel = createSshLineChannel({
      open: () => {
        opens += 1
        const s = scriptedStream({ reply: () => undefined })
        s.child.stdin.on('finish', () => s.child.exit(0))

        return s.stream
      }
    })

    const pending = channel.request({ purpose: 'x' })
    await tick()
    await channel.close()
    await expect(pending).rejects.toThrow('closed')
    await expect(channel.request({ purpose: 'x' })).rejects.toThrow('closed')
    expect(opens).toBe(1)
  })
})

describe('SshConnection.openLines', () => {
  test('a command that ends on a browser check does not pass on its one-time link', async () => {
    const child = fakeChild()
    const conn: any = new SshConnection({ host: 'box', user: 'me' }, { spawnFn: () => child, mux: false })
    const pending = createSshLineChannel({ open: () => conn.openLines('hermes gateway tickets --serve --json') }).request({ purpose: 'native-http' })
    await tick()
    child.stderr.write('To authenticate, visit: https://login.tailscale.com/a/example-one-time-check\n')
    await tick()
    child.exit(255)
    const error: Error = await pending.then(() => new Error('answered'), reason => reason)
    expect(error.message).toContain('To authenticate, visit')
    expect(error.message).not.toContain('example-one-time-check')
  })

  test('spawns one exec over the control path, login-shell wrapped on a POSIX remote, and close() ends it', async () => {
    const child = fakeChild()
    child.stdin.on('finish', () => child.exit(0))
    const calls: any[] = []

    const spawnFn = vi.fn((command: string, args: string[], options: any) => {
      calls.push({ command, args, options })

      return child
    })

    const conn: any = new SshConnection({ host: 'box', user: 'me' }, { spawnFn, mux: true, controlDir: '/tmp/d', sshBinary: '/usr/bin/ssh' })
    conn._posixRemote = true
    const stream: RemoteLineStream = conn.openLines("hermes gateway tickets --serve --json")

    expect(calls).toHaveLength(1)
    expect(calls[0].command).toBe('/usr/bin/ssh')
    expect(calls[0].options.stdio).toEqual(['pipe', 'pipe', 'pipe'])
    expect(calls[0].args).toContain(`ControlPath=${conn.controlPath}`)
    expect(calls[0].args.at(-1)).toMatch(/^sh -c '.*hermes gateway tickets --serve --json.*'$/)
    // sprites.dev refuses the line (`invalid_command`) when the script does not end in an `exit`.
    expect(calls[0].args.at(-1)).toContain('nexit $?')
    expect(conn._lineStreams.size).toBe(1)

    const closes: any[] = []
    stream.onClose(info => closes.push(info))
    await conn.close()
    expect(closes).toHaveLength(1)
    expect(conn._lineStreams.size).toBe(0)
  })

  test('a closed connection refuses to open another remote command', async () => {
    const spawnFn = vi.fn(() => fakeChild())
    const conn: any = new SshConnection({ host: 'box', user: 'me' }, { spawnFn, mux: false })
    await conn.close()
    expect(() => conn.openLines('hermes gateway tickets --serve --json')).toThrow('closed')
    expect(spawnFn).not.toHaveBeenCalled()
  })

  test('a Windows (non-POSIX) remote gets the command raw', () => {
    const child = fakeChild()
    const spawnFn = vi.fn(() => child)
    const conn: any = new SshConnection({ host: 'box', user: 'me' }, { spawnFn, mux: false })
    conn._posixRemote = false
    conn.openLines('hermes gateway tickets --serve --json')
    expect((spawnFn.mock.calls[0] as any)[1].at(-1)).toBe('hermes gateway tickets --serve --json')
  })
})
