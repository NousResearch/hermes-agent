/**
 * One long-lived remote command that exchanges newline-delimited JSON over SSH (`hermes gateway
 * tickets --serve --json`): the command answers a hello line, then one reply line per request line.
 *
 * `createChildLineStream` turns the ssh child `SshConnection.openLines` spawns into lines.
 * `createSshLineChannel` is the request/reply client over such a stream: it opens the command on
 * first use, correlates replies by `id`, and reopens it when it ended (the connection dropped, the
 * command exited, a request timed out) for the next request. `close()` ends it for good.
 *
 * Replies can carry credentials: nothing here logs a line, and stderr is kept only as a bounded tail
 * for the error a closed stream reports.
 */

/** The newline-delimited stdio of one remote command. */
export interface RemoteLineStream {
  write(line: string): void
  onLine(listener: (line: string) => void): void
  /** Called once, when the command's stdout ends or the process exits. */
  onClose(listener: (info: { code: null | number; stderr: string }) => void): void
  close(): Promise<void>
}

/** Longest stdout line kept; a longer one ends the stream (the remote command never sends one). */
export const MAX_LINE_BYTES = 256 * 1024
const STDERR_TAIL = 2048
const STOP_GRACE_MS = 1500

/** `startMarker`: drop every line up to and including the first one equal to it. */
export function createChildLineStream(
  child: any,
  { redact = text => text, startMarker }: { redact?: (text: string) => string; startMarker?: string } = {}
): RemoteLineStream {
  let started = !startMarker
  const lineListeners: Array<(line: string) => void> = []
  const closeListeners: Array<(info: { code: null | number; stderr: string }) => void> = []
  let buffer = ''
  let stderr = ''
  let closed: null | { code: null | number; stderr: string } = null

  const finish = (code: null | number) => {
    if (closed) {
      return
    }

    closed = { code, stderr: redact(stderr.trim()) }

    for (const listener of closeListeners) {
      listener(closed)
    }
  }

  child.stdout?.setEncoding?.('utf8')
  child.stdout?.on('data', (chunk: string) => {
    buffer += String(chunk)
    let newline = buffer.indexOf('\n')

    while (newline >= 0) {
      const line = buffer.slice(0, newline).replace(/\r$/, '')
      buffer = buffer.slice(newline + 1)

      if (!started) {
        started = line === startMarker
      } else if (line) {
        for (const listener of lineListeners) {
          listener(line)
        }
      }

      newline = buffer.indexOf('\n')
    }

    if (buffer.length > MAX_LINE_BYTES) {
      buffer = ''
      stderr = `${stderr}\nremote line exceeded ${MAX_LINE_BYTES} bytes`
      void stop()
    }
  })
  child.stderr?.on('data', (chunk: unknown) => {
    stderr = `${stderr}${String(chunk)}`.slice(-STDERR_TAIL)
  })
  // A write after the remote end closed must not crash main; the close verdict reports it.
  child.stdin?.on?.('error', () => undefined)
  child.on('error', () => finish(null))
  child.on('close', (code: null | number) => finish(code))

  const stop = async () => {
    if (closed) {
      return
    }

    try {
      child.stdin?.end?.()
    } catch {
      void 0
    }

    await new Promise<void>(resolve => {
      const timer = setTimeout(() => {
        try {
          child.kill?.('SIGTERM')
        } catch {
          void 0
        }

        resolve()
      }, STOP_GRACE_MS)

      timer.unref?.()
      closeListeners.push(() => {
        clearTimeout(timer)
        resolve()
      })
    })
  }

  return {
    write(line: string) {
      if (closed) {
        throw new Error('SSH line stream is closed')
      }

      child.stdin.write(`${line}\n`)
    },
    onLine(listener) {
      lineListeners.push(listener)
    },
    onClose(listener) {
      if (closed) {
        listener(closed)

        return
      }

      closeListeners.push(listener)
    },
    close: stop
  }
}

export interface SshLineChannelOptions {
  /** Opens the remote command; called on first use and again after the previous one ended. */
  open: () => RemoteLineStream
  /** Bound on the first line after an open. */
  helloTimeoutMs?: number
  /** Bound on each reply; a request that outlives it ends the stream so the next one reopens. */
  requestTimeoutMs?: number
  /** A timeout abandons one remote process, regardless of how many requests failed. */
  onTimeout?: (error: Error) => void
  /** Checks each hello; throwing refuses that stream (it is closed, the open fails). */
  onHello?: (hello: any) => void
}

export interface SshLineChannel {
  /** The current stream's hello, opening the command when none is open. */
  hello(): Promise<any>
  /** Sends `body` with a fresh `id` and resolves with the reply that carries it. */
  request(body: Record<string, unknown>): Promise<any>
  /** How many times the command was opened (a reopen is a new generation). */
  readonly generation: number
  close(): Promise<void>
}

type Session = {
  stream: RemoteLineStream
  hello: Promise<any>
  pending: Map<number, { resolve: (reply: any) => void; reject: (error: Error) => void }>
  ended: boolean
}

function channelError(message: string, kind = 'line-channel-closed'): Error {
  return Object.assign(new Error(message), { kind })
}

export function createSshLineChannel(options: SshLineChannelOptions): SshLineChannel {
  const helloTimeoutMs = options.helloTimeoutMs ?? 20_000
  const requestTimeoutMs = options.requestTimeoutMs ?? 15_000
  let session: null | Session = null
  let generation = 0
  let nextId = 1
  let closed = false

  const end = (current: Session, error: Error) => {
    if (current.ended) {
      return
    }

    current.ended = true
    if ('kind' in error && error.kind === 'line-channel-timeout') {
      options.onTimeout?.(error)
    }

    for (const waiter of current.pending.values()) {
      waiter.reject(error)
    }

    current.pending.clear()

    if (session === current) {
      session = null
    }

    void current.stream.close().catch(() => undefined)
  }

  const start = (): Session => {
    const stream = options.open()
    generation += 1
    let first = true
    let helloResolve: (value: any) => void = () => undefined
    let helloReject: (error: Error) => void = () => undefined

    const hello = new Promise<any>((resolve, reject) => {
      helloResolve = resolve
      helloReject = reject
    })

    // Observed here so a hello nobody awaits yet never surfaces as an unhandled rejection.
    hello.catch(() => undefined)

    const current: Session = { stream, hello, pending: new Map(), ended: false }

    const helloTimer = setTimeout(() => {
      const error = channelError('The remote command sent no hello in time.', 'line-channel-timeout')
      helloReject(error)
      end(current, error)
    }, helloTimeoutMs)

    helloTimer.unref?.()

    stream.onLine(line => {
      // A child can flush a late hello while close() waits for it to exit.
      if (current.ended) {
        return
      }

      let message: any

      try {
        message = JSON.parse(line)
      } catch {
        message = undefined
      }

      if (first) {
        first = false
        clearTimeout(helloTimer)

        try {
          if (!message || typeof message !== 'object') {
            throw channelError('The remote command answered without a JSON hello.', 'line-channel-protocol')
          }

          options.onHello?.(message)
          helloResolve(message)
        } catch (error: any) {
          helloReject(error)
          end(current, error)
        }

        return
      }

      const waiter = message && typeof message.id === 'number' ? current.pending.get(message.id) : undefined

      if (waiter) {
        current.pending.delete(message.id)
        waiter.resolve(message)
      }
    })
    stream.onClose(({ code, stderr }) => {
      clearTimeout(helloTimer)
      const reason = stderr.split(/\r?\n/).filter(Boolean).pop()

      const error = Object.assign(
        channelError(`The remote command ended (exit ${code ?? 'unknown'})${reason ? `: ${reason}` : '.'}`),
        { exitCode: code }
      )

      helloReject(error)
      end(current, error)
    })

    return current
  }

  const current = (): Session => {
    if (closed) {
      throw channelError('SSH line channel is closed.')
    }

    if (!session || session.ended) {
      session = start()
    }

    return session
  }

  return {
    get generation() {
      return generation
    },
    async hello() {
      return current().hello
    },
    async request(body) {
      const active = current()
      await active.hello
      const id = nextId++

      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          active.pending.delete(id)
          const error = channelError('The remote command did not answer in time.', 'line-channel-timeout')
          reject(error)
          end(active, error)
        }, requestTimeoutMs)

        timer.unref?.()
        active.pending.set(id, {
          resolve: reply => {
            clearTimeout(timer)
            resolve(reply)
          },
          reject: error => {
            clearTimeout(timer)
            reject(error)
          }
        })

        try {
          active.stream.write(JSON.stringify({ ...body, id }))
        } catch (error: any) {
          active.pending.delete(id)
          clearTimeout(timer)
          reject(error)
          end(active, error)
        }
      })
    },
    async close() {
      closed = true

      if (session) {
        const last = session
        end(last, channelError('SSH line channel is closed.'))
        await last.stream.close().catch(() => undefined)
      }
    }
  }
}
