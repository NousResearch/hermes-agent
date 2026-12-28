/**
 * A machine whose updates are scripted: a loopback proxy in front of a real `hermes serve` that
 * passes everything through except the update routes, which it answers from `script`. An update
 * route it does not know is refused and recorded, so a test can never start a real update.
 */

import * as http from 'node:http'
import * as net from 'node:net'

export interface UpdateScript {
  current: string
  /** Null when nothing is waiting. */
  target: null | string
  /** Stages of the update that have ended. */
  ended: string[]
  outcome: 'failed' | 'running' | 'success'
  stopReason: null | string
}

export interface UpdateProxy {
  url: string
  script: UpdateScript
  /** How many updates were asked for. */
  starts: () => number
  /** Update routes asked for that the script does not know. */
  refused: string[]
  /** Cut every connection and accept none, as a machine that restarts. */
  drop: () => void
  restore: () => void
  close: () => Promise<void>
}

const STARTED_AT = '2026-12-27T10:00:00Z'
const FINISHED_AT = '2026-12-27T10:04:00Z'

function versionCheck({ current, target }: UpdateScript) {
  return {
    behind: target ? 3 : 0,
    can_apply: true,
    channel: 'stable',
    commits: [],
    current_version: current,
    install_method: 'git',
    message: null,
    source_version: target ?? current,
    update_available: target !== null,
    update_command: 'hermes update'
  }
}

/** The machine's record of its latest update, as the wire has it. */
function receiptOf({ ended, outcome, stopReason }: UpdateScript, actionId: string) {
  const finished = outcome !== 'running'

  return {
    action_id: actionId,
    finished_at: finished ? FINISHED_AT : null,
    outcome,
    stages: ended.map(name => ({ name, outcome: 'ok' })),
    started_at: STARTED_AT,
    stop_reason: stopReason
  }
}

export function startUpdateProxy(backendUrl: string): Promise<UpdateProxy> {
  const backendPort = Number(new URL(backendUrl).port)
  const live = new Set<net.Socket>()
  const refused: string[] = []
  const script: UpdateScript = { current: '1.0.4', ended: [], outcome: 'running', stopReason: null, target: '1.1.1' }
  let starts = 0
  let dropped = false

  const answer = (method: string, pathname: string): [number, unknown] => {
    const actionId = `scripted-${starts}`
    const receipt = receiptOf(script, actionId)

    if (method === 'GET' && pathname === '/api/hermes/update/check') {
      return [200, versionCheck(script)]
    }

    if (method === 'POST' && pathname === '/api/hermes/update') {
      starts++

      return [200, { action_id: `scripted-${starts}`, name: 'hermes-update', ok: true, pid: 1 }]
    }

    if (method === 'GET' && pathname === '/api/hermes/update/receipt') {
      return starts ? [200, { receipt, summary: receipt }] : [404, { detail: 'No update receipt found.' }]
    }

    if (method === 'GET' && pathname === '/api/actions/hermes-update/status') {
      const running = starts > 0 && script.outcome === 'running'

      return [
        200,
        {
          exit_code: running || !starts ? null : script.outcome === 'success' ? 0 : 1,
          lines: starts ? [`=== hermes-update started ${STARTED_AT} ${actionId} ===`] : [],
          name: 'hermes-update',
          pid: running ? 1 : null,
          running,
          ...(starts ? { receipt } : {})
        }
      ]
    }

    refused.push(`${method} ${pathname}`)

    return [501, { detail: 'not scripted' }]
  }

  const server = http.createServer((req, res) => {
    const { pathname } = new URL(req.url ?? '/', backendUrl)

    if (pathname.startsWith('/api/hermes/update') || pathname.startsWith('/api/actions/hermes-update')) {
      const [status, body] = answer(req.method ?? 'GET', pathname)
      req.resume()
      res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body))

      return
    }

    const upstream = http.request(
      { headers: req.headers, host: '127.0.0.1', method: req.method, path: req.url, port: backendPort },
      reply => {
        res.writeHead(reply.statusCode ?? 502, reply.headers)
        reply.pipe(res)
      }
    )

    upstream.on('error', () => res.destroy())
    req.pipe(upstream)
  })

  server.on('connection', socket => {
    if (dropped) {
      socket.destroy()

      return
    }

    live.add(socket)
    socket.on('close', () => live.delete(socket))
  })

  server.on('upgrade', (req, client, head) => {
    const upstream = net.connect(backendPort, '127.0.0.1', () => {
      const headers = Array.from({ length: req.rawHeaders.length / 2 }, (_, i) =>
        req.rawHeaders.slice(i * 2, i * 2 + 2).join(': ')
      )

      upstream.write(`${req.method} ${req.url} HTTP/1.1\r\n${headers.join('\r\n')}\r\n\r\n`)
      upstream.write(head)
      client.pipe(upstream)
      upstream.pipe(client)
    })

    const end = () => {
      client.destroy()
      upstream.destroy()
    }

    for (const side of [client, upstream]) {
      side.on('error', end)
      side.on('close', end)
    }
  })

  const cut = () => {
    for (const socket of [...live]) {
      socket.destroy()
    }
  }

  return new Promise((resolve, reject) => {
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () =>
      resolve({
        close: () =>
          new Promise<void>(done => {
            server.close(() => done())
            cut()
          }),
        drop: () => {
          dropped = true
          cut()
        },
        refused,
        restore: () => {
          dropped = false
        },
        script,
        starts: () => starts,
        url: `http://127.0.0.1:${(server.address() as net.AddressInfo).port}`
      })
    )
  })
}
