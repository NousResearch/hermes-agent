/**
 * Cold saved SSH machines in the Webapp, end to end over a real OpenSSH ControlMaster tunnel.
 *
 * A sandboxed serving Webapp gateway dials a user-space loopback sshd whose authorized_keys
 * wrapper isolates HOME/HERMES_HOME to a second sandbox with two profiles (`default` and
 * `research`) backed by a separate scripted provider. Proof:
 *  - adding a cold saved SSH machine lists both of its profiles in the browser machine list;
 *  - opening its `research` agent routes through `/api/relay/<id>/api/ws?profile=research`,
 *    answers from the remote scripted provider, and stores the session in the remote sandbox;
 *  - removing the connection closes the relayed sockets and tears down the tunnel;
 *  - a Windows serving host's `unsupported-platform` refusal surfaces its plain-text reason on
 *    the roster source instead of raw JSON or the old client-side SSH block.
 */
import { type ChildProcess, spawn, spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import { createConnection, createServer } from 'node:net'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import {
  composer,
  type CoreSandbox,
  createCoreSandbox,
  recordWebSockets,
  REPO_ROOT,
  sandboxProcesses,
  send,
  storedSessionForMarker,
  webappLaunchLink,
  withWebapp,
  writeProviderHome
} from './harness'
import { type ScriptedProvider, startScriptedProvider } from './provider'

interface BrowserBridgeWindow {
  hermesDesktop?: {
    connections?: {
      remove: (id: string) => Promise<unknown>
      save: (payload: Record<string, unknown>) => Promise<{ connection: { id: string } }>
    }
    getAgentRoster?: () => Promise<{
      agents: { connectionId?: string; profile?: string }[]
      sources: { connectionId?: string; error?: string; kind?: string; label?: string; reachable?: boolean }[]
    }>
  }
}

const PYTHON = process.env.HERMES_E2E_PYTHON || 'python3'
const SSHD = ['/usr/sbin/sshd', '/sbin/sshd'].find(candidate => fs.existsSync(candidate)) || ''
const SSH_BIN = ['/usr/bin/ssh', '/bin/ssh'].find(candidate => fs.existsSync(candidate)) || ''
const SSH_KEYGEN = ['/usr/bin/ssh-keygen', '/bin/ssh-keygen'].find(candidate => fs.existsSync(candidate)) || ''

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-ssh${nonce}`
const A = (n: number) => `A${n}-ssh${nonce}`

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = createServer()
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const address = server.address()
      server.close(() => resolve(typeof address === 'object' && address ? address.port : 0))
    })
  })
}

function shQuote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`
}

async function waitForPort(port: number, proc: ChildProcess, stderr: () => string): Promise<void> {
  const deadline = Date.now() + 15_000

  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`sshd exited early (${proc.exitCode}): ${stderr()}`)
    }

    const open = await new Promise<boolean>(resolve => {
      const sock = createConnection({ host: '127.0.0.1', port })
      sock.once('connect', () => {
        sock.destroy()
        resolve(true)
      })
      sock.once('error', () => {
        sock.destroy()
        resolve(false)
      })
    })

    if (open) {
      return
    }

    await new Promise(resolve => setTimeout(resolve, 100))
  }

  throw new Error(`sshd did not listen on 127.0.0.1:${port}: ${stderr()}`)
}

interface LoopbackSshHost {
  close: () => void
  hermesPath: string
  port: number
  userKeyPath: string
}

async function startLoopbackSshHost(remote: CoreSandbox): Promise<LoopbackSshHost> {
  const sshDir = path.join(remote.root, 'sshd')
  fs.mkdirSync(sshDir, { mode: 0o700, recursive: true })
  const hostKey = path.join(sshDir, 'host_ed25519')
  const userKey = path.join(sshDir, 'user_ed25519')

  for (const keyPath of [hostKey, userKey]) {
    const res = spawnSync(SSH_KEYGEN, ['-q', '-t', 'ed25519', '-N', '', '-f', keyPath], { encoding: 'utf8' })
    expect(res.status, res.stderr).toBe(0)
  }

  const hermesPath = path.join(remote.bin, 'hermes')
  fs.writeFileSync(
    hermesPath,
    [
      '#!/bin/sh',
      `export HOME=${shQuote(remote.home)}`,
      `export HERMES_HOME=${shQuote(remote.hermesHome)}`,
      'export HERMES_DISABLE_LAZY_INSTALLS=1',
      `export PYTHONPATH=${shQuote(REPO_ROOT)}`,
      `exec ${shQuote(PYTHON)} -m hermes_cli.main "$@"`
    ].join('\n') + '\n',
    { mode: 0o755 }
  )

  const entryScript = path.join(sshDir, 'entry.sh')
  fs.writeFileSync(
    entryScript,
    [
      '#!/bin/sh',
      `export HOME=${shQuote(remote.home)}`,
      `export HERMES_HOME=${shQuote(remote.hermesHome)}`,
      'export HERMES_DISABLE_LAZY_INSTALLS=1',
      'if [ -n "${SSH_ORIGINAL_COMMAND:-}" ]; then',
      '  exec /bin/sh -c "$SSH_ORIGINAL_COMMAND"',
      'fi',
      'exec /bin/sh -l'
    ].join('\n') + '\n',
    { mode: 0o755 }
  )

  const pubKey = fs.readFileSync(`${userKey}.pub`, 'utf8').trim()
  const authorizedKeys = path.join(sshDir, 'authorized_keys')
  fs.writeFileSync(authorizedKeys, `command="${entryScript}" ${pubKey}\n`, { mode: 0o600 })

  const port = await freePort()
  const configPath = path.join(sshDir, 'sshd_config')
  fs.writeFileSync(
    configPath,
    [
      `Port ${port}`,
      'ListenAddress 127.0.0.1',
      `HostKey ${hostKey}`,
      `PidFile ${path.join(sshDir, 'sshd.pid')}`,
      `AuthorizedKeysFile ${authorizedKeys}`,
      'PubkeyAuthentication yes',
      'PasswordAuthentication no',
      'KbdInteractiveAuthentication no',
      'ChallengeResponseAuthentication no',
      'UsePAM no',
      'StrictModes no',
      'AllowTcpForwarding yes',
      'PermitTTY yes'
    ].join('\n') + '\n',
    { mode: 0o600 }
  )

  let stderr = ''
  const proc = spawn(SSHD, ['-D', '-e', '-f', configPath], { stdio: ['ignore', 'ignore', 'pipe'] })
  proc.stderr?.on('data', chunk => {
    stderr += String(chunk)
  })

  const close = () => {
    try {
      proc.kill('SIGTERM')
    } catch {
      /* already exited */
    }
  }

  try {
    await waitForPort(port, proc, () => stderr)
  } catch (error) {
    close()
    throw error
  }

  return {
    close,
    hermesPath,
    port,
    userKeyPath: userKey
  }
}

async function withRemoteSshHost(
  body: (remote: {
    remoteModel: ScriptedProvider
    remoteSandbox: CoreSandbox
    sshHost: LoopbackSshHost
  }) => Promise<void>
): Promise<void> {
  let remoteModel: ScriptedProvider | null = null
  let remoteSandbox: CoreSandbox | null = null
  let sshHost: LoopbackSshHost | null = null

  try {
    remoteModel = await startScriptedProvider()
    remoteSandbox = createCoreSandbox('ssh-remote')
    writeProviderHome(remoteSandbox.hermesHome, remoteModel.url)
    writeProviderHome(path.join(remoteSandbox.hermesHome, 'profiles', 'research'), remoteModel.url)
    sshHost = await startLoopbackSshHost(remoteSandbox)
    await body({ remoteModel, remoteSandbox, sshHost })
  } finally {
    sshHost?.close()

    if (remoteSandbox) {
      for (const proc of sandboxProcesses(remoteSandbox)) {
        try {
          process.kill(proc.pid, 'SIGKILL')
        } catch {
          /* already gone */
        }
      }
    }

    await remoteModel?.close()
    remoteSandbox?.cleanup()
  }
}

function installIsolatedSshShim(hub: CoreSandbox, userKeyPath: string): void {
  const knownHosts = path.join(hub.root, 'known_hosts')
  const sshShim = path.join(hub.bin, 'ssh')
  fs.writeFileSync(
    sshShim,
    [
      '#!/bin/sh',
      `exec ${shQuote(SSH_BIN)} -o UserKnownHostsFile=${shQuote(knownHosts)} -o IdentitiesOnly=yes -i ${shQuote(userKeyPath)} "$@"`
    ].join('\n') + '\n',
    { mode: 0o755 }
  )
}

test('a cold saved SSH machine lists and opens profiles end to end in the Webapp', async () => {
  test.skip(process.platform !== 'linux' || !SSHD || !SSH_BIN || !SSH_KEYGEN, 'requires Linux OpenSSH ssh + sshd')
  test.setTimeout(300_000)

  await withWebapp('saved-ssh', async (hubSandbox, hubModel, browser) => {
    await withRemoteSshHost(async ({ remoteModel, remoteSandbox, sshHost }) => {
      installIsolatedSshShim(hubSandbox, sshHost.userKeyPath)
      const link = webappLaunchLink(hubSandbox)
      const hubOrigin = new URL(link).origin

      const context = await browser.newContext({ viewport: { width: 1280, height: 820 } })
      const page = await context.newPage()
      const ws = recordWebSockets(page)
      const socketUrls: string[] = []
      page.on('websocket', socket => socketUrls.push(socket.url()))

      await page.goto(link)
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      // Save the cold SSH machine through Settings → Gateways, the real user flow.
      await page.goto(`${hubOrigin}/#/settings?tab=gateway`)
      await page.getByRole('button', { name: 'Add connection' }).click()
      await page.getByRole('button', { exact: true, name: 'SSH' }).click()
      await page.getByPlaceholder('Homelab', { exact: true }).fill('SSH Box')
      await page.getByPlaceholder('user@host:22', { exact: true }).fill(`127.0.0.1:${sshHost.port}`)
      await page.getByPlaceholder('auto-detect', { exact: true }).fill(sshHost.hermesPath)
      await page.getByRole('button', { name: 'Save connection' }).click()
      await expect(page.getByText(`127.0.0.1:${sshHost.port}`).first()).toBeVisible({
        timeout: 30_000
      })

      const saved = JSON.parse(
        fs.readFileSync(path.join(hubSandbox.hermesHome, 'gateway-connections.json'), 'utf8')
      ).connections.find(
        (entry: { kind?: string; label?: string }) => entry.kind === 'ssh' && entry.label === 'SSH Box'
      )

      expect(saved?.id).toBeTruthy()
      const id = String(saved.id)

      // Back in Chat, the cold SSH machine brings up its tunnel and lists both profiles in the machine list.
      await page.goto(`${hubOrigin}/`)
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      const sshHeading = page.locator('[data-slot="gateway-heading"][aria-label="SSH Box"]')
      await expect(sshHeading).toBeVisible({ timeout: 60_000 })
      await expect(sshHeading).toHaveAttribute('data-tone', 'online', { timeout: 60_000 })

      const defaultAgent = page.locator('[data-slot="agent-group"][aria-label="Hermes · SSH Box"]')
      const researchAgent = page.locator('[data-slot="agent-group"][aria-label="research · SSH Box"]')
      await expect(defaultAgent).toBeVisible({ timeout: 30_000 })
      await expect(researchAgent).toBeVisible({ timeout: 30_000 })

      // Open the SSH machine's `research` profile and run a turn on it through the hub relay.
      await researchAgent.getByRole('button', { name: 'New chat with this agent: research' }).click({ force: true })
      await expect(sshHeading).toHaveAttribute('aria-current', 'true', { timeout: 60_000 })
      await expect
        .poll(
          () =>
            ws.sockets.some(
              socket =>
                socket.url.includes(`/api/relay/${id}/api/ws`) &&
                new URL(socket.url).searchParams.get('profile') === 'research'
            ),
          { timeout: 60_000 }
        )
        .toBe(true)

      remoteModel.script(U(1), [{ text: [`${A(1)} `, 'answered ', 'over ', 'SSH'] }])
      await send(page, `${U(1)} check ssh research`, 'Enter', ws)
      await expect(page.getByText(`${A(1)} answered over SSH`).first()).toBeVisible({ timeout: 120_000 })

      expect(hubModel.completions.some(completion => completion.marker === U(1))).toBe(false)
      await expect
        .poll(() => storedSessionForMarker(remoteSandbox, 'research', U(1)), { timeout: 30_000 })
        .not.toBeNull()
      expect(storedSessionForMarker(hubSandbox, 'default', U(1))).toBeNull()
      expect(socketUrls.every(url => new URL(url).origin === hubOrigin.replace(/^http/, 'ws'))).toBe(true)

      // Removing the SSH connection closes its relayed sockets and drops the relay target.
      const relayed = ws.sockets.filter(socket => socket.url.includes(`/api/relay/${id}/`) && !socket.closed)
      expect(relayed.length).toBeGreaterThan(0)
      await page.evaluate(
        connId => (window as unknown as BrowserBridgeWindow).hermesDesktop?.connections?.remove(connId),
        id
      )
      await expect.poll(() => relayed.every(socket => socket.closed), { timeout: 30_000 }).toBe(true)
      await context.close()
    })
  })
})

test('a Windows serving host unsupported-platform refusal surfaces cleanly in the browser roster', async () => {
  test.setTimeout(180_000)

  await withWebapp('saved-ssh-win-refusal', async (hubSandbox, _hubModel, browser) => {
    const link = webappLaunchLink(hubSandbox)
    const context = await browser.newContext({ viewport: { width: 1280, height: 820 } })
    const page = await context.newPage()
    const refusal = 'Gateway SSH connections need OpenSSH ControlMaster, which Windows does not support.'

    await page.goto(link)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    const saved = await page.evaluate(async () => {
      const result = await (window as unknown as BrowserBridgeWindow).hermesDesktop!.connections!.save({
        host: 'win-refused.example',
        kind: 'ssh',
        label: 'WinSSH',
        user: 'operator'
      })

      return result.connection.id
    })

    await page.route(`**/api/relay/${encodeURIComponent(saved)}/api/profiles*`, route =>
      route.fulfill({
        body: JSON.stringify({ connection_id: saved, detail: refusal, error: 'relay_reconnect' }),
        contentType: 'application/json',
        status: 409
      })
    )

    const source = await page.evaluate(async id => {
      const roster = await (window as unknown as BrowserBridgeWindow).hermesDesktop!.getAgentRoster!()

      return {
        agents: roster.agents.filter(agent => agent.connectionId === id),
        source: roster.sources.find(entry => entry.connectionId === id)
      }
    }, saved)

    expect(source.agents).toEqual([])
    expect(source.source).toEqual({
      connectionId: saved,
      error: refusal,
      kind: 'ssh',
      label: 'WinSSH',
      reachable: false
    })

    await context.close()
  })
})
