import { spawn } from 'node:child_process'

import { ipcMain } from 'electron'

import { collectSshConfigHosts, parseSshGOutput } from './ssh-config'
import { allowSshGatewayStart } from './ssh-gateway-attach'
import { hiddenWindowsChildOptions } from './windows-child-options'

/** The SSH handlers that need no connection: the user's ssh config, and Start on a stopped gateway. */
export function registerSshIpc(sshBinary: () => string): void {
  ipcMain.handle('hermes:ssh-config:hosts', async () => ({ hosts: collectSshConfigHosts() }))
  // The renderer reconnects right after.
  ipcMain.handle('hermes:ssh-gateway:start', (_event, connectionId) => allowSshGatewayStart(String(connectionId ?? '')))
  ipcMain.handle('hermes:ssh-config:resolve', async (_event, host) => {
    const value = String(host || '').trim()

    if (!value) {
      throw new Error('SSH host is required.')
    }

    const ssh = sshBinary()

    return new Promise((resolve, reject) => {
      const child = spawn(ssh, ['-G', '--', value], hiddenWindowsChildOptions({ stdio: ['ignore', 'pipe', 'pipe'] }))
      let stdout = ''
      let stderr = ''

      const timer = setTimeout(() => {
        child.kill()
        reject(new Error('SSH config resolution timed out.'))
      }, 10_000)

      child.stdout?.setEncoding('utf8').on('data', (chunk: string) => {
        stdout += chunk
      })
      child.stderr?.setEncoding('utf8').on('data', (chunk: string) => {
        stderr += chunk
      })
      child.once('error', error => {
        clearTimeout(timer)
        reject(error)
      })
      child.once('close', code => {
        clearTimeout(timer)

        if (code !== 0) {
          reject(new Error(stderr.trim() || 'Could not resolve SSH host.'))
        } else {
          resolve(parseSshGOutput(stdout))
        }
      })
    })
  })
}
