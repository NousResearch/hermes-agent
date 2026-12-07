import { describe, expect, it, vi } from 'vitest'

vi.mock('electron', () => ({
  app: { getPath: () => '/nonexistent', getVersion: () => '0.0.0' },
  BrowserWindow: { getAllWindows: () => [] },
  ipcMain: { handle: () => undefined }
}))

import { deviceExecEnv } from './ipc'

describe('deviceExecEnv', () => {
  it("keeps the user's shell env but never the app's credentials or settings", () => {
    const env = deviceExecEnv(
      {
        AWS_ACCESS_KEY_ID: 'a',
        AWS_SECRET_ACCESS_KEY: 's',
        DB_PASSWORD: 'p',
        GITHUB_TOKEN: 'g',
        GOOGLE_APPLICATION_CREDENTIALS: '/c.json',
        HERMES_DESKTOP_REMOTE_TOKEN: 'r',
        HERMES_HOME: '/h',
        HF_TOKEN: 'hf',
        HOME: '/home/u',
        LANG: 'en_US.UTF-8',
        npm_config_cache: '/x',
        OPENAI_API_KEY: 'o',
        PATH: '/usr/bin',
        SHELL: '/bin/bash',
        SSH_AUTH_SOCK: '/tmp/agent',
        STRIPE_KEY: 'k',
        USER: 'u'
      },
      false,
      null
    )

    expect(env).toEqual({
      AWS_ACCESS_KEY_ID: 'a',
      HOME: '/home/u',
      LANG: 'en_US.UTF-8',
      PATH: '/usr/bin',
      SHELL: '/bin/bash',
      SSH_AUTH_SOCK: '/tmp/agent',
      USER: 'u'
    })
  })
})
