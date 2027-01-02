// Runs in every page of the in-app Browser's sessions (preview-user-agent.ts), for the one that needs
// it: the first page of a sign-in popup. Every other page already has the plain user agent.

import { chromiumUserAgent, correctUserAgent } from './preview-user-agent'

const { contextBridge } = require('electron') as { contextBridge: Parameters<typeof correctUserAgent>[0] }

if (chromiumUserAgent(navigator.userAgent) !== navigator.userAgent) {
  correctUserAgent(contextBridge)
}
