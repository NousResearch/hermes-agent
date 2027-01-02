// Runs in every page of the in-app Browser's sessions (preview-user-agent.ts). The user agent is corrected
// for the one page that needs it: the first page of a sign-in popup. Every other page already has the plain one.

import { removeAppBadge } from './preview-guest-badge'
import { chromiumUserAgent, correctUserAgent } from './preview-user-agent'

const { contextBridge } = require('electron') as { contextBridge: Parameters<typeof correctUserAgent>[0] }

removeAppBadge(contextBridge)

if (chromiumUserAgent(navigator.userAgent) !== navigator.userAgent) {
  correctUserAgent(contextBridge)
}
