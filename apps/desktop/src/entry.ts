// Separate entry so `bootRenderer` runs and injects any saved user theme
// BEFORE `./main` (and every transitive CSS/React import) evaluates. That
// prevents a flash of the wrong palette before first paint.

import { showBootFailure } from './lib/boot-failure'
import { bootRenderer } from './lib/ui-preferences/boot'

void bootRenderer(async () => {
  if (typeof window !== 'undefined' && !window.hermesDesktop) {
    // Browser-hosted Webapp builds install the loopback host bridge before stores/App evaluate;
    // native Electron already supplies window.hermesDesktop from preload and never needs it.
    await import('./lib/browser-desktop-bridge-install')
  }

  return import('./main')
}).catch(showBootFailure)
