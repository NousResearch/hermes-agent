import type { GatewayHostTranslations } from './types_gateway_host'

// Settings → Gateways copy where the connection cannot change, spread into en.ts.
export const enGatewayHost: GatewayHostTranslations = {
  unavailableTitle: 'Gateway settings unavailable',
  unavailableDesc: 'Connection settings can only be changed from the Hermes Desktop app on the computer running it.',
  webappHostTitle: 'Hermes host',
  webappHostDesc:
    'The Webapp always runs on the Hermes host that serves it. The saved connections below are this machine\'s list, shared with the Hermes Desktop app; other gateways are reached through this host.',
  webappOauthPaste: {
    title: 'Finish signing in',
    description:
      'If the sign-in tab ended on an address that would not load (this browser is not on the gateway\'s machine), paste that address here.',
    placeholder: 'http://127.0.0.1:…/webapp/gateway-connections/oauth/callback?…',
    finish: 'Finish',
    failed: 'Could not finish signing in'
  },
  webAccess: {
    title: 'Web access',
    intro:
      'Open Hermes on this computer from your phone or another computer, signed in with your Nous account. Whoever signs in can run commands on this computer.',
    failed: "Couldn't change web access",
    running: 'Running',
    stopped: 'Stopped',
    starting: 'Starting',
    stopping: 'Stopping',
    restartNeeded: 'Restart needed',
    unavailable: 'Unavailable',
    notRunningDetail: 'Start it to open Hermes from another device.',
    needsNous: 'Sign in to your Nous account under Providers first.',
    runningLan: 'Open this address on a device on the same network.',
    runningPublic: 'Served through your URL.',
    runningLocal: 'Only this computer can open it. Stop it, then start it again to open it from other devices.',
    pendingOn: 'Saved. The gateway serves the web app once it restarts.',
    pendingOff: 'Turned off, but the gateway keeps serving the web app until it restarts.',
    unavailableDetail: reason => `The gateway couldn't serve the web app: ${reason}`,
    restartBusy: "Saved. A chat is running, so the gateway didn't restart. Choose Restart gateway once it ends.",
    restartFailed: "Saved, but the gateway couldn't restart. Choose Restart gateway to try again.",
    restartFailedBecause: reason => `The gateway couldn't restart: ${reason}`,
    startTimedOut: "The gateway didn't serve the web app within 90 seconds.",
    stopTimedOut: "The gateway didn't stop serving the web app within 90 seconds.",
    startStages: {
      preparing: 'Getting the web app ready. Building it can take a few minutes.',
      building: 'Building the web app. This can take a few minutes.',
      registering: 'Setting up Nous sign-in for this address.',
      restarting: 'Restarting the gateway to serve the web app.'
    },
    startElapsed: time => `${time} elapsed`,
    start: 'Start',
    stop: 'Stop',
    restartGateway: 'Restart gateway',
    modeLan: 'This network',
    modeLanDetail: url => `Devices on your Wi-Fi open ${url}. Use it only on a network you trust.`,
    lanUnencrypted: 'The connection is not encrypted: others on this network could read what you send and receive.',
    noLan: 'This computer has no network address other devices can reach.',
    modePublic: 'My own URL',
    modePublicDetail: port =>
      `An HTTPS address you already run, such as Tailscale Serve or a tunnel, forwarding to http://127.0.0.1:${port}.`,
    multiAccount: providers =>
      `Sign-in through ${providers} can let in more than one account. Everyone who signs in acts as you, with the same chats, memory, agent and terminal. Give each person their own profile or Hermes instance.`,
    multiAccountDocs: 'One owner per Hermes',
    handoff: {
      title: 'Continue on another device',
      description: 'Scan the code with your phone, or open the link on another computer. You sign in there as usual; the link only says which chat to open.',
      loading: 'Making a link…',
      qrAlt: 'QR code for this chat\'s link',
      expiresIn: (time: string) => `Link works for ${time}`,
      expired: 'This link has expired.',
      newLink: 'New link',
      copyLink: 'Copy link',
      copyFailed: 'Couldn\'t copy the link',
      failed: 'Couldn\'t make a link',
      reasons: {
        local_only: 'Hermes is only served to this computer, so a phone or another computer can\'t reach it. Set up Web access for your network or your own URL first.',
        off: 'Web access is off, so other devices can\'t open Hermes on this computer. Turn it on in Settings → Web access first.',
        unavailable: 'Hermes isn\'t serving the Webapp right now. Check Settings → Web access.'
      },
      openSettings: 'Open Web access settings'
    }
  },
  userDevice: {
    section: 'This computer',
    title: 'Remote execution',
    description:
      'Let remote and Cloud agents run commands, edit files, and use apps on this computer, through the same command approvals as anywhere else.',
    overviewDescription: 'Run commands, edit files and use apps on this computer',
    status: (os, shell) => `${os} · ${shell}`,
    noGitBash:
      'Git for Windows is needed to run commands here. Install it from git-scm.com, then restart Hermes.',
    computerUseOn: 'Computer use available',
    computerUseOff: 'Computer use unavailable',
    failed: 'Could not change this setting',
    notAsked: 'Not asked yet: Hermes asks the first time this agent reaches for this computer.'
  }
}
