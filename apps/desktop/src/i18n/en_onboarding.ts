import type { Translations } from './types'

export const enOnboarding: Translations['onboarding'] = {
  headerTitle: "Let's get you setup with Hermes Agent",
  headerDesc: 'Connect a model provider to start chatting. Most options take one click.',
  preparingInstall: 'Hermes is finishing install. This usually takes under a minute on first run.',
  starting: 'Starting Hermes…',
  setupSlowTitle: 'Setup is taking longer than usual.',
  setupSlowBody: 'Hermes is still starting in the background.',
  continueWithoutSetup: 'Continue without setup',
  lookingUpProviders: 'Looking up providers...',
  collapse: 'Collapse',
  otherProviders: 'Other providers',
  haveApiKey: 'I have an API key',
  chooseLater: "I'll choose a provider later",
  recommended: 'Recommended',
  connected: 'Connected',
  featuredPitch: 'One subscription, 300+ frontier models — the recommended way to run Hermes',
  fireworksPitch: 'Direct model API — Fireworks-hosted frontier models',
  localModelsTitle: 'Run models locally',
  localModelsPitch: 'No account needed — download a model and run it on this machine',
  openRouterPitch: 'One key, hundreds of models — a solid default',
  apiKeyOptions: {
    fireworks: {
      short: 'direct model API',
      description: 'Direct access to models hosted by Fireworks AI.'
    },
    openrouter: {
      short: 'one key, many models',
      description: 'Hosts hundreds of models behind a single key. Good default for new installs.'
    },
    openai: { short: 'GPT-class models', description: 'Direct access to OpenAI models.' },
    gemini: { short: 'Gemini models', description: 'Direct access to Google Gemini models.' },
    xai: { short: 'Grok models', description: 'Direct access to xAI Grok models.' },
    local: {
      short: 'self-hosted',
      description: 'Point Hermes at a local or self-hosted OpenAI-compatible endpoint (vLLM, llama.cpp, Ollama, etc).'
    }
  },
  backToSignIn: 'Back to sign in',
  getKey: 'Get a key',
  replaceCurrent: 'Replace current value',
  pasteApiKey: 'Paste API key',
  localApiKeyPlaceholder: 'API key (optional — only if your endpoint requires one)',
  localModelNamePlaceholder: 'Model name (e.g. command-a-plus-05-2026)',
  couldNotSave: 'Could not save credential.',
  connecting: 'Connecting',
  update: 'Update',
  flowSubtitles: {
    pkce: 'Opens your browser to sign in, then continues here',
    device_code: 'Opens a verification page in your browser — Hermes connects automatically',
    external: 'Sign in once in your terminal, then come back to chat'
  },
  startingSignIn: provider => `Starting sign-in for ${provider}...`,
  verifyingCode: provider => `Verifying your code with ${provider}...`,
  connectedProvider: provider => `${provider} connected`,
  connectedPicking: provider => `${provider} connected. Picking a default model...`,
  signInFailed: 'Sign-in failed. Try again.',
  signInExpired:
    'The sign-in page timed out before you finished. Try again and complete the browser step within a few minutes, or use an API key instead.',
  signInDidNotFinish: provider =>
    `Sign-in with ${provider} did not finish. Check your internet connection and try again, or pick a different provider.`,
  tryAgain: 'Try again',
  useApiKeyInstead: 'Use an API key',
  errorDetails: 'Details',
  pickDifferentProvider: 'Pick a different provider',
  signInWith: provider => `Sign in with ${provider}`,
  openedBrowser: provider => `We opened ${provider} in your browser.`,
  authorizeThere: 'Authorize Hermes there.',
  copyAuthCode: "If the browser doesn't return here automatically, copy the authorization code or the full callback URL from the browser's address bar and paste it below.",
  pasteAuthCode: 'Paste authorization code or callback URL',
  reopenAuthPage: 'Re-open authorization page',
  waitingAuthorize: 'Waiting for you to authorize...',
  runOnMachine: machine => `Run it on ${machine}, not on this computer.`,
  externalPending: provider =>
    `${provider} signs in through its own CLI. Run this command in a terminal, then come back and pick "I've signed in":`,
  qwenOAuthDiscontinued:
    'Qwen OAuth sign-in was discontinued. Run this command in a terminal, pick an API-key Qwen provider, then come back and pick "I\'ve signed in":',
  signedIn: "I've signed in",
  deviceCodeOpened: provider => `We opened ${provider} in your browser. Enter this code there:`,
  reopenVerification: 'Re-open verification page',
  copy: 'Copy',
  defaultModel: 'Default model',
  defaultReadyDesc: 'You can change your default model now or anytime from the composer.',
  defaultUnchangedDesc: "Your default model wasn't changed. New models are ready in the model picker.",
  freeTier: 'Free tier',
  pro: 'Pro',
  free: 'Free',
  price: (input, output) => `${input} in / ${output} out per Mtok`,
  change: 'Change',
  startChatting: 'Begin',
  docs: provider => `${provider} docs`,
  providerNames: {
    anthropic: 'Anthropic Account',
    'claude-code': 'Anthropic OAuth: Required Extra Usage Credits to Use Subscription',
    'google-ai-ultra': 'Google AI Ultra plan',
    'openai-codex': 'ChatGPT or Codex Subscription'
  },
  customEndpointName: 'Local / custom endpoint',
  directApiAccess: provider => `Direct API access to ${provider}.`,
  cliSignIn: {
    intro: 'Your browser opens the sign-in page. Approve it there and Hermes finishes the rest.',
    runYourself: 'Prefer the terminal? Run the command yourself',
    starting: 'Opening the sign-in page…',
    opened:
      'The sign-in page is open in your browser. Approve it there and this finishes by itself. If the page shows a code instead, paste it below.',
    startButton: 'Open sign-in page',
    rowSubtitle: 'Sign in through your browser',
    codeLabel: 'Code from the sign-in page',
    codePlaceholder: 'Paste the code',
    reopen: 'Re-open sign-in page',
    waiting: 'Waiting for you to finish in the browser…',
    accountAddedTitle: 'Account added',
    signedInAgainTitle: 'Signed in',
    accountAdded: provider =>
      `Added another ${provider} account. Hermes switches to the next account when one reaches its plan limit.`,
    signedInAgain: provider => `${provider} account signed in again.`,
    accountsTitle: 'Accounts',
    accountsIntro: 'Hermes uses one account at a time and moves to the next when it reaches its plan limit.',
    addAccount: provider => `Add another ${provider} account`,
    stateActive: 'In use',
    stateReady: 'Ready',
    stateSignedOut: 'Signed out',
    stateRateLimited: time => `Plan limit reached · back at ${time}`,
    signInAgain: 'Sign in again',
    remove: label => `Remove ${label}`,
    removeDetail:
      'Hermes stops using this account and forgets its sign-in on this computer. The account itself is not changed.'
  }
}
