/**
 * Search vocabulary for Settings that the internal section/field names do not carry.
 *
 * These are aliases, not keywords: an exact alias ranks above a partial label match, so a
 * person asking for a "backup model" or a "vision model" lands on the setting that means it
 * instead of a page that merely mentions the word. Every entry is already search-normalized
 * (lower-case, single spaces), so scoring never re-normalizes these tables on a keystroke.
 * Keys mirror the routing tables in `settings-destinations.ts`, `constants.ts`, and `subpages.ts`.
 */

const EMPTY: readonly string[] = []

const SECTION_ALIASES: Readonly<Record<string, readonly string[]>> = {
  advanced: ['advanced settings', 'developer', 'advanced options'],
  appearance: ['appearance', 'theme', 'visuals', 'look and feel', 'ui'],
  browser: ['browser settings', 'web browser', 'private urls', 'website access'],
  chat: ['conversation', 'conversations', 'chat settings'],
  memory: ['context', 'memories', 'memory settings', 'compression'],
  model: ['models', 'llm', 'llms', 'ai model', 'ai models', 'model settings', 'inference'],
  safety: ['security', 'permissions', 'privacy', 'guardrails', 'approvals'],
  voice: ['audio', 'speech', 'voice settings', 'microphone'],
  workspace: ['projects', 'folders', 'working directory', 'workspace settings']
}

const DESTINATION_ALIASES: Readonly<Record<string, readonly string[]>> = {
  about: ['about page', 'version', 'version info', 'release notes'],
  archivedChats: ['archived chats', 'history', 'chat history', 'archived'],
  billing: ['billing', 'account', 'plan', 'subscription', 'credits', 'payment', 'payments', 'upgrade'],
  gateway: [
    'machine',
    'machines',
    'gateway',
    'gateways',
    'remote',
    'ssh',
    'cloud',
    'host',
    'server',
    'remote machine',
    'cloud machine',
    'multi machine',
    'instances'
  ],
  keysCustom: ['custom keys', 'custom variables', 'environment variables', 'env', 'secrets', 'add key'],
  keysSettings: ['key settings', 'gateway settings', 'proxy', 'webhook', 'environment'],
  keysTools: ['tool keys', 'tools', 'api keys', 'credentials', 'search keys'],
  plugins: ['plugin', 'plugins', 'extension', 'extensions', 'addon', 'addons', 'add-on', 'add-ons', 'marketplace'],
  providerAccounts: [
    'provider',
    'providers',
    'model provider',
    'model providers',
    'accounts',
    'sign in',
    'login',
    'login accounts'
  ],
  providerApiKeys: ['provider', 'providers', 'api key', 'api keys', 'keys', 'secrets', 'credentials'],
  system: ['system', 'logs', 'status', 'doctor', 'health', 'activity log'],
  usage: ['usage', 'cost', 'costs', 'activity', 'activity log']
}

const SUBPAGE_ALIASES: Readonly<Record<string, readonly string[]>> = {
  'config:appearance:theme': ['theme', 'themes', 'color mode', 'dark mode', 'light mode', 'skin'],
  'config:appearance:typography': ['font', 'fonts', 'text size', 'zoom', 'ui scale'],
  'config:model:main': ['main model', 'default model', 'model selection', 'model picker'],
  'config:model:fallbacks': [
    'fallback',
    'fallbacks',
    'fallback model',
    'fallback models',
    'backup model',
    'backup models',
    'backup provider',
    'rate limit',
    'rate limits',
    'failover',
    'secondary model',
    'resilience'
  ],
  'config:model:auxiliary': [
    'aux',
    'auxiliary',
    'aux model',
    'aux models',
    'auxiliary model',
    'auxiliary models',
    'background model',
    'background models',
    'vision model',
    'vision models',
    'compression model',
    'compression models',
    'image model',
    'cheap model',
    'utility model',
    'helper model',
    'summarizer model'
  ],
  'config:model:delegation': [
    'subagent',
    'sub-agent',
    'sub-agent model',
    'subagents',
    'subagent model',
    'subagent models',
    'subagent delegation',
    'delegation',
    'delegation model',
    'child agent',
    'child agents',
    'parallel agents',
    'parallel subagents'
  ],
  'config:model:moa': ['mixture of agents', 'moa', 'multi agent', 'multi-agent', 'ensemble'],
  'gateway:connection': ['gateway connection', 'remote server', 'ssh host', 'connection settings'],
  'gateway:devices': ['saved connections', 'devices', 'machines', 'remote machines'],
  'gateway:managed-updates': ['remote updates', 'managed updates', 'ssh updates']
}

const FIELD_ALIASES: Readonly<Record<string, readonly string[]>> = {
  'delegation.model': [
    'subagent',
    'sub-agent',
    'subagent model',
    'subagent delegation',
    'delegation',
    'delegation model',
    'child model'
  ],
  'delegation.provider': ['subagent provider', 'delegation provider'],
  'delegation.max_iterations': ['subagent turn limit', 'delegation turn limit'],
  'delegation.max_concurrent_children': ['parallel subagents', 'subagent concurrency'],
  'delegation.reasoning_effort': ['subagent reasoning', 'delegation reasoning'],
  'delegation.child_timeout_seconds': ['subagent timeout', 'delegation timeout'],
  fallback_providers: [
    'fallback',
    'fallbacks',
    'fallback model',
    'fallback models',
    'backup model',
    'backup models',
    'backup provider',
    'rate limit',
    'rate limits',
    'failover',
    'secondary model'
  ],
  model: ['main model', 'default model', 'model picker'],
  model_context_length: ['context window', 'token limit', 'model context']
}

export const configSectionAliases = (id: string): readonly string[] => SECTION_ALIASES[id] ?? EMPTY

export const settingsDestinationAliases = (key: string): readonly string[] => DESTINATION_ALIASES[key] ?? EMPTY

export const settingsSubpageAliases = (view: string, page: string): readonly string[] =>
  SUBPAGE_ALIASES[`${view}:${page}`] ?? EMPTY

export const configFieldAliases = (key: string): readonly string[] => FIELD_ALIASES[key] ?? EMPTY
