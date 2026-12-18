/**
 * Plugin-scoped i18n for Bot Mode — bundles registered under the plugin id via
 * `ctx.i18n.register`, never touching core `en.ts`. Mirrors the kanban plugin:
 * `usePluginI18n` returns a stringly-typed `t(key, …)`, and `useBots()` binds it
 * to the message SHAPE so components keep typed `b.roster.search` access.
 *
 * Only strings Bot Mode OWNS live here. Generic verbs (Cancel, Delete, Remove,
 * Retry, Close, Loading…) and shared vocabulary core already ships in every
 * locale — weekday names, Daily/Hourly, Scheduled jobs — resolve against core
 * via `useI18n()` / `translateNow()`. Duplicating those here would be a
 * second, worse translation that drifts.
 *
 * Three kinds of literal deliberately stay hardcoded, and none of them is a
 * missed key:
 *
 *  - **Prompts sent to a model**, not shown as chrome: the room-picture image
 *    prompt and the scheduled-routine instruction. They are addressed to the
 *    model, which reads English best.
 *  - **Syntax and identifiers**: cron expressions and their examples, React
 *    keys, workspace ids.
 *  - **`'You'`**, the author marker on room-log entries. It is persisted into
 *    the log and compared as a sentinel (`group-activity.ts`), so it stays
 *    English where it is WRITTEN (`group-chat-parts.tsx`, `group-rounds.ts`);
 *    the places that RENDER the reader's own lines use `group.you` instead.
 *
 * Legacy Bot Mode copy covers `en` / `ja` / `zh` / `zh-hant`; the group locale
 * tables cover all nine registered locales. Missing legacy keys still
 * resolve through this plugin's English bundle. Nouns match core: ボット /
 * 机器人 / 機器人, プロファイル / 配置档案 / 設定檔, ゲートウェイ / 网关 / 閘道.
 */


import {
  getRuntimeI18nLocale,
  type PluginContext,
  type PluginLocaleBundles,
  type PluginTranslate,
  usePluginI18n
} from '@hermes/plugin-sdk'
import { useMemo } from 'react'

import { CANONICAL_GROUP_LOCALE_EN } from './canonical-group-locales-en'
import { CROSS_GATEWAY_GROUP_LOCALE_EN } from './cross-gateway-locales-en'
import { GROUP_CHAT_LOCALE_EN } from './group-chat-locales-en'
import { bind, type Bound } from './i18n-bind'
import { type BotsMessages } from './i18n-messages'
import { getBotsLocalesTestSeed } from './i18n-test-seed'
import { BOTS_REDESIGN_WORDING_EN } from './redesign-wording-en'
import { ROSTER_CHROME_EN } from './roster-chrome-locales-en'
import { getPluginCtx } from './shared'
import { TEAMMATE_WAIT_EN } from './teammate-wait-locales-en'

const en: BotsMessages = {
  canonical: CANONICAL_GROUP_LOCALE_EN,
  crossGateway: CROSS_GATEWAY_GROUP_LOCALE_EN,
  waiting: TEAMMATE_WAIT_EN,
  editor: {
    fullConfigHint: 'Full configuration needs a newer gateway (restart it after updating Hermes).',
    liveCapabilities: 'Capabilities (applies immediately — skills, tools, MCP)',
    editSoul: 'SOUL.md (persona + agent-messaging protocol)',
    remoteCapabilitiesHint:
      'Remote capabilities require a newer desktop. Model and SOUL changes remain staged until you save.',
    skillsEnabled: (enabled, total) => `Skills (${enabled}/${total} enabled)`,
    toolsetsEnabled: (enabled, total) => `Toolsets (${enabled}/${total} enabled — unchecking all restores the default)`,
    mcpServers: 'MCP servers',
    providerCustom: 'Provider (Custom)',
    modelCustom: 'Model (Custom)',
    backToDropdowns: '← Back to dropdowns',
    inheritLaunch: 'Inherit (launch profile)',
    enterManually: '✏️ Enter manually…',
    gatewayDefault: 'gateway default',
    modelNameExample: 'e.g. model name',
    modelSwitchFailed: 'Model switch failed',
    newDescription: 'A named teammate with its own memory, skills, and chat. It can message your other agents.',
    name: 'Name',
    nameHint: 'Its @handle is made from this, e.g. inbox-triage.',
    title: 'Title',
    titleHint: 'Optional. Shown in chats instead of the name.',
    description: 'Description',
    createOn: 'Create on',
    general: 'General',
    capabilities: 'Capabilities',
    skills: 'Skills',
    tools: 'Tools',
    cloneFrom: 'Clone from profile',
    freshProfile: 'Fresh profile (bundled skills)',
    inheritedModel: 'inherited from launch profile',
    soul: 'SOUL.md (optional — replaces the generated persona)',
    shareKeys: 'Share keys & accounts with the main profile',
    shareKeysOn: target => `Share keys & accounts with the default profile on ${target}`,
    shareKeysHint:
      'Logins stay shared with the default profile (not copied), so token refreshes never invalidate each other. If the bot starts from another profile that has its own logins (the bot it clones, or, for a fresh bot, the named profile creating it), it gets a copy of those instead. API keys are copied either way. Uncheck for an isolated copy. Subscription logins that can\'t be copied are read from the default profile instead, unless the copy has its own saved login for that provider.',
    needsModel:
      'No model provider is ready for it yet, so it skipped its introduction. Pick a provider and model under Advanced.',
    configureModel: 'Configure model',
    createEmpty: 'Create empty (skip bundled skills)',
    nameTakenHint: 'That name is taken — pick another before configuring capabilities.',
    nameReserved: name => `“${name}” is a reserved name — pick another.`,
    plugins: 'Plugins',
    pluginsHint: 'Ticked plugins are installed right after Create, on the machine it creates on.',
    noPlugins: 'No catalog plugins to offer here.',
    pluginInstallFailed: name => `Could not install plugin “${name}”`,
    nameFirstHint: 'Name the bot first — a draft profile is created when you open this tab (discarded if you cancel).',
    newerDesktop: 'Skills need a newer Hermes Desktop.',
    newerGateway: 'Capability catalog needs a newer gateway (restart it after updating Hermes).',
    emptySkillsHint: '“Create empty” is checked — no bundled skills will be installed.',
    defaultToolsHint: 'Leaving all (or none) checked keeps the default toolset behavior.',
    mcpHint:
      'Configured servers copy from the main profile. Add another server from Connections or with `hermes mcp add`.',
    creating: 'Creating…',
    createBot: 'Create bot',
    auto: 'Auto',
    autoHint: 'Auto — the name decides',
    unlock: 'Unlock',
    lockFace: 'Lock face',
    lockedHint: 'Face locked — renaming won’t change it.',
    unlockedHint: 'Face follows the name.',
    noImageModel:
      'No image model available. If you just enabled one (or updated Hermes), restart the gateway: Ctrl+K → "Restart gateway".',
    checkingImage: 'Checking image backend…',
    chooseImage: 'Choose an image…',
    editDescription: (name, profile) => `Appearance and role for ${name} (${profile}).`,
    nameTaken: name => `An agent named "${name}" already exists.`,
    nameTakenOn: (name, target) => `An agent named "${name}" already exists on ${target}.`,
    currentConnection: name => `${name} (current)`,
    remoteHint: target =>
      `The agent is created on ${target} and appears in the roster as a Connections bot. Chat routes to that machine.`,
    cloneFromOn: target => `Clone from profile (on ${target})`,
    catalogHint: source => `Catalog from ${source} — unchecked skills are disabled after creation.`,
    sectionsFailed: sections => `Some sections failed: ${sections}`,
    updated: name => `${name} updated`,
    created: name => `Bot "${name}" created`,
    createdOn: (name, target) => `Bot "${name}" created on ${target}`
  },
  roster: {
    ...ROSTER_CHROME_EN,
    search: 'Search bots and group chats',
    searchPlaceholder: 'Search bots and group chats…',
    newBotOrGroup: 'New bot or group chat',
    groupChats: 'Group chats',
    emptyTitle: 'No bots yet',
    emptyDesc: 'Create your first bot.',
    noMatchQuery: query => `No bots or group chats match “${query}”`,
    noMatchQueryOn: (query, gateway) => `No bots or group chats match “${query}” on ${gateway}`,
    noMatchFiltersOn: gateway => `No bots or group chats match these filters on ${gateway}`,
    noMatchFilters: 'No bots or group chats match these filters.',
    clearFilters: 'Clear filters',
    allHidden: 'All bots are hidden',
    allHiddenDesc: 'They keep working and retain their history.',
    showHidden: 'Show hidden bots',
    noHiddenMatch: 'No hidden bots match these filters.',
    hiddenFromRoster: 'Hidden from the roster',
    pinned: 'Pinned',
    needsAttention: 'needs attention',
    needsInput: 'Needs your input',
    botsAndGroups: 'Bots and group chats',
    botsOnly: 'Bots only',
    groupsOnly: 'Group chats only',
    anyActivity: 'Any activity',
    activeNow: 'Active now',
    recentlyActive: 'Recently active',
    older: 'Older',
    gatewayRemoved: 'Gateway removed',
    onDemand: 'On demand',
    ready: 'Ready',
    statusUnknown: 'Status unknown',
    unavailable: 'Unavailable',
    retryNow: 'Retry now',
    loadingGatewayBots: 'Loading gateway bots',
    rosterUnavailable: reason =>
      `Roster unavailable: ${reason}. If your gateway predates profiles.list, update Hermes and restart the gateway.`,
    waitingForGateway:
      'Waiting for the gateway connection… (remote gateways can take a few seconds; retries automatically)'
  },
  sections: {
    newSection: 'New section',
    newTitle: 'New section',
    renameTitle: 'Rename section',
    nameLabel: 'Section name',
    namePlaceholder: 'e.g. Clients',
    create: 'Create',
    rename: 'Rename…',
    moveUp: 'Move up',
    moveDown: 'Move down',
    unassigned: 'Unassigned',
    options: name => `${name} section options`,
    headingTip: 'Drop bots here · double-click to rename',
    emptyHint: 'Drag bots here',
    moveTo: 'Move to section',
    newSectionEllipsis: 'New section…',
    removeFromSection: 'Remove from section',
    deleted: (name, count) =>
      count === 0
        ? `Deleted “${name}”`
        : `Deleted “${name}” — ${count} ${count === 1 ? 'bot' : 'bots'} moved to Unassigned`,
    undo: 'Undo'
  },
  bot: {
    newTitle: 'New bot',
    editTitle: 'Edit profile',
    editMenu: 'Edit…',
    helpPromptPlaceholder: 'What should this bot help with?',
    descriptionHint: 'Leave blank to generate from the bot’s name and description.',
    newChatWith: 'New chat with this bot',
    openBotChat: 'Open bot chat',
    openBotChatInNewTab: 'Open bot chat in new tab',
    openingChat: 'Opening chat…',
    pinToTop: 'Pin to top',
    unpin: 'Unpin',
    pinnedToast: name => `${name} pinned to top`,
    unpinnedToast: name => `${name} unpinned`,
    hide: 'Hide',
    unhide: 'Unhide',
    hiddenToast: name => `${name} hidden — use the eye button in the Bots header to see hidden bots`,
    unhiddenToast: name => `${name} is back in the roster`,
    groupsMenu: groups => `Groups: ${groups}…`,
    manageGroups: 'Manage groups…',
    metadataLoadFailed: 'Could not load bot metadata',
    loadFailed: 'Could not load bot',
    groupsLoadFailed: 'Could not load bot groups',
    thisDevice: 'This device',
    attentionFallback: 'Needs attention',
    attentionProviderAuth: 'Sign in again for this profile',
    attentionQuota: 'Quota or balance exhausted',
    attentionMissingConfig: 'Provider not configured — run hermes model',
    attentionBlocked: 'Bot is blocked — see its last message',
    duplicate: 'Duplicate',
    duplicateFailed: 'Duplicate failed',
    deleteTitle: 'Delete bot and profile?',
    removeFromAllGroups: 'Remove from all groups',
    createFirstHint: 'Open the Bots pane and hit “New bot”.',
    createFailed: 'Could not create the profile yet',
    advanced: 'Advanced',
    advancedHint: 'Advanced — model, skills, toolsets, SOUL.md',
    advancedFailed: 'Advanced configuration failed',
    openAnotherChatUnsupported: 'Update Hermes Desktop to open another bot chat.',
    remoteConnectionsUnsupported: 'Update Hermes Desktop to chat with bots on other connections.',
    openNeedsUpdateTitle: 'This bot lives on an older Hermes',
    openNeedsUpdateMessage: connectionLabel => `Update ${connectionLabel}, then try again.`,
    openUnreachableTitle: 'Hermes couldn’t reach the computer this bot runs on',
    openUnreachableMessage: 'Check it is online and try again.',
    openChatFailedTitle: botName => `Could not open ${botName}’s chat`,
    openChatFailedMessage: 'Try again.',
    openReasonParked: name => `${name} isn’t running on this machine right now — try again in a moment.`,
    openReasonUnreachable: 'Couldn’t reach the machine it runs on — check that it’s on and connected.',
    openReasonTimeout: name => `${name} took too long to answer — try again.`,
    openGateways: 'Open Gateways',
    chatEmpty: 'Say something to get started.',
    chatEmptyAsk: name => `What would you like ${name} to work on?`,
    kickoff: 'Hey, tell me about yourself!'
  },
  avatar: {
    classicShapes: 'Classic shapes',
    blobFromName: 'Blob face — drawn from the bot’s name',
    unlockFollowsName: 'Unlock — the face follows the bot’s name again',
    randomize: 'Randomize',
    tabBot: 'Bot',
    tabGenerate: 'Generate',
    upload: 'Upload',
    tabPet: 'Pet',
    removeImage: 'Remove image — use shape',
    removeBackToShape: 'Remove — back to shape avatar',
    describePlaceholder: 'Describe your avatar…',
    describeHint: 'Leave blank to auto-generate from name/title/description + agent-messaging roster.',
    matchTheName: 'Match the name',
    pickPet: 'Pick a pet as this bot’s profile picture.',
    petLoadFailed: 'Could not load that pet — try another.',
    imageTooLarge: 'Image too large (max 15MB).',
    generationFailed: 'Avatar generation failed',
    savedLocally: 'Saved look locally; remote persistence failed',
    savedLocallyDescriptionFailed: 'Saved look locally; description update failed',
    generate: 'Generate',
    generating: 'Generating…'
  },
  group: {
    ...GROUP_CHAT_LOCALE_EN,
    newTitle: 'New group chat',
    manageDesc: 'A bot can join multiple group chats. Memberships sync to every machine.',
    manageTitle: 'Manage groups',
    settingsTitle: 'Group settings',
    settingsDesc: 'Rename the group or set a group chat picture. Members and history are kept.',
    nameLabel: 'Group name',
    holdDetection: 'Detect stop directives',
    holdDetectionHint: 'Let group chat messages put addressed members on hold until they are mentioned again.',
    compressHistory: 'Compress history',
    compressHistoryHint: (member: string) =>
      `Compress ${member}'s hidden group chat history so the member stops failing with empty replies`,
    compressing: (member: string) => `Compressing ${member}'s group chat history…`,
    compressDone: (member: string, compressed: number, detail: string) =>
      `Compressed ${compressed} group chat session${compressed === 1 ? '' : 's'} for ${member}${detail ? ` — ${detail}` : ''}`,
    compressNothing: (member: string) => `Nothing to compress for ${member} — no group chat session yet`,
    compressFailed: (member: string, error: string) => `Could not compress ${member}'s group chat history: ${error}`,
    searchToAdd: 'Search bots to add',
    searchToAddPlaceholder: 'Search bots to add…',
    removeFromSelection: 'Remove from selection',
    disbandTitle: 'Disband group chat?',
    deleteTitle: 'Delete group chat?',
    deleteAction: 'Delete',
    composerPlaceholder: 'Say something — every bot in this group chat sees your message.',
    slashCommandsUnsupported:
      'Slash commands are not supported in group chats. Open an individual bot chat to use them.',
    attachHint: 'Attach files — every responding bot sees them',
    newThread: 'New Thread',
    reply: 'Reply',
    replyInThread: 'Reply in thread',
    replyInThreadPlaceholder: 'Reply in thread…',
    openThread: 'Open this thread',
    collapseThread: 'Collapse thread',
    collapseThreadLabel: 'Collapse this thread',
    activity: 'Activity',
    noActivityYet: 'No activity in this turn yet.',
    showActivity: 'Show group chat activity',
    hideActivity: 'Hide group chat activity',
    stop: 'Stop',
    stopHint: 'Stop this run — interrupts the member on turn and holds the rest',
    heldMembersStatus: members => `Paused: ${members}`,
    holdReleaseHint: 'Mention a paused bot or send @all resume to release them.',
    needsYourInput: 'A bot in this group chat needs your input',
    noMembersToSend: group =>
      `${group} has no members to send to — add a bot, or reopen the group chat if members are still loading.`,
    pictureGenerationFailed: 'Group picture generation failed',
    nameTaken: name => `A group named “${name}” already exists.`,
    you: 'You',
    settingsHint: group => `Group settings — rename ${group} or set a group chat picture`,
    settingsLabel: group => `Group settings for ${group}`,
    disbandHint: group => `Disband the ${group} group chat`,
    disbandLabel: group => `Disband ${group}`,
    disbandAction: 'Disband',
    disbanding: 'Disbanding…',
    disbandDone: 'Disbanded',
    disbanded: group => `Disbanded “${group}”`,
    stopped: group => `Stopped ${group} — remaining turns are held until you resume`,
    removeAttachment: 'Remove attachment',
    threadFallback: 'Thread',
    replyCount: replies => `${replies} ${replies === 1 ? 'reply' : 'replies'}`,
    dropToThread: 'Drop to attach to this thread reply',
    dropToRoom: 'Drop to attach — every responding bot sees it',
    waitingForAnswer: 'Waiting for your answer…',
    memberThinking: name => `${name} is thinking…`,
    roomWorking: 'The group chat is working…',
    messageRoom: group => `Message ${group}`,
    newThreadPlaceholder: group => `New thread in ${group}… (@name to direct, @everyone for all)`,
    everyoneMeta: 'Every bot in the group chat',
    commandApproval: 'command approval',
    answerFailed: (handle, error) => `Could not send the answer to @${handle}: ${error}`,
    wantsToRunCommand: handle => `@${handle} wants to run a command:`,
    asks: handle => `@${handle} asks:`,
    answerTo: member => `Answer @${member}`
  },
  tools: {
    filterSkills: 'Filter skills…',
    noMcpServers: 'No MCP servers configured. Add one from Connections or with `hermes mcp add`.'
  },
  screen: {
    title: 'Screen',
    menu: 'Open Screen',
    unsupportedTitle: 'No bot screen on this host',
    unsupportedBody: 'Bot screens run on Linux gateway hosts. This bot uses the host\u2019s own display.',
    notInstalledTitle: 'Screen packages missing',
    notInstalledBody: 'The gateway host needs TigerVNC and the Xfce core to give this bot a screen. Run on the host:',
    installHint: 'Runs on the gateway host as the user Hermes runs as; sudo is asked for once, through Hermes.',
    install: 'Install on host',
    installing: 'Installing…',
    installCancelled: 'Install cancelled: no sudo password was provided.',
    installFailed: 'Install failed. Read the log above, or run the command on the host yourself.',
    noPackageManager: 'No supported package manager (apt, dnf, pacman) was found on the gateway host.',
    portalTitle: 'Screen',
    portalOpen: 'Open',
    heroStopped: 'Screen is off',
    heroNotInstalled: 'Not installed on this host',
    heroConnecting: 'Checking the screen…',
    heroStale: 'Last seen — screen unreachable',
    heroSuppressed: 'Hidden while someone has control',
    heroOpenLive: 'Open live',
    heroInstall: 'Install',
    heroStart: 'Start',
    portalWatching: 'Live · bot in control',
    portalYouControl: 'Live · you are in control',
    portalOtherControls: 'Live · another viewer in control',
    holderAgent: 'Bot',
    holderYou: 'You',
    holderViewer: 'Viewer',
    portalStopped: 'Stopped',
    portalNotInstalled: 'Not installed on host',
    portalUnsupported: 'Not available on this host',
    portalUnavailable: 'Update the bot\u2019s Hermes to use Screen',
    portalUnavailableManaged: 'Screen is not available on this managed Hermes release yet',
    managedNotIncludedTitle: 'Screen isn’t included on this bot',
    managedNotIncludedBody:
      'Hermes Cloud includes Screen on bots with 8 GB of memory or more. It can’t be installed on a smaller bot.',
    unavailableTitle: 'Screen needs a newer Hermes',
    autoOpenMenu: 'Open Screen when the bot uses it',
    autoOpenOnToast: name => `${name}’s Screen opens when it starts using its desktop`,
    autoOpenOffToast: name => `${name}’s Screen stays closed until you open it`,
    stoppedTitle: 'Screen is off',
    stoppedBody: 'Start this bot\u2019s desktop to watch what it does and take over when it needs you.',
    placementSandbox: backend => `Screen runs inside the ${backend} sandbox, with the terminal`,
    imageSwitchTitle: 'New sandbox image available',
    imageSwitchBody: (current, target) =>
      `Your sandbox still runs ${current}, which has no desktop. Switching to ${target} recreates the container the next time the bot uses its terminal: files in /root and /workspace stay on this machine, packages installed inside the container are reinstalled on demand.`,
    imageSwitchApprove: 'Switch image',
    imageSwitchKeep: 'Keep current image',
    start: 'Start screen',
    attaching: 'Connecting to the screen\u2026',
    streamLost: 'Screen stream ended',
    reconnect: 'Reconnect',
    takeOver: 'Take over',
    handBack: 'Hand back',
    handBackForce: 'Hand back (force)',
    handBackForceHint: 'Release a lease held by a viewer that is no longer here, e.g. after a reload.',
    openNeedsUpdate: 'Update Hermes Desktop to open bot screens.',
    youControl: 'You are in control',
    otherControls: 'Another viewer is in control',
    agentControls: 'Bot is in control',
    controlTaken: 'Another viewer took control. Watching only.',
    needsHttps: 'Bot screens need a secure connection. Open the Webapp over HTTPS, or through an SSH tunnel to 127.0.0.1, to view this one.'
  },
  cron: {
    untitled: 'Untitled job',
    nameNul: 'Job name cannot contain NUL (U+0000).',
    instructionNul: 'Job instruction cannot contain NUL (U+0000).',
    minutesFromNow: 'minutes from now',
    hoursFromNow: 'hours from now',
    daysFromNow: 'days from now',
    stopAfter: 'Stop after',
    runsHint: 'runs (blank = forever)',
    detailDescription: 'What this job runs, and when it runs next.',
    status: 'Status',
    active: 'Active',
    paused: 'Paused',
    schedule: 'Schedule',
    rawSchedule: 'Schedule (raw)',
    repeat: 'Repeat',
    nextRun: 'Next run',
    overdueSince: 'Overdue since',
    lastRun: 'Last run',
    lastResult: 'Last result',
    workdir: 'Working directory',
    succeeded: 'Succeeded',
    failed: 'Failed',
    deliveryFailed: 'Ran, but delivery failed',
    blockedConfig: 'Blocked by configuration (not run)',
    legacyUnsafe: 'Paused for security: delete and recreate this legacy job before running it again.',
    filterHint:
      'Scheduled jobs exist in this profile but none are tagged for this bot. Name a job "[bot:<name>] …" to show it here, or see them in Cron below.',
    needsRosterFirst: 'This bot has to appear in the roster first.',
    staleNotice: 'Could not refresh scheduled jobs. Showing the last list we had.',
    readFailure: 'The list may still be there — this was a read failure, not a delete.',
    createDesc: bot => `A recurring task ${bot} runs on a schedule. Runs land in its own chat history.`,
    instruction: 'Instruction',
    whenToRun: 'When to run',
    dayOfMonth: 'Day of month',
    sendResultsTo: 'Send results to',
    runHistoryOnly: 'Run history only',
    botChatTarget: bot => `${bot}’s chat (bot responds)`,
    continuity: 'Continuity: each run sees the previous run’s output (dedupe, continue where it left off)',
    onceIn: when => `Once (${when})`,
    everyNDays: days => `Every ${days} days`,
    everyNHours: hours => `Every ${hours}h`,
    everyNMinutes: minutes => `Every ${minutes}m`,
    freqOnce: 'Once, in…',
    freqHourly: 'Every hour',
    freqDaily: 'Every day',
    freqWeekdays: 'Weekdays',
    freqWeekly: 'Every week',
    freqMonthly: 'Every month',
    freqInterval: 'Interval',
    freqAdvanced: 'Advanced…',
    unitMinutes: 'minute(s)',
    unitHours: 'hour(s)',
    unitDays: 'day(s)',
    runsOnce: (count, unit) => `Runs once, ${count} ${unit} from now`,
    runsHourly: 'Runs at the top of every hour',
    runsDaily: time => `Runs every day at ${time}`,
    runsWeekdays: time => `Runs Monday–Friday at ${time}`,
    runsWeekly: (day, time) => `Runs every ${day} at ${time}`,
    runsMonthly: (day, time) => `Runs on day ${day} of each month at ${time}`,
    runsInterval: (count, unit) => `Runs every ${count} ${unit}`,
    runsRaw: 'Raw schedule — every Nm/Nh/Nd or 5-field cron',
    timesTotal: count => `, ${count} time(s) total`
  }
}

/** English ships synchronously; non-English bundles are loaded on demand by
 *  `registerBotsLocales` (and seeded synchronously in Vitest setup). */
export const BOTS_LOCALES: PluginLocaleBundles = {
  en,
  ...(getBotsLocalesTestSeed()?.nonEn ?? {})
}

/** Register English synchronously and lazy-load non-English bundles only when the active locale isn't English. */
export function registerBotsLocales(ctx: PluginContext): () => void {
  const seed = getBotsLocalesTestSeed()

  if (seed) {
    return ctx.i18n.register({ en, ...seed.nonEn }, { redesign: seed.redesign })
  }

  const disposers: Array<() => void> = [
    ctx.i18n.register({ en }, { redesign: { en: BOTS_REDESIGN_WORDING_EN } })
  ]
  let disposed = false
  let nonEnLoaded = false

  const ensureNonEn = () => {
    if (nonEnLoaded || disposed || getRuntimeI18nLocale() === 'en') {
      return
    }

    nonEnLoaded = true
    void Promise.all([import('./i18n-non-en'), import('./redesign-wording')]).then(([base, wording]) => {
      if (disposed) {
        return
      }

      Object.assign(BOTS_LOCALES, base.BOTS_NON_EN_LOCALES)
      disposers.push(ctx.i18n.register(base.BOTS_NON_EN_LOCALES, { redesign: wording.BOTS_REDESIGN_WORDING }))
    })
  }

  ensureNonEn()

  if (typeof ctx.i18n.onLocaleChange === 'function') {
    disposers.push(ctx.i18n.onLocaleChange(ensureNonEn))
  }

  return () => {
    disposed = true

    for (const dispose of disposers) {
      dispose()
    }
  }
}

export type BotsText = Bound<BotsMessages>

/** The Bot Mode strings for the active locale — one hook every component reads. */
export function useBots(): BotsText {
  const t = usePluginI18n('hermes-bots')

  return useMemo(() => bind(t, en), [t])
}

/** Resolve a dotted path against the English bundle — the floor for a read
 *  that beats `ctx.i18n` into existence, so an unresolved key never ships as
 *  the literal `cron.runsHourly`. */
function english(key: string, ...args: unknown[]): string {
  const leaf = key.split('.').reduce<unknown>((node, part) => (node as Record<string, unknown>)?.[part], en)

  return typeof leaf === 'function' ? (leaf as (...a: unknown[]) => string)(...args) : String(leaf ?? key)
}

let bound: { text: BotsText; translate: PluginTranslate } | null = null

/** `useBots` for the module-level functions a hook can't reach — the schedule
 *  summarizers and label helpers that render inside components but aren't
 *  components. Non-reactive on its own; rendering callers rely on their
 *  component's locale subscription. Cache the shape on translator identity; its leaves resolve
 *  on read so handlers and async callers also see the current language. */
export function botsText(): BotsText {
  const translate = getPluginCtx()?.i18n?.t ?? english

  if (bound?.translate !== translate) {
    bound = { text: bind(translate, en), translate }
  }

  return bound.text
}
