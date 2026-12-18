import type { BotsMessages } from './i18n-messages'

export type BotsWording = { [Namespace in keyof BotsMessages]?: Partial<BotsMessages[Namespace]> }

export const BOTS_REDESIGN_WORDING_EN: BotsWording = {
  avatar: {
    blobFromName: 'Blob face — drawn from the agent’s name',
    pickPet: 'Pick a pet as this agent’s picture.',
    tabBot: 'Agent',
    unlockFollowsName: 'Unlock — the face follows the agent’s name again'
  },
  bot: {
    attentionBlocked: 'Agent is blocked — see its last message',
    attentionProviderAuth: 'Sign in again for this agent',
    createFailed: 'Could not create the agent yet',
    createFirstHint: 'Open the Agents pane and hit “New agent”.',
    deleteTitle: 'Delete agent?',
    descriptionHint: 'Leave blank to generate from the agent’s name and description.',
    editTitle: 'Edit agent',
    groupsLoadFailed: 'Could not load agent groups',
    helpPromptPlaceholder: 'What should this agent help with?',
    hiddenToast: name => `${name} hidden — use the eye button in the Agents header to see hidden agents`,
    loadFailed: 'Could not load agent',
    metadataLoadFailed: 'Could not load agent metadata',
    newChatWith: 'New chat with this agent',
    newTitle: 'New agent',
    openAnotherChatUnsupported: 'Update Hermes Desktop to open another agent chat.',
    openBotChat: 'Open agent chat',
    openBotChatInNewTab: 'Open agent chat in new tab',
    openGateways: 'Open Machines',
    openNeedsUpdateTitle: 'This agent lives on an older Hermes',
    openUnreachableTitle: 'Hermes couldn’t reach the computer this agent runs on',
    remoteConnectionsUnsupported: 'Update Hermes Desktop to chat with agents on other connections.'
  },
  canonical: {
    roomDisbanded: 'Group chat deleted',
    disbandUnconfirmed:
      'We couldn’t confirm that the group chat was deleted. An agent’s computer may be asleep or offline. Try again once it’s back.',
    disbandPeerUnreachable:
      'Its work was stopped. A member’s computer isn’t answering. Reconnect that computer, then try deleting the group chat again.',
    disbandStopPending:
      'The agents in this group chat haven’t all confirmed they’ve stopped. Try deleting the group chat again once they have. For a waiting turn, use Retry or Discard if offered in the group chat.',
    disbandMemberHomeUnknown:
      'The group chat may still be working, but one of its agents is no longer configured on the computer running the group chat. Add that agent back to hosted_rooms.profiles so its Stop can be confirmed, then try deleting the group chat again.',
    disbandInProgress:
      'The group chat couldn’t be deleted yet. Wait a moment, check the group chat, then try deleting it again if needed.',
    disbandRevokeUnsupported:
      'Its work was stopped. A member cannot remove its access to this group chat. Update Hermes on that member’s computer, then try deleting the group chat again.',
    disbandServiceRequired:
      'Hermes must be running on the computer that runs this group chat to stop its agents and remove their access. Start or reconnect Hermes there, then try deleting the group chat again.',
    peerStartWithoutKept:
      'The new group chat was created and the original group chat has been kept. {reason} Delete the original group chat when you’re ready.',
    createDuplicateMember:
      'A group chat hosted on this machine needs distinct agents with unique handles; @all and @everyone are reserved.',
    createEnded:
      'Hermes refused this group chat, so it may have been changed or removed somewhere else. Try again to start a new one.',
    createGroupSize: 'A group chat hosted on this machine needs two to six agents.',
    createOtherConnection: 'A group chat hosted on this machine can only seat agents on this connection.',
    createRefused: 'Hermes couldn’t create this group chat.',
    createUncertain:
      'Hermes didn’t answer, so this group chat may already exist. Try again to open it. It won’t be created twice.',
    discardWarning:
      'Side effects may already have occurred. Discarding does not undo them. For an agent on another computer, Discard waits for that computer to confirm the turn has stopped or never started.',
    driverUnavailable:
      'This group chat isn’t available. Update Hermes on the machine that hosts it, or reconnect to that machine.',
    groupDriverStopped:
      'Group chats can’t open here right now: group chats aren’t running on this connection’s machine. Restart or update Hermes on that machine, then try again. Nothing is lost: earlier messages stay where they are.',
    groupsUnreachable:
      'Couldn’t reach this connection’s machine to open this group chat. Check that Hermes is running there and that you’re connected, then try again. Nothing is lost: earlier messages stay where they are.',
    legacyRoom:
      'Desktop ran this group chat itself, so it can’t continue on this machine. Start a new group with the same agents: it keeps working when Desktop is closed. Earlier messages aren’t copied into it.',
    legacyRoomBlocked:
      'Desktop ran this group chat itself, so it can’t continue on this machine, and these agents can’t form a group chat hosted on this machine as they are (the reason is below). Start a new group chat and choose its agents. Earlier messages aren’t copied into it.',
    legacyRoomElsewhere:
      'This group chat can’t continue here: it has agents on other computers, and a group chat hosted on this machine seats agents from one connection only. Switch to the connection where those agents run and start a group there, or start a new group chat with agents from this connection. Earlier messages aren’t copied into a new group.',
    otherConnections: 'Agents on other connections: {connections}',
    peerJoinChanged:
      '{name} can’t join this group chat: its computer’s agent settings changed since the group chat was created. Start a new group chat to include it.',
    peerStartWithoutConfirm:
      'A new group chat starts with the other agents. The original ends only after they all join and every original member confirms Stop and access revocation. If either step fails, both group chats stay. Earlier messages aren’t copied. Using this action again after creation makes another group chat.',
    peerStartWithoutRetry: 'Use Retry for these agents in the new group chat.',
    peerTargetSetup: '{connection} can’t host an agent for a group chat on another computer yet. {reason}',
    readTimedOut:
      'Hermes didn’t answer in time. It may be waiting for an agent’s computer. Choose Refresh to try again.',
    reasonAgentBlocked: 'The agent is blocked',
    reasonGatewayRestarted: 'Hermes on the agent’s machine restarted',
    reasonMemberUnavailable: 'The agent is unavailable',
    reasonPrepareFailed: 'The agents could not be started',
    reasonRuntimeOffline: 'The agent is offline',
    reasonSlotWait: 'Too many agents are running',
    reasonTargetBusy: 'The agent is busy',
    reasonTargetScope: 'The agent could not access its credentials',
    sendRefused: 'Hermes refused this message. Edit it and send again.',
    turnNoAnswer: 'the agent didn’t answer in time'
  },
  cron: {
    botChatTarget: bot => `${bot}’s chat (agent responds)`,
    detailDescription: 'What this schedule runs, and when it runs next.',
    filterHint:
      'Schedules exist for this agent but none have its tag. Name a schedule "[bot:<name>] …" to show it here, or see them in Schedules below.',
    instructionNul: 'Schedule instruction cannot contain NUL (U+0000).',
    legacyUnsafe: 'Paused for security: delete and recreate this legacy schedule before running it again.',
    nameNul: 'Schedule name cannot contain NUL (U+0000).',
    needsRosterFirst: 'This agent has to appear in the roster first.',
    staleNotice: 'Could not refresh schedules. Showing the last list we had.',
    untitled: 'Untitled schedule'
  },
  crossGateway: {
    gatewayPeer: (owner, local = false) =>
      `Runs on ${local ? 'this device' : owner}, including when this Desktop is closed. Only text is sent to agents on other computers.`,
    ownerCannotSeatPeers: place =>
      `Hermes on ${place} can’t seat agents from other computers yet. Update Hermes there and run its gateway (hermes gateway run), then retry.`,
    peerGatewayChanged: place =>
      `${place} now runs a different Hermes installation than this agent came from. Reconnect it, then retry.`,
    peerRouteMissing: 'A selected agent’s computer isn’t connected. Reconnect it, then retry.',
    pickBots: max => `Pick 2–${max} agents.`,
    selectionElsewhere: connection =>
      `These agents all live on ${connection}. Add an agent from this connection, or switch to ${connection} to start a group of its agents.`
  },
  editor: {
    cloneFrom: 'Clone from agent',
    cloneFromOn: target => `Clone from agent (on ${target})`,
    createBot: 'Create agent',
    created: name => `“${name}” added`,
    createdOn: (name, target) => `“${name}” added on ${target}`,
    freshProfile: 'Fresh agent (bundled skills)',
    fullConfigHint: 'Full configuration needs a newer Hermes version (update Hermes, then restart it).',
    gatewayDefault: 'machine default',
    inheritLaunch: 'Inherit (launch agent)',
    inheritedModel: 'inherited from launch agent',
    mcpHint:
      'Configured servers copy from the main agent. Add another server from Connections or with `hermes mcp add`.',
    nameFirstHint: 'Name the agent first — a draft agent is created when you open this tab (discarded if you cancel).',
    newerGateway: 'Capability catalog needs a newer Hermes version (update Hermes, then restart it).',
    noImageModel:
      'No image model available. If you just enabled one (or updated Hermes), restart Hermes: Ctrl+K → "Restart Hermes".',
    remoteHint: target =>
      `The agent is created on ${target} and appears in the roster as a Connections agent. Chat routes to that machine.`,
    shareKeys: 'Share keys & accounts with the main agent',
    shareKeysHint:
      'Logins stay shared with the main agent (not copied), so token refreshes never invalidate each other. If the new agent starts from another agent that has its own logins (the agent it clones, or, for a fresh agent, the named agent creating it), it gets a copy of those instead. API keys are copied either way. Uncheck for an isolated copy. Subscription logins that can’t be copied are read from the main agent instead, unless the copy has its own saved login for that provider.',
    shareKeysOn: target => `Share keys & accounts with the default agent on ${target}`
  },
  group: {
    disbandTitle: 'Delete group chat?',
    disbandHint: group => `Delete group chat “${group}”`,
    disbandLabel: group => `Delete group chat “${group}”`,
    disbandAction: 'Delete group chat',
    disbanding: 'Deleting…',
    disbandDone: 'Group chat deleted',
    disbanded: group => `Group chat “${group}” deleted`,
    disbandDescPrefix: 'This deletes “',
    disbandDescSuffix: () => '” and its shared chat history. Your agents and their individual chats are kept.',
    activityBot: 'An agent',
    activitySlotWait: "couldn't start — too many agents running",
    allHeldStatus: count => (count === 1 ? 'The agent is paused' : `All ${count} agents are paused`),
    attachHint: 'Attach files — every responding agent sees them',
    composerPlaceholder: 'Say something — every agent in this group chat sees your message.',
    createBotFirst: 'No agents yet — create one first.',
    noSeatableBots: 'None of your agents can join a group chat here yet:',
    cannotJoinHere: 'These agents can’t join a group chat here:',
    nonePicked: 'No agents picked yet',
    unseatableHere:
      'Hermes on this machine doesn’t seat it in group chats — it isn’t served here, or it’s being retired',
    createDesc: max =>
      `Pick 2–${max} agents. Local memberships sync through each agent; for agents on other computers, membership is saved in this group chat only.`,
    created: (group, count) => `“${group}” created with ${count} agent${count === 1 ? '' : 's'}`,
    deleteDesc: group =>
      `This removes “${group}” from its agents and clears the shared group chat history. The agents and their individual chats are kept.`,
    dropToRoom: 'Drop to attach — every responding agent sees it',
    everyoneMeta: 'Every agent in the group chat',
    holdReleaseHint: 'Mention a paused agent or send @all resume to release them.',
    manageDesc: 'An agent can join multiple group chats. Memberships sync to every machine.',
    manageMembersDesc: (max, group) =>
      `Pick 2–${max} agents for “${group}”. The group chat, its history and its member sessions stay as they are.`,
    memberCount: count => `${count} agent${count === 1 ? '' : 's'}`,
    memberSizeError: max => `A group chat needs between 2 and ${max} agents`,
    mentionBot: 'Agent in this group chat',
    needsYourInput: 'An agent in this group chat needs your input',
    noBots: 'No agents in this group chat',
    noBotsMatch: query => `No agents match “${query}”`,
    noMembersToSend: group =>
      `${group} has no members to send to — add an agent, or reopen the group chat if members are still loading.`,
    searchToAdd: 'Search agents to add',
    searchToAddPlaceholder: 'Search agents to add…',
    sendRouteRequired: 'Sending to this group chat requires its connection, agent and group chat ID',
    slashCommandsUnsupported:
      'Slash commands are not supported in group chats. Open an individual agent chat to use them.'
  },
  roster: {
    allGateways: 'All machines',
    allHidden: 'All agents are hidden',
    botsAndGroups: 'Agents and group chats',
    botsOnly: 'Agents only',
    currentGateway: 'Current machine',
    emptyDesc: 'Create your first agent.',
    emptyTitle: 'No agents yet',
    gatewayRemoved: 'Machine removed',
    loadingGatewayBots: 'Loading machine agents',
    newBotOrGroup: 'New agent or group chat',
    noHiddenMatch: 'No hidden agents match these filters.',
    noMatchFilters: 'No agents or group chats match these filters.',
    noMatchFiltersOn: gateway => `No agents or group chats match these filters on ${gateway}`,
    noMatchQuery: query => `No agents or group chats match “${query}”`,
    noMatchQueryOn: (query, gateway) => `No agents or group chats match “${query}” on ${gateway}`,
    rosterUnavailable: reason =>
      `Roster unavailable: ${reason}. If your Hermes version predates profiles.list, update Hermes and restart it.`,
    search: 'Search agents and group chats',
    searchPlaceholder: 'Search agents and group chats…',
    showHidden: 'Show hidden agents',
    title: 'Agents',
    waitingForGateway:
      'Waiting for the machine connection… (remote machines can take a few seconds; retries automatically)'
  },
  screen: {
    holderAgent: 'Agent',
    agentControls: 'Agent is in control',
    autoOpenMenu: 'Auto-open Screen',
    imageSwitchBody: (current, target) =>
      `Your sandbox still runs ${current}, which has no desktop. Switching to ${target} recreates the container the next time the agent uses its terminal: files in /root and /workspace stay on this machine, packages installed inside the container are reinstalled on demand.`,
    installHint: 'Runs on the machine as the user Hermes runs as; sudo is asked for once, through Hermes.',
    managedNotIncludedBody:
      'Hermes Cloud includes Screen on agents with 8 GB of memory or more. It can’t be installed on a smaller agent.',
    managedNotIncludedTitle: 'Screen isn’t included on this agent',
    needsHttps:
      'Agent screens need a secure connection. Open the Webapp over HTTPS, or through an SSH tunnel to 127.0.0.1, to view this one.',
    noPackageManager: 'No supported package manager (apt, dnf, pacman) was found on the machine.',
    notInstalledBody: 'The machine needs TigerVNC and the Xfce core to give this agent a screen. Run on the machine:',
    openNeedsUpdate: 'Update Hermes Desktop to open agent screens.',
    portalUnavailable: 'Update the agent’s Hermes to use Screen',
    portalWatching: 'Live · agent in control',
    stoppedBody: 'Start this agent’s desktop to watch what it does and take over when it needs you.',
    unsupportedBody: 'Agent screens run on Linux machines. This agent uses the machine’s own display.',
    unsupportedTitle: 'No agent screen on this host'
  },
  sections: {
    deleted: (name, count) =>
      count === 0
        ? `Deleted “${name}”`
        : `Deleted “${name}” — ${count} ${count === 1 ? 'agent' : 'agents'} moved to Unassigned`,
    emptyHint: 'Drag agents here',
    headingTip: 'Drop agents here · double-click to rename'
  }
}

