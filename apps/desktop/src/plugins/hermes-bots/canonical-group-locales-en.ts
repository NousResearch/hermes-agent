import { GROUP_REASON_EN, type GroupReasonMessages } from './group-reason-locales-en'

export interface CanonicalGroupMessages extends GroupReasonMessages {
  members: string
  roomStopped: string
  roomDisbanded: string
  memberAdded: string
  memberRemoved: string
  authorityLost: string
  workLimitReached: string
  turnFailed: string
  turnCancelled: string
  turnDeferred: string
  turnNoAnswer: string
  memberUnavailable: string
  openGroup: string
  loadingGroup: string
  loadingGroups: string
  emptyGroups: string
  driverUnavailable: string
  invalidLogCursor: string
  allowOnce: string
  deny: string
  discardUnknown: string
  discardWarning: string
  discardStopPending: string
  retryBusy: string
  discardPeerUnreachable: string
  discardPeerUpdateRequired: string
  confirmDiscard: string
  unconfirmedSend: string
  restoredPendingSend: string
  groupMessage: string
  attachFiles: string
  removeAttachment: string
  uploadFailed: string
  memberWorking: string
  memberQueued: string
  groupWorking: string
  statusWorking: string
  statusStalled: string
  statusReplied: string
  statusPassed: string
  statusFailed: string
  statusCancelled: string
  statusUnavailable: string
  statusIdle: string
  you: string
  roundOf: string
  round: string
  cycleWorking: string
  cycleSettled: string
  cycleBounded: string
  cycleMessageCap: string
  cycleStopped: string
  typing: string
  typingTool: string
  handoff: string
  replyTo: string
  replyingTo: string
  cancelReply: string
  composerPlaceholder: string
  groupDetails: string
  stopGroup: string
  /** The room Stop's visible word. It must appear inside `stopGroup`, the button's accessible
   *  name, so speech control can select it by what it shows (the core `stop` word does not, in ru). */
  stopShort: string
  pendingApproval: string
  pendingRetry: string
  pendingDiscard: string
  membersFixed: string
  rowWorking: string
  rowFailed: string
  rowNeedsYou: string
  lead: string
  roomSettings: string
  purposeLabel: string
  purposePlaceholder: string
  notesLabel: string
  notesPlaceholder: string
  deliveryTarget: string
  scheduledPost: string
  routingLabel: string
  routingEveryone: string
  routingLead: string
  routingEveryoneHint: string
  routingLeadHint: string
  leadBadge: string
  assignment: string
  assignmentFallback: string
  routedTo: string
  routedEveryone: string
  routedFallback: string
  pausedAfter: string
  continueDiscussion: string
  continued: string
  routingAuto: string
  routingAutoHint: string
  statusBlocked: string
  statusApprovals: string
  statusAttention: string
  stopped: string
  pendingActionUnconfirmed: string
  sendRefused: string
  sendStopped: string
  sendMaybe: string
  sendSettledElsewhere: string
  journalLoadFailed: string
  journalReload: string
  approvalAction: string
  approvalCommand: string
  approvalDetailsMissing: string
  checkingDriver: string
  legacyRoom: string
  startGatewayGroup: string
  createRefused: string
  createGroupSize: string
  createOtherConnection: string
  createDuplicateMember: string
  createUncertain: string
  createEnded: string
  legacyRoomElsewhere: string
  otherConnections: string
  legacyRoomBlocked: string
  groupsUnsupported: string
  groupDriverStopped: string
  groupsUnreachable: string
  earlierMessages: string
  peerTargetSetup: string
  peerSetupUpdate: string
  peerSetupApiServer: string
  peerSetupRunStorage: string
  peerSetupRoomKey: string
  peerSetupApprovals: string
  peerSetupAddress: string
  peerSetupBackground: string
  peerSetupGeneric: string
  peerJoinFailed: string
  peerJoinUnconfirmed: string
  peerJoinUnreachable: string
  peerJoinChanged: string
  readTimedOut: string
  disbandUnconfirmed: string
  disbandKept: string
  disbandPeerUnreachable: string
  disbandStopPending: string
  disbandMemberHomeUnknown: string
  disbandInProgress: string
  disbandRevokeUnsupported: string
  disbandServiceRequired: string
  peerStartWithoutRetry: string
  peerStartWithoutKept: string
  /** A new group chat whose bots from other computers did not all join; `{names}` lists them. */
  createdNotJoined: string
  peerNotJoinedBadge: string
  peerOfflineBadge: string
  peerRejoinBadge: string
  peerNotJoined: string
  peerRejoin: string
  peerAway: string
  peerRetryFailed: string
  peerJoinConnect: string
  peerStartWithout: string
  peerStartWithoutConfirm: string
  deleteGroupChat: string
  moreActions: string
  noPurpose: string
}

export const CANONICAL_GROUP_LOCALE_EN: CanonicalGroupMessages = {
    ...GROUP_REASON_EN,
    roomStopped: 'Stop requested',
    roomDisbanded: 'Group disbanded',
    memberAdded: '{name} was added to the group chat',
    memberRemoved: '{name} was removed from the group chat',
    authorityLost: 'Group ownership changed',
    workLimitReached: 'Group work limit reached',
    turnFailed: 'Turn failed',
    turnCancelled: 'Turn cancelled',
    turnDeferred: 'Turn deferred',
    turnNoAnswer: 'the bot didn’t answer in time',
    memberUnavailable: 'Member unavailable',
    members: 'Members',
    openGroup: 'Open group chat',
    loadingGroup: 'Loading group…',
    loadingGroups: 'Loading group chats…',
    emptyGroups: 'No group chats found.',
    driverUnavailable: 'This group chat isn’t available. Update or reconnect the gateway that hosts it.',
    invalidLogCursor: "Couldn't load more of this group chat's history.",
    allowOnce: 'Allow once',
    deny: 'Deny',
    discardUnknown: 'Discard turn',
    discardWarning: 'Side effects may already have occurred. Discarding does not undo them. For a bot on another computer, Discard waits for that computer to confirm the turn has stopped or never started.',
    discardStopPending: '{name} has not confirmed that its turn has stopped. The turn has been kept. Try Discard again when its computer is answering.',
    retryBusy: '{name} may still be working on this turn. Try again once it has finished.',
    discardPeerUnreachable: '{name}’s computer isn’t answering. The turn has been kept. Reconnect that computer, then try Discard again.',
    discardPeerUpdateRequired: 'Hermes on {name}’s computer is too old to confirm that this turn never started. The turn has been kept. Update Hermes on that computer, then try Discard again.',
    confirmDiscard: 'Confirm discard',
    unconfirmedSend: 'The previous send is unconfirmed. Retry its original text before sending another message.',
    restoredPendingSend: 'An unconfirmed send was restored. Retry it before sending another message.',
    groupMessage: 'Group message',
    attachFiles: 'Attach files',
    removeAttachment: 'Remove attachment',
    uploadFailed: 'Upload failed',
    memberWorking: 'Working',
    memberQueued: 'queued',
    groupWorking: 'The group is working…',
    statusWorking: 'working',
    statusStalled: 'no progress for {time}',
    statusReplied: 'replied',
    statusPassed: 'passed',
    statusFailed: 'failed',
    statusCancelled: 'cancelled',
    statusUnavailable: 'unavailable',
    statusIdle: 'idle',
    you: 'You',
    roundOf: 'Round {n} of {max}',
    round: 'Round {n}',
    cycleWorking: 'Working: {names}',
    cycleSettled: 'Settled — nobody had more to say',
    cycleBounded: 'Reached the round limit',
    cycleMessageCap: 'Reached the message limit',
    cycleStopped: 'Stopped',
    typing: '{name} is working…',
    typingTool: '{name} is running {tool}…',
    handoff: '{from} asked {to}',
    replyTo: 'Reply to {name}',
    replyingTo: 'Replying to {name}',
    cancelReply: 'Cancel reply',
    composerPlaceholder: 'Message the group — @mention to assign',
    groupDetails: 'Group details',
    stopGroup: 'Stop the group',
    stopShort: 'Stop',
    pendingApproval: '{name} is asking for approval. You decide.',
    pendingRetry: '{name}’s turn has not finished. Retry it?',
    pendingDiscard: 'Discard {name}’s turn? Work already done will not be undone.',
    membersFixed: 'Members are set when the group is created.',
    rowWorking: 'Working',
    rowFailed: 'A member failed',
    rowNeedsYou: 'Needs you',
    lead: 'Lead',
    roomSettings: 'Group chat settings',
    purposeLabel: 'Purpose',
    purposePlaceholder: 'What this group chat is for, in one line',
    notesLabel: 'Shared notes',
    notesPlaceholder: 'Facts every member should keep in mind',
    deliveryTarget: 'Scheduled jobs can post here with deliver:',
    scheduledPost: 'Scheduled',
    routingLabel: 'Who answers a message that names nobody',
    routingEveryone: 'Everyone answers',
    routingLead: 'Lead: {name}',
    routingEveryoneHint: 'Every member gets a turn, as today.',
    routingLeadHint: 'The lead picks who takes it; @mentions and @everyone still go straight to those members.',
    leadBadge: 'Lead',
    assignment: '{lead} gave this to {names}',
    assignmentFallback: '{lead} is taking this',
    routedTo: 'Assigned to {names}',
    routedEveryone: 'Assigned to everyone',
    routedFallback: 'Couldn\'t choose who answers, so everyone will',
    pausedAfter: 'Paused after {count} messages',
    continueDiscussion: 'Continue',
    continued: 'Continued',
    routingAuto: 'Pick who answers automatically',
    routingAutoHint: 'A quick model call picks who a message is for. @mentions still go straight to the people you name.',
    statusBlocked: 'Blocked',
    statusApprovals: '{count} waiting for approval',
    statusAttention: 'Needs attention: {count}',
    stopped: 'Stop requested. Turns awaiting confirmation stay visible; use Retry or Discard where offered.',
    pendingActionUnconfirmed: 'We couldn’t confirm this action. Refresh the group chat to check its status.',
    sendRefused: 'The gateway refused this message. Edit it and send again.',
    sendStopped: 'Stopped before sending. Your message is still here.',
    sendMaybe: 'This message may already have been sent. Retry sends the same message; it will not be posted twice.',
    sendSettledElsewhere: 'Another Desktop window already finished with this message. Check the conversation before sending it again.',
    journalLoadFailed: 'Saved messages couldn’t be loaded. Sending is paused so that a saved message is never sent twice.',
    journalReload: 'Try loading again',
    approvalAction: 'Action',
    approvalCommand: 'Command',
    approvalDetailsMissing: 'Action details are unavailable. Check again before allowing this.',
    checkingDriver: 'Checking group chats on this connection…',
    legacyRoom: 'Desktop ran this group chat itself, so it can’t continue on this gateway. Start a new group with the same bots: it keeps working when Desktop is closed. Earlier messages aren’t copied into it.',
    startGatewayGroup: 'Start new group',
    createRefused: 'The gateway couldn’t create this group chat.',
    createGroupSize: 'A group chat hosted on this gateway needs two to six bots.',
    createOtherConnection: 'A group chat hosted on this gateway can only seat bots on this connection.',
    createDuplicateMember: 'A group chat hosted on this gateway needs bots with different profiles and handles; @all and @everyone are reserved.',
    createUncertain: 'The gateway didn’t answer, so this group chat may already exist. Try again to open it. It won’t be created twice.',
    createEnded: 'The gateway refused this group chat, so it may have been changed or removed somewhere else. Try again to start a new one.',
    legacyRoomElsewhere: 'This group chat can’t continue here: it has bots on other computers, and a group chat hosted on this gateway seats bots from one connection only. Switch to the connection where those bots run and start a group there, or start a new group chat with bots from this connection. Earlier messages aren’t copied into a new group.',
    otherConnections: 'Bots on other connections: {connections}',
    legacyRoomBlocked: 'Desktop ran this group chat itself, so it can’t continue on this gateway, and these bots can’t form a group chat hosted on this gateway as they are (the reason is below). Start a new group chat and choose its bots. Earlier messages aren’t copied into it.',
    groupsUnsupported: 'Group chats can’t open here: Hermes on this connection’s computer is too old for them. Update Hermes on that computer and reconnect, then try again. Nothing is lost: earlier messages stay where they are.',
    groupDriverStopped: 'Group chats can’t open here right now: group chats aren’t running on this connection’s gateway. Restart or update Hermes on that computer, then try again. Nothing is lost: earlier messages stay where they are.',
    groupsUnreachable: 'Couldn’t reach this connection’s gateway to open this group chat. Check that Hermes is running there and that you’re connected, then try again. Nothing is lost: earlier messages stay where they are.',
    earlierMessages: 'Earlier messages, read only. They stay on this Desktop and aren’t copied into a new group.',
    peerTargetSetup: '{connection} can’t host a bot for a group chat on another computer yet. {reason}',
    peerSetupUpdate: 'Hermes there is too old for it. Update Hermes on that computer, then check again.',
    peerSetupApiServer: 'Its API server is off. Turn on the API server there (gateway.platforms.api_server), restart Hermes on that computer, then check again.',
    peerSetupRunStorage: 'Its API server can’t save its run records, so a message could run twice. Make sure Hermes can write to its data folder on that computer, restart Hermes there, then check again.',
    peerSetupRoomKey: 'Hermes there can’t create the key that protects access to group chats. Make sure Hermes can write to its data folder on that computer, restart Hermes there, then check again.',
    peerSetupApprovals: 'Command approvals are off there, or its settings can’t be read. Set approvals to manual or smart on that computer (approvals.mode), then check again.',
    peerSetupAddress: 'It has no address that the computer running this group chat can reach. Set gateway.room_link_url on that computer, restart Hermes there, then check again.',
    peerSetupBackground: 'Hermes there stops when its Desktop closes. Run its gateway on its own there (hermes gateway run, or install it as a service), then check again.',
    peerSetupGeneric: 'Update Hermes there, turn on its API server with an address the computer running this group chat can reach (gateway.room_link_url), and keep approvals on.',
    peerJoinFailed: '{name} hasn’t joined: {reason}',
    peerJoinUnconfirmed: 'Could not confirm whether {name} joined. Check the group chat when its computer is reachable.',
    peerJoinUnreachable: '{name} hasn’t joined: the computer running this group chat couldn’t reach its computer. Check that its computer can be reached from there without Desktop, then try again.',
    peerJoinChanged: '{name} can’t join this group chat: its computer’s bot settings changed since the group chat was created. Start a new group chat to include it.',
    readTimedOut: 'The gateway didn’t answer in time. It may be waiting for a bot’s computer. Choose Refresh to try again.',
    disbandUnconfirmed: 'We couldn’t confirm that the group chat ended. A bot’s computer may be asleep or offline. Try again once it’s back.',
    disbandKept: 'The group chat has been kept. {reason}',
    disbandPeerUnreachable: 'Its work was stopped. A member’s computer isn’t answering. Reconnect that computer, then try Disband again.',
    disbandStopPending: 'The bots in this group chat haven’t all confirmed they’ve stopped. Try Disband again once they have. For a waiting turn, use Retry or Discard if offered in the group chat.',
    disbandMemberHomeUnknown: 'The group chat may still be working, but one of its bot profiles is no longer configured on the computer running the group chat. Add that profile back to hosted_rooms.profiles so its Stop can be confirmed, then try Disband again.',
    disbandInProgress: 'Disband could not finish. Wait a moment, check the group chat, then try Disband again if needed.',
    disbandRevokeUnsupported: 'Its work was stopped. A member cannot remove its access to this group chat. Update Hermes on that member’s computer, then try Disband again.',
    disbandServiceRequired: 'Hermes must be running on the computer that runs this group chat to stop its bots and remove their access. Start or reconnect Hermes there, then try Disband again.',
    peerStartWithoutRetry: 'Use Retry for these bots in the new group chat.',
    peerStartWithoutKept: 'The new group chat was created and the original group chat has been kept. {reason} Disband the original when you’re ready.',
    createdNotJoined: 'The group chat was created, but {names} hasn’t joined yet. The group chat says why; use Retry there.',
    peerNotJoinedBadge: 'not joined',
    peerOfflineBadge: 'offline',
    peerRejoinBadge: 'access expired',
    peerNotJoined: '{name} hasn’t joined this group chat yet.',
    peerRejoin: '{name}’s access to this group chat ended. To invite it again, use Retry from a Desktop connected to its computer.',
    peerAway: '{name}’s computer could not be reached. The next message to it will try again.',
    peerRetryFailed: 'We couldn’t reconnect {name}. Check that Hermes is running on its computer, then try again.',
    peerJoinConnect: '{name} hasn’t joined: connect to the computer it runs on, then choose Retry.',
    peerStartWithout: 'Start new group chat without {name}',
    peerStartWithoutConfirm: 'A new group chat starts with the other bots. The original ends only after they all join and every original member confirms Stop and access revocation. If either step fails, both group chats stay. Earlier messages aren’t copied. Using this action again after creation makes another group chat.',
    deleteGroupChat: 'Delete group chat…',
    moreActions: 'More actions',
    noPurpose: 'Add a purpose or shared notes'
  }
