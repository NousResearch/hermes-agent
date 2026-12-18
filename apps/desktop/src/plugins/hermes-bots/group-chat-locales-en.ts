import { GROUP_CHAT_CHROME_EN, type GroupChatChromeMessages } from './group-chrome-locales-en'
import { GROUP_CHAT_ERRORS_EN, type GroupChatErrorMessages } from './group-error-locales-en'

/** Shared group chat copy, including the Desktop member picker and roster. */
export interface GroupChatMessages extends GroupChatChromeMessages, GroupChatErrorMessages {
  mentionBot: string
  mentionEveryone: string
  mentionUser: string
  createDesc: (max: number) => string
  manageMembersDesc: (max: number, group: string) => string
  deleteDesc: (group: string) => string
  memberSizeError: (max: number) => string
  manageMembers: string
  remoteMemberLocked: string
  memberNameConflict: string
  memberUnavailable: string
  memberEditBusy: string
  memberEditFailed: string
  saveMembers: string
  deleted: (group: string) => string
  globalCount: (count: number) => string
  noBots: string
  noBotsMatch: (query: string) => string
  createBotFirst: string
  /** Lead-in when bots exist but none can be seated; each is listed with its reason. */
  noSeatableBots: string
  /** Lead-in for the bots listed under the seatable ones that cannot join here, each with its reason. */
  cannotJoinHere: string
  /** The picked-bots row before anything is picked (redesign). */
  nonePicked: string
  /** Why a bot on this connection is missing from the picker: the gateway's `seatable_profiles` excludes it. */
  unseatableHere: string
  startInComposer: () => string
  memberAdded: (bot: string, group: string) => string
  memberRemoved: (bot: string, group: string) => string
  newGroup: string
  namePlaceholder: string
  created: (group: string, count: number) => string
  memberGroups: (groups: string) => string
  createAction: string
  browserCommentsAdded: (count: number, group: string) => string
  memberCount: (count: number) => string
  allHeldStatus: (count: number) => string
  availableCount: (available: number, total: number) => string
  disbandDescPrefix: string
  disbandDescSuffix: (count: number) => string
  pinGroup: string
  unpinGroup: string
  groupPinned: (group: string) => string
  groupUnpinned: (group: string) => string
}

export const GROUP_CHAT_LOCALE_EN: GroupChatMessages = {
    ...GROUP_CHAT_CHROME_EN,
    ...GROUP_CHAT_ERRORS_EN,
    mentionBot: 'Bot in this group chat',
    mentionEveryone: 'Everyone in the group chat',
    mentionUser: 'You — the group chat is waiting on a human',
    createDesc: max => `Pick 2–${max} bots. Local memberships sync through each bot profile; for bots on other computers, membership is saved in this group chat only.`,
    manageMembersDesc: (max, group) => `Pick 2–${max} bots for “${group}”. The group chat, its history and its member sessions stay as they are.`,
    deleteDesc: group => `This removes “${group}” from its bots and clears the shared group chat history. The bots and their individual chats are kept.`,
    memberSizeError: max => `A group chat needs between 2 and ${max} bots`,
    manageMembers: 'Manage members',
    remoteMemberLocked: 'On another gateway · kept in this group chat',
    memberNameConflict: 'This name or handle is already in use in this group chat.',
    memberUnavailable: 'No longer available. Uncheck it or wait for it to return to save.',
    memberEditBusy: 'Finish or stop the current group chat work before editing members.',
    memberEditFailed: 'Couldn’t save the group chat members. Try again.',
    saveMembers: 'Save members',
    deleted: group => `Deleted group “${group}”`,
    globalCount: count => `${count} global group chat${count === 1 ? '' : 's'}`,
    noBots: 'No bots in this group chat',
    noBotsMatch: query => `No bots match “${query}”`,
    createBotFirst: 'No bots yet — create one first.',
    noSeatableBots: 'None of your bots can join a group chat here yet:',
    cannotJoinHere: 'These bots can’t join a group chat here:',
    nonePicked: 'No bots picked yet',
    unseatableHere: 'this gateway doesn’t seat it in group chats — it isn’t served here, or it’s being retired',
    startInComposer: () => 'New group chats start in the group composer.',
    memberAdded: (bot, group) => `${bot} added to “${group}”`,
    memberRemoved: (bot, group) => `${bot} removed from “${group}”`,
    newGroup: 'New group…',
    namePlaceholder: 'Group name (e.g. Research)',
    created: (group, count) => `“${group}” created with ${count} bot${count === 1 ? '' : 's'}`,
    memberGroups: groups => `in ${groups}`,
    createAction: 'Create group',
    browserCommentsAdded: (count, group) => `${count} browser comment${count === 1 ? '' : 's'} added to ${group}. Review the new thread draft before sending.`,
    memberCount: count => `${count} bot${count === 1 ? '' : 's'}`,
    allHeldStatus: count => count === 1 ? 'The bot is paused' : `All ${count} bots are paused`,
    availableCount: (available, total) => `${available} of ${total} available`,
    disbandDescPrefix: 'This removes the ',
    disbandDescSuffix: count => ` grouping from its ${count} bot${count === 1 ? '' : 's'} and clears the shared group chat log. ${count === 1 ? 'The bot itself and its per-group sessions are' : 'The bots themselves and their per-group sessions are'} kept.`,
    pinGroup: 'Pin to top',
    unpinGroup: 'Unpin',
    groupPinned: group => `${group} pinned to top`,
    groupUnpinned: group => `${group} unpinned`
  }
