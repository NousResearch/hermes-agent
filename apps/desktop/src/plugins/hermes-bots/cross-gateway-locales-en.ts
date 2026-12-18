/** Creating group chats whose bots may run on other computers: every new one is run by a gateway. Every Bot Mode locale. */
export interface CrossGatewayGroupMessages {
  gatewayPeer: (owner: string, local?: boolean) => string
  pickBots: (max: number) => string
  gatewayMembership: string
  checkingPeers: string
  peerCheckFailed: (connection: string, local?: boolean) => string
  /** The owner's Hermes cannot run group chats at all. */
  ownerUpdateRequired: (place: string) => string
  /** The owner's gateway cannot seat bots from other computers. */
  ownerCannotSeatPeers: (place: string) => string
  /** A selected bot's own computer is not connected to this Desktop. */
  peerRouteMissing: string
  /** A bot's connection now reaches another Hermes installation than the bot came from. */
  peerGatewayChanged: (place: string) => string
  /** A bot's machine is offline: Manage groups cannot change its rooms. */
  groupsOffline: (connection: string, bot: string) => string
  /** A room member's machine is offline: Manage members cannot remove it. */
  memberOffline: (connection: string, bot: string) => string
  /** Save stopped because a member's machine did not take the change. */
  memberSaveFailed: (connection: string, bot: string) => string
  /** Save stopped, and putting back a change already made on a member's machine did not land. */
  memberRollbackFailed: (connection: string, bot: string) => string
  selectionElsewhere: (connection: string) => string
}

export const CROSS_GATEWAY_GROUP_LOCALE_EN: CrossGatewayGroupMessages = {
    gatewayPeer: (owner, local = false) => `Runs on ${local ? 'this device' : owner}, including when this Desktop is closed. Only text is sent to bots on other computers.`,
    pickBots: max => `Pick 2–${max} bots.`,
    gatewayMembership: 'Membership is saved with this group chat on its computer.',
    checkingPeers: 'Checking that every computer in this group chat is ready…',
    peerCheckFailed: (connection, local = false) => `Could not check ${local ? 'this device' : connection}. Make sure Hermes is running there, then retry.`,
    ownerUpdateRequired: place => `Hermes on ${place} is too old to run group chats. Update Hermes there, then retry.`,
    ownerCannotSeatPeers: place => `Hermes on ${place} can’t seat bots from other computers yet. Update Hermes there and run its gateway (hermes gateway run), then retry.`,
    peerRouteMissing: 'A selected bot’s computer isn’t connected. Reconnect it, then retry.',
    peerGatewayChanged: place => `${place} now runs a different Hermes installation than this bot came from. Reconnect it, then retry.`,
    groupsOffline: (connection, bot) => `${connection} is offline — reconnect to change ${bot}’s groups.`,
    memberOffline: (connection, bot) => `${connection} is offline — reconnect to remove ${bot}.`,
    memberSaveFailed: (connection, bot) => `Members not saved: ${connection} did not take the change for ${bot}. Nothing was changed; try again once it is reachable.`,
    memberRollbackFailed: (connection, bot) =>
      `Members not saved, and the change already made for ${bot} on ${connection} could not be undone: ${connection} may still have it. The group chat shows what ${connection} last reported; reconnect it and check the members.`,
    selectionElsewhere: connection => `These bots all live on ${connection}. Add a bot from this connection, or switch to ${connection} to start a group of its bots.`
  }
