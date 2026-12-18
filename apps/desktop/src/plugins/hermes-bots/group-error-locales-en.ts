export interface GroupChatErrorMessages {
  sendRouteRequired: string
  savedMessagesUnreadable: string
  savedMessageUnreadable: string
  sendNeedsUpdate: string
  attachmentTooLarge: (name: string) => string
  attachmentFallback: string
  pastedImage: string
}

export const GROUP_CHAT_ERRORS_EN: GroupChatErrorMessages = {
    sendRouteRequired: "Sending to this group chat requires its connection, profile and group chat ID",
    savedMessagesUnreadable: "Saved group chat messages could not be read",
    savedMessageUnreadable: "A saved group chat message could not be read",
    sendNeedsUpdate: "Sending to this group chat needs an updated Desktop; restart Hermes Desktop",
    attachmentTooLarge: name => `${name}: too large (max 15MB).`,
    attachmentFallback: "attachment",
    pastedImage: "pasted image"
  }
