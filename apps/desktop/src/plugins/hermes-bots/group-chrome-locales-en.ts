export interface GroupChatChromeMessages {
  createAndJoin: string
  deleting: string
  deletedLabel: string
  hideHandle: string
  showHandle: string
  replyTo: (name: string) => string
  ownAnswerPlaceholder: string
  answerPlaceholder: string
  sending: string
  answer: string
  activityUnknown: string
  activityBot: string
  activitySlotWait: string
  activityUserQueued: string
  activityUserStopped: string
  activityQueued: string
  activityWorking: string
  activityReplied: string
  activityPassed: string
  activityTimedOut: string
  activityFailed: string
  activityCancelled: string
  activitySettled: string
  activityCapped: string
  activityDelivered: string
  activityHeld: string
  activityStopped: string
}

export const GROUP_CHAT_CHROME_EN: GroupChatChromeMessages = {
    createAndJoin: "Create & join",
    deleting: "Deleting…",
    deletedLabel: "Deleted",
    hideHandle: "Hide full handle",
    showHandle: "Show full handle",
    replyTo: name => `Reply to ${name}`,
    ownAnswerPlaceholder: "Or type your own answer…",
    answerPlaceholder: "Type your answer…",
    sending: "Sending…",
    answer: "Answer",
    activityUnknown: "did something",
    activityBot: "A bot",
    activitySlotWait: "couldn't start — too many bots running",
    activityUserQueued: "You sent a message",
    activityUserStopped: "You stopped the group chat — remaining turns are held until resumed",
    activityQueued: "sent a message",
    activityWorking: "is working…",
    activityReplied: "replied",
    activityPassed: "passed",
    activityTimedOut: "took too long",
    activityFailed: "hit an error",
    activityCancelled: "turn interrupted by a newer message",
    activitySettled: "turn settled",
    activityCapped: "turn stopped at the round/message cap",
    activityDelivered: "delivered a late reply",
    activityHeld: "is held (stopped by you) — @mention it or say resume to release",
    activityStopped: "stopped the group chat — remaining turns are held until resumed"
  }
