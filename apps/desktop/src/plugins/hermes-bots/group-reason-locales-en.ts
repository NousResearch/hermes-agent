export interface GroupReasonMessages {
  reasonMemberUnavailable: string
  reasonRuntimeOffline: string
  reasonQueuedExpired: string
  reasonDeliveryTimeout: string
  reasonAgentBlocked: string
  reasonCancelled: string
  reasonProviderAuth: string
  reasonProviderQuota: string
  reasonProviderRate: string
  reasonProviderServer: string
  reasonContextOverflow: string
  reasonMissingConfig: string
  reasonModelUnavailable: string
  reasonTargetScope: string
  reasonSuperseded: string
  reasonDeadline: string
  reasonPrepareFailed: string
  reasonSlotWait: string
  reasonTargetBusy: string
  reasonGatewayRestarted: string
}


export const GROUP_REASON_EN: GroupReasonMessages = {
    reasonMemberUnavailable: "The bot is unavailable",
    reasonRuntimeOffline: "The bot is offline",
    reasonQueuedExpired: "The queued turn expired",
    reasonDeliveryTimeout: "The reply did not arrive in time",
    reasonAgentBlocked: "The bot is blocked",
    reasonCancelled: "The turn was cancelled",
    reasonProviderAuth: "The provider refused access",
    reasonProviderQuota: "The provider quota has been reached",
    reasonProviderRate: "The provider is receiving too many requests",
    reasonProviderServer: "The provider encountered an error",
    reasonContextOverflow: "The conversation is too long for the model",
    reasonMissingConfig: "Required settings are missing",
    reasonModelUnavailable: "The selected model is unavailable",
    reasonTargetScope: "The bot could not access its credentials",
    reasonSuperseded: "A newer message replaced this turn",
    reasonDeadline: "The turn exceeded its time limit",
    reasonPrepareFailed: "The bots could not be started",
    reasonSlotWait: "Too many bots are running",
    reasonTargetBusy: "The bot is busy",
    reasonGatewayRestarted: "The bot’s gateway restarted",
}
