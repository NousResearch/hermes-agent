// In-thread billing notices and the out-of-credits overlay.
export interface BillingTranslations {
  freePlanLimit: {
    title: string
    body: (time: string | null) => string
    status: (time: string | null) => string
    viewPlans: string
    sendWhenResets: string
    sendsAt: (time: string) => string
    welcomeBack: string
    sendPrompt: string
  }
  billingBlock: {
    titleNous: string
    titleProvider: (provider: string) => string
    fallbackMessage: string
    openBilling: string
    addCredits: string
    dismiss: string
  }
}
