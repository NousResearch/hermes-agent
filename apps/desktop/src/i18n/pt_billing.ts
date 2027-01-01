import type { BillingTranslations } from './types_billing'

// Billing copy shared by the thread and composer, spread into pt.ts.
export const ptBilling: BillingTranslations = {
  freePlanLimit: {
    title: 'Você atingiu o limite gratuito',
    body: time =>
      (time ? `O seu uso gratuito renova em ${time}. ` : '') +
      'Os planos começam em $20/mês com uso incluso em qualquer modelo e com o Hermes na nuvem, que continua trabalhando quando o seu computador está desligado.',
    status: time => (time ? `Limite gratuito atingido · Renova em ${time}` : 'Limite gratuito atingido'),
    viewPlans: 'Ver planos',
    sendWhenResets: 'Enviar quando renovar',
    sendsAt: (time: string | null) => `Envia em ${time}`,
    welcomeBack: 'Bem-vindo(a) de volta! Quer que eu envie o seu prompt anterior?',
    sendPrompt: 'Enviar o prompt anterior'
  },
  billingBlock: {
    titleNous: 'Sem créditos Nous',
    titleProvider: provider => `Sem créditos — ${provider}`,
    fallbackMessage: 'A sua conta está sem créditos. Adicione créditos para continuar.',
    openBilling: 'Abrir faturamento',
    addCredits: 'Adicionar créditos',
    dismiss: 'Dispensar'
  }
}
