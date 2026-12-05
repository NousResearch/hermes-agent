import { type BundledLocale, isBundledLocale } from '@/i18n'

/** Destination names of the redesigned global Settings rail (Figma 856:1834). Classic keeps its own. */
export interface RedesignNavigationCopy {
  accountPlan: string
  gateways: string
  sessions: string
  about: string
  agentSettings: string
  agentSettingsDescription: string
  /** The settings menu's name for the Stripe subscription portal entry. */
  paymentInvoices: string
}

const COPY: Record<BundledLocale, RedesignNavigationCopy> = {
  en: {
    accountPlan: 'Account & Plan',
    gateways: 'Machines',
    sessions: 'Chats & History',
    about: 'About & Updates',
    agentSettings: 'AI Collaborator settings',
    agentSettingsDescription: 'Model, safety, memory and more, per agent',
    paymentInvoices: 'Payment & Invoices'
  },
  fr: {
    accountPlan: 'Compte et forfait',
    gateways: 'Machines',
    sessions: 'Discussions et historique',
    about: 'À propos et mises à jour',
    agentSettings: 'Réglages du collaborateur IA',
    agentSettingsDescription: 'Modèle, sécurité, mémoire et plus, par agent',
    paymentInvoices: 'Paiement et factures'
  },
  de: {
    accountPlan: 'Konto & Tarif',
    gateways: 'Rechner',
    sessions: 'Chats & Verlauf',
    about: 'Info & Updates',
    agentSettings: 'KI-Mitarbeiter-Einstellungen',
    agentSettingsDescription: 'Modell, Sicherheit, Gedächtnis und mehr, je Agent',
    paymentInvoices: 'Zahlung & Rechnungen'
  },
  es: {
    accountPlan: 'Cuenta y plan',
    gateways: 'Máquinas',
    sessions: 'Chats e historial',
    about: 'Acerca de y actualizaciones',
    agentSettings: 'Ajustes del colaborador de IA',
    agentSettingsDescription: 'Modelo, seguridad, memoria y más, por agente',
    paymentInvoices: 'Pago y facturas'
  },
  ja: {
    accountPlan: 'アカウントとプラン',
    gateways: 'マシン',
    sessions: 'チャットと履歴',
    about: '情報とアップデート',
    agentSettings: 'AI Collaborator 設定',
    agentSettingsDescription: 'モデル、安全性、メモリーなどをエージェントごとに',
    paymentInvoices: 'お支払いと請求書'
  },
  zh: {
    accountPlan: '账户与套餐',
    gateways: '机器',
    sessions: '对话与历史',
    about: '关于与更新',
    agentSettings: 'AI Collaborator 设置',
    agentSettingsDescription: '模型、安全、记忆等，按智能体设置',
    paymentInvoices: '付款与发票'
  },
  'zh-hant': {
    accountPlan: '帳戶與方案',
    gateways: '機器',
    sessions: '對話與記錄',
    about: '關於與更新',
    agentSettings: 'AI Collaborator 設定',
    agentSettingsDescription: '模型、安全、記憶等，依智慧體設定',
    paymentInvoices: '付款與發票'
  },
  ru: {
    accountPlan: 'Аккаунт и тариф',
    gateways: 'Компьютеры',
    sessions: 'Чаты и история',
    about: 'О программе и обновления',
    agentSettings: 'Настройки AI Collaborator',
    agentSettingsDescription: 'Модель, безопасность, память и другое для каждого агента',
    paymentInvoices: 'Оплата и счета'
  },
  ar: {
    accountPlan: 'الحساب والخطة',
    gateways: 'الأجهزة',
    sessions: 'المحادثات والسجل',
    about: 'حول والتحديثات',
    agentSettings: 'إعدادات AI Collaborator',
    agentSettingsDescription: 'النموذج والأمان والذاكرة والمزيد، لكل وكيل',
    paymentInvoices: 'الدفع والفواتير'
  }
}

export function redesignNavigationCopy(locale: string): RedesignNavigationCopy {
  return COPY[isBundledLocale(locale) ? locale : 'en']
}
