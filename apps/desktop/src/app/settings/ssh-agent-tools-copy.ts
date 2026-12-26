import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

export interface SshAgentToolsCopy {
  toggleTitle: string
  toggleDesc: string
  rowBadge: string
}

const en: SshAgentToolsCopy = {
  toggleTitle: 'Allow agent tools',
  toggleDesc: 'Let your agent run terminal and file tools on this machine over SSH.',
  rowBadge: 'Agent tools'
}

const de: SshAgentToolsCopy = {
  toggleTitle: 'Agent-Tools zulassen',
  toggleDesc: 'Erlaubt dem Agenten, Terminal- und Datei-Tools per SSH auf diesem Gerät auszuführen.',
  rowBadge: 'Agent-Tools'
}

const es: SshAgentToolsCopy = {
  toggleTitle: 'Permitir herramientas del agente',
  toggleDesc: 'Permite que tu agente ejecute herramientas de terminal y archivos en esta máquina por SSH.',
  rowBadge: 'Herramientas del agente'
}

const fr: SshAgentToolsCopy = {
  toggleTitle: "Autoriser les outils de l'agent",
  toggleDesc: "Permet à votre agent d'exécuter les outils de terminal et de fichiers sur cette machine via SSH.",
  rowBadge: "Outils de l'agent"
}

const ja: SshAgentToolsCopy = {
  toggleTitle: 'エージェントツールを許可',
  toggleDesc: 'エージェントがSSH経由でこのマシン上のターミナルとファイルツールを実行できるようにします。',
  rowBadge: 'エージェントツール'
}

const zh: SshAgentToolsCopy = {
  toggleTitle: '允许代理工具',
  toggleDesc: '允许代理通过 SSH 在此机器上运行终端和文件工具。',
  rowBadge: '代理工具'
}

const zhHant: SshAgentToolsCopy = {
  toggleTitle: '允許代理工具',
  toggleDesc: '允許代理透過 SSH 在此機器上執行終端機與檔案工具。',
  rowBadge: '代理工具'
}

const ru: SshAgentToolsCopy = {
  toggleTitle: 'Разрешить инструменты агента',
  toggleDesc: 'Позволяет агенту запускать инструменты терминала и файлов на этой машине по SSH.',
  rowBadge: 'Инструменты агента'
}

const ar: SshAgentToolsCopy = {
  toggleTitle: 'السماح بأدوات الوكيل',
  toggleDesc: 'اسمح لوكيلك بتشغيل أدوات الطرفية والملفات على هذا الجهاز عبر SSH.',
  rowBadge: 'أدوات الوكيل'
}

const COPY: Record<BundledLocale, SshAgentToolsCopy> = { cs: {
    toggleTitle: 'Povolit nástroje agenta',
    toggleDesc: 'Povolte agentovi na tomto počítači používat terminál a pracovat se soubory přes SSH.',
    rowBadge: 'Nástroje agenta'
  },
  en, de, es, fr, ja, zh, 'zh-hant': zhHant, ru, ar }

export const sshAgentToolsCopy = redesignCopy('sshAgentTools', COPY)

export function useSshAgentToolsCopy(): SshAgentToolsCopy {
  return sshAgentToolsCopy(useI18n().locale)
}
