import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

export interface SshAgentToolsCopy {
  toggleTitle: string
  toggleDesc: string
  rowBadge: string
  noteTitle: string
  noteDesc: string
  notePlaceholder: string
  /** Badge for an SSH host annotated `agentToolsOnly` (no Hermes gateway). */
  toolOnlyBadge: string
}

const en: SshAgentToolsCopy = {
  toggleTitle: 'Allow agent tools',
  toggleDesc: 'Let your agent run terminal and file tools on this machine over SSH.',
  rowBadge: 'Agent tools',
  noteTitle: 'Description for the agent',
  noteDesc: 'Your agent reads this when it decides where to run work. New chats see changes.',
  notePlaceholder: 'Fast GPU box: use for builds and tests',
  toolOnlyBadge: 'Agent tools only'
}

const de: SshAgentToolsCopy = {
  toggleTitle: 'Agent-Tools zulassen',
  toggleDesc: 'Erlaubt dem Agenten, Terminal- und Datei-Tools per SSH auf diesem Gerät auszuführen.',
  rowBadge: 'Agent-Tools',
  noteTitle: 'Beschreibung für den Agenten',
  noteDesc: 'Der Agent liest dies, wenn er entscheidet, wo Arbeit läuft. Änderungen gelten für neue Chats.',
  notePlaceholder: 'Schneller GPU-Rechner: für Builds und Tests',
  toolOnlyBadge: 'Nur Agent-Tools'
}

const es: SshAgentToolsCopy = {
  toggleTitle: 'Permitir herramientas del agente',
  toggleDesc: 'Permite que tu agente ejecute herramientas de terminal y archivos en esta máquina por SSH.',
  rowBadge: 'Herramientas del agente',
  noteTitle: 'Descripción para el agente',
  noteDesc: 'Tu agente la lee al decidir dónde ejecutar el trabajo. Los cambios se ven en los chats nuevos.',
  notePlaceholder: 'Equipo con GPU rápida: para compilaciones y pruebas',
  toolOnlyBadge: 'Solo herramientas del agente'
}

const fr: SshAgentToolsCopy = {
  toggleTitle: "Autoriser les outils de l'agent",
  toggleDesc: "Permet à votre agent d'exécuter les outils de terminal et de fichiers sur cette machine via SSH.",
  rowBadge: "Outils de l'agent",
  noteTitle: "Description pour l'agent",
  noteDesc: 'Votre agent la lit pour décider où exécuter le travail. Les nouveaux chats voient les modifications.',
  notePlaceholder: 'Machine GPU rapide : pour les builds et les tests',
  toolOnlyBadge: "Outils de l'agent uniquement"
}

const ja: SshAgentToolsCopy = {
  toggleTitle: 'エージェントツールを許可',
  toggleDesc: 'エージェントがSSH経由でこのマシン上のターミナルとファイルツールを実行できるようにします。',
  rowBadge: 'エージェントツール',
  noteTitle: 'エージェント向けの説明',
  noteDesc: 'エージェントが作業を実行する場所を決めるときに読みます。変更は新しいチャットから反映されます。',
  notePlaceholder: '高速GPUマシン：ビルドとテスト用',
  toolOnlyBadge: 'エージェントツールのみ'
}

const zh: SshAgentToolsCopy = {
  toggleTitle: '允许代理工具',
  toggleDesc: '允许代理通过 SSH 在此机器上运行终端和文件工具。',
  rowBadge: '代理工具',
  noteTitle: '给代理的说明',
  noteDesc: '代理在决定在哪里运行任务时会阅读此说明。更改对新聊天生效。',
  notePlaceholder: '高速 GPU 机器：用于构建和测试',
  toolOnlyBadge: '仅代理工具'
}

const zhHant: SshAgentToolsCopy = {
  toggleTitle: '允許代理工具',
  toggleDesc: '允許代理透過 SSH 在此機器上執行終端機與檔案工具。',
  rowBadge: '代理工具',
  noteTitle: '給代理的說明',
  noteDesc: '代理在決定於何處執行工作時會閱讀此說明。變更對新聊天生效。',
  notePlaceholder: '高速 GPU 機器：用於建置和測試',
  toolOnlyBadge: '僅代理工具'
}

const ru: SshAgentToolsCopy = {
  toggleTitle: 'Разрешить инструменты агента',
  toggleDesc: 'Позволяет агенту запускать инструменты терминала и файлов на этой машине по SSH.',
  rowBadge: 'Инструменты агента',
  noteTitle: 'Описание для агента',
  noteDesc: 'Агент читает его, когда решает, где выполнять работу. Изменения видны в новых чатах.',
  notePlaceholder: 'Быстрая машина с GPU: для сборок и тестов',
  toolOnlyBadge: 'Только инструменты агента'
}

const ar: SshAgentToolsCopy = {
  toggleTitle: 'السماح بأدوات الوكيل',
  toggleDesc: 'اسمح لوكيلك بتشغيل أدوات الطرفية والملفات على هذا الجهاز عبر SSH.',
  rowBadge: 'أدوات الوكيل',
  noteTitle: 'وصف للوكيل',
  noteDesc: 'يقرأه وكيلك عند تحديد مكان تشغيل العمل. تظهر التغييرات في المحادثات الجديدة.',
  notePlaceholder: 'جهاز سريع بمعالج رسومات: لعمليات البناء والاختبارات',
  toolOnlyBadge: 'أدوات الوكيل فقط'
}

const ptBR: SshAgentToolsCopy = {
  toggleTitle: 'Permitir ferramentas do agente',
  toggleDesc: 'Deixa seu agente executar ferramentas de terminal e de arquivos nesta máquina via SSH.',
  rowBadge: 'Ferramentas do agente',
  toolOnlyBadge: 'Só ferramentas de agente',
  noteTitle: 'Descrição para o agente',
  noteDesc: 'Seu agente lê isso ao decidir onde executar o trabalho. Novos chats veem as mudanças.',
  notePlaceholder: 'Servidor com GPU rápida: use para builds e testes'
}

const COPY: Record<BundledLocale, SshAgentToolsCopy> = { en, de, es, fr, ja, zh, 'zh-hant': zhHant, ru, ar, 'pt-br': ptBR }

export const sshAgentToolsCopy = redesignCopy('sshAgentTools', COPY)

export function useSshAgentToolsCopy(): SshAgentToolsCopy {
  return sshAgentToolsCopy(useI18n().locale)
}
