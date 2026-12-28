import type { PortalGlyphState } from '@/components/ui/portal-status-glyph'
import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import { isLive, type MachineUpdateRun } from '@/lib/machine-update-rules'

/** Copy for a machine's update while it runs, and for how it ended. It never says "machine": the
 *  classic shell shows these lines too, and calls one an instance. */
export interface MachineUpdateCopy {
  /** What each of the five steps is doing, in order. */
  steps: readonly [string, string, string, string, string]
  stepOf: (step: number) => string
  waiting: (count: number) => string
  /** Waiting, but the machine does not say for how much. */
  waitingUnknown: string
  updating: string
  reaching: string
  done: (version: null | string) => string
  /** It is updated, and `step` (the machine's own words) is left to the user. */
  owed: (step: null | string) => string
  failed: (reason: null | string) => string
  cancelled: string
  unknown: string
  signIn: string
  /** The row's connection status during the restart that ends an update. */
  restarting: string
  buttonUpdating: string
  buttonRetry: string
  buttonCheck: string
}

const en: MachineUpdateCopy = {
  steps: ['Getting ready…', 'Downloading…', 'Installing…', 'Building…', 'Restarting…'],
  stepOf: step => `step ${step} of 5`,
  waiting: count => (count === 1 ? 'Waiting for 1 running task' : `Waiting for ${count} running tasks`),
  waitingUnknown: 'Waiting for running work',
  updating: 'Updating…',
  reaching: 'Trying to reach it again…',
  done: version => (version ? `Updated to v${version}` : 'Updated'),
  owed: step => (step ? `Updated, but one step is left: ${step}` : 'Updated, but one step is left'),
  failed: reason => (reason ? `Update failed: ${reason}` : 'Update failed'),
  cancelled: 'Update cancelled',
  unknown: 'Couldn’t confirm this update',
  signIn: 'Sign in to see this update',
  restarting: 'Restarting',
  buttonUpdating: 'Updating',
  buttonRetry: 'Retry',
  buttonCheck: 'Check again'
}

const de: MachineUpdateCopy = {
  steps: ['Wird vorbereitet…', 'Wird heruntergeladen…', 'Wird installiert…', 'Wird erstellt…', 'Wird neu gestartet…'],
  stepOf: step => `Schritt ${step} von 5`,
  waiting: count => (count === 1 ? 'Wartet auf 1 laufende Aufgabe' : `Wartet auf ${count} laufende Aufgaben`),
  waitingUnknown: 'Wartet auf laufende Arbeit',
  updating: 'Wird aktualisiert…',
  reaching: 'Verbindung wird erneut versucht…',
  done: version => (version ? `Auf v${version} aktualisiert` : 'Aktualisiert'),
  owed: step => (step ? `Aktualisiert, ein Schritt fehlt noch: ${step}` : 'Aktualisiert, ein Schritt fehlt noch'),
  failed: reason => (reason ? `Update fehlgeschlagen: ${reason}` : 'Update fehlgeschlagen'),
  cancelled: 'Update abgebrochen',
  unknown: 'Dieses Update konnte nicht bestätigt werden',
  signIn: 'Melde dich an, um dieses Update zu sehen',
  restarting: 'Startet neu',
  buttonUpdating: 'Wird aktualisiert',
  buttonRetry: 'Erneut versuchen',
  buttonCheck: 'Erneut prüfen'
}

const es: MachineUpdateCopy = {
  steps: ['Preparando…', 'Descargando…', 'Instalando…', 'Compilando…', 'Reiniciando…'],
  stepOf: step => `paso ${step} de 5`,
  waiting: count => (count === 1 ? 'Esperando 1 tarea en curso' : `Esperando ${count} tareas en curso`),
  waitingUnknown: 'Esperando el trabajo en curso',
  updating: 'Actualizando…',
  reaching: 'Intentando conectar de nuevo…',
  done: version => (version ? `Actualizado a v${version}` : 'Actualizado'),
  owed: step => (step ? `Actualizado, pero queda un paso: ${step}` : 'Actualizado, pero queda un paso'),
  failed: reason => (reason ? `La actualización falló: ${reason}` : 'La actualización falló'),
  cancelled: 'Actualización cancelada',
  unknown: 'No se pudo confirmar esta actualización',
  signIn: 'Inicia sesión para ver esta actualización',
  restarting: 'Reiniciando',
  buttonUpdating: 'Actualizando',
  buttonRetry: 'Reintentar',
  buttonCheck: 'Comprobar de nuevo'
}

const fr: MachineUpdateCopy = {
  steps: ['Préparation…', 'Téléchargement…', 'Installation…', 'Compilation…', 'Redémarrage…'],
  stepOf: step => `étape ${step} sur 5`,
  waiting: count => (count === 1 ? 'En attente d’une tâche en cours' : `En attente de ${count} tâches en cours`),
  waitingUnknown: 'En attente du travail en cours',
  updating: 'Mise à jour…',
  reaching: 'Nouvelle tentative de connexion…',
  done: version => (version ? `Mis à jour vers v${version}` : 'Mis à jour'),
  owed: step => (step ? `Mis à jour, mais il reste une étape : ${step}` : 'Mis à jour, mais il reste une étape'),
  failed: reason => (reason ? `Échec de la mise à jour : ${reason}` : 'Échec de la mise à jour'),
  cancelled: 'Mise à jour annulée',
  unknown: 'Impossible de confirmer cette mise à jour',
  signIn: 'Connectez-vous pour voir cette mise à jour',
  restarting: 'Redémarrage',
  buttonUpdating: 'Mise à jour',
  buttonRetry: 'Réessayer',
  buttonCheck: 'Vérifier à nouveau'
}

const ja: MachineUpdateCopy = {
  steps: ['準備中…', 'ダウンロード中…', 'インストール中…', 'ビルド中…', '再起動中…'],
  stepOf: step => `ステップ ${step}/5`,
  waiting: count => `実行中のタスク ${count} 件の完了を待っています`,
  waitingUnknown: '実行中の作業の完了を待っています',
  updating: 'アップデート中…',
  reaching: '再接続しています…',
  done: version => (version ? `v${version} にアップデートしました` : 'アップデートしました'),
  owed: step =>
    step
      ? `アップデートしました。残りの手順が 1 つあります：${step}`
      : 'アップデートしました。残りの手順が 1 つあります',
  failed: reason => (reason ? `アップデートに失敗しました：${reason}` : 'アップデートに失敗しました'),
  cancelled: 'アップデートをキャンセルしました',
  unknown: 'このアップデートを確認できませんでした',
  signIn: 'このアップデートを見るにはサインインしてください',
  restarting: '再起動中',
  buttonUpdating: 'アップデート中',
  buttonRetry: '再試行',
  buttonCheck: 'もう一度確認'
}

const zh: MachineUpdateCopy = {
  steps: ['正在准备…', '正在下载…', '正在安装…', '正在构建…', '正在重启…'],
  stepOf: step => `第 ${step} 步，共 5 步`,
  waiting: count => `正在等待 ${count} 个运行中的任务`,
  waitingUnknown: '正在等待运行中的工作',
  updating: '正在更新…',
  reaching: '正在尝试重新连接…',
  done: version => (version ? `已更新到 v${version}` : '已更新'),
  owed: step => (step ? `已更新，但还剩一步：${step}` : '已更新，但还剩一步'),
  failed: reason => (reason ? `更新失败：${reason}` : '更新失败'),
  cancelled: '更新已取消',
  unknown: '无法确认此次更新',
  signIn: '登录后查看此次更新',
  restarting: '正在重启',
  buttonUpdating: '正在更新',
  buttonRetry: '重试',
  buttonCheck: '再次检查'
}

const zhHant: MachineUpdateCopy = {
  steps: ['正在準備…', '正在下載…', '正在安裝…', '正在建置…', '正在重新啟動…'],
  stepOf: step => `第 ${step} 步，共 5 步`,
  waiting: count => `正在等待 ${count} 個執行中的任務`,
  waitingUnknown: '正在等待執行中的工作',
  updating: '正在更新…',
  reaching: '正在嘗試重新連線…',
  done: version => (version ? `已更新到 v${version}` : '已更新'),
  owed: step => (step ? `已更新，但還剩一步：${step}` : '已更新，但還剩一步'),
  failed: reason => (reason ? `更新失敗：${reason}` : '更新失敗'),
  cancelled: '更新已取消',
  unknown: '無法確認此次更新',
  signIn: '登入後查看此次更新',
  restarting: '正在重新啟動',
  buttonUpdating: '正在更新',
  buttonRetry: '重試',
  buttonCheck: '再次檢查'
}

const ru: MachineUpdateCopy = {
  steps: ['Подготовка…', 'Загрузка…', 'Установка…', 'Сборка…', 'Перезапуск…'],
  stepOf: step => `шаг ${step} из 5`,
  waiting: count => `Ожидание выполняемых задач: ${count}`,
  waitingUnknown: 'Ожидание выполняемой работы',
  updating: 'Обновление…',
  reaching: 'Повторное подключение…',
  done: version => (version ? `Обновлено до v${version}` : 'Обновлено'),
  owed: step => (step ? `Обновлено, но остался один шаг: ${step}` : 'Обновлено, но остался один шаг'),
  failed: reason => (reason ? `Не удалось обновить: ${reason}` : 'Не удалось обновить'),
  cancelled: 'Обновление отменено',
  unknown: 'Не удалось подтвердить это обновление',
  signIn: 'Войдите, чтобы увидеть это обновление',
  restarting: 'Перезапуск',
  buttonUpdating: 'Обновление',
  buttonRetry: 'Повторить',
  buttonCheck: 'Проверить снова'
}

const ar: MachineUpdateCopy = {
  steps: ['جارٍ التحضير…', 'جارٍ التنزيل…', 'جارٍ التثبيت…', 'جارٍ البناء…', 'جارٍ إعادة التشغيل…'],
  stepOf: step => `الخطوة ${step} من 5`,
  waiting: count => (count === 1 ? 'في انتظار مهمة واحدة جارية' : `في انتظار المهام الجارية: ${count}`),
  waitingUnknown: 'في انتظار العمل الجاري',
  updating: 'جارٍ التحديث…',
  reaching: 'جارٍ محاولة الاتصال مجددًا…',
  done: version => (version ? `تم التحديث إلى v${version}` : 'تم التحديث'),
  owed: step => (step ? `تم التحديث، وبقيت خطوة واحدة: ${step}` : 'تم التحديث، وبقيت خطوة واحدة'),
  failed: reason => (reason ? `فشل التحديث: ${reason}` : 'فشل التحديث'),
  cancelled: 'أُلغي التحديث',
  unknown: 'تعذّر تأكيد هذا التحديث',
  signIn: 'سجّل الدخول لرؤية هذا التحديث',
  restarting: 'إعادة التشغيل',
  buttonUpdating: 'جارٍ التحديث',
  buttonRetry: 'إعادة المحاولة',
  buttonCheck: 'التحقق مجددًا'
}

const COPY: Record<BundledLocale, MachineUpdateCopy> = { en, de, es, fr, ja, zh, 'zh-hant': zhHant, ru, ar }

export const machineUpdateCopy = redesignCopy('machineUpdates', COPY)

export function useMachineUpdateCopy(): MachineUpdateCopy {
  return machineUpdateCopy(useI18n().locale)
}

/** Silence after which the row says it is trying to reach the machine. */
const QUIET_MS = 60_000

export interface MachineUpdateFacts {
  /** The machine's own words: why it failed, or the step it left. */
  message?: string
  /** What it runs now, once it is up to date. */
  version?: null | string
}

export interface MachineUpdateView {
  mark: null | PortalGlyphState
  /** "step 4 of 5", when the machine reports its steps. */
  step: null | string
  text: string
}

function liveView(run: MachineUpdateRun, copy: MachineUpdateCopy): Omit<MachineUpdateView, 'mark'> {
  if (run.silentMs >= QUIET_MS) {
    return { step: null, text: copy.reaching }
  }

  if (run.phase === 'waiting') {
    return { step: null, text: run.waitingCount ? copy.waiting(run.waitingCount) : copy.waitingUnknown }
  }

  const step = run.step ?? (run.phase === 'starting' ? 1 : null)

  return step === null ? { step: null, text: copy.updating } : { step: copy.stepOf(step), text: copy.steps[step - 1]! }
}

/** What a run says, wherever it says it: the row, the toast and the screen reader. */
export function machineUpdateView(
  run: MachineUpdateRun,
  copy: MachineUpdateCopy,
  { message = '', version = null }: MachineUpdateFacts = {}
): MachineUpdateView {
  if (isLive(run)) {
    return { mark: 'working', ...liveView(run, copy) }
  }

  if (run.phase === 'done') {
    return run.owed
      ? { mark: 'needs-input', step: null, text: copy.owed(message || null) }
      : { mark: 'done', step: null, text: copy.done(version) }
  }

  if (run.phase === 'failed') {
    return { mark: 'failed', step: null, text: copy.failed(message || null) }
  }

  if (run.phase === 'cancelled') {
    return { mark: null, step: null, text: copy.cancelled }
  }

  return { mark: 'needs-input', step: null, text: run.phase === 'sign-in' ? copy.signIn : copy.unknown }
}
