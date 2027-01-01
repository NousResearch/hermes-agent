import { type BundledLocale, type Locale, type Translations, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BlockedMachine, MachineVersion } from '@/store/machine-versions'

/** Copy for each machine's Hermes version (Settings ▸ Machines rows, About & Updates, the updates
 *  window and Update all). Redesign-only: "machine" is the redesign's noun for a Hermes backend. */
export interface MachineVersionCopy {
  version: (version: string) => string
  checking: string
  unknown: string
  upToDate: string
  updateAvailable: string
  /** The badge when both ends are known: "Update available (v1.0.2 → v1.0.3)". */
  updateAvailableMove: (from: string, to: string) => string
  cloudManaged: string
  /** The row's hint and its Update all line when Desktop will not update that machine itself. */
  updateOnRemote: string
  /** The Update all line of a machine that is updated by replacing its container. */
  updateInContainer: string
  update: string
  updating: string
  confirmTitle: (machine: string) => string
  confirmDesc: string
  started: string
  failed: string
  /** The updates window and the rail, naming the machine an update waits on. */
  machineAvailable: (machine: string) => string
  machineAvailableBody: (from: string, to: string) => string
  /** The rail's update row when updates wait on several machines. */
  machinesAvailable: (count: number) => string
  machinesTitle: string
  machineUpdates: string
  /** The tag on the machine this window is on (the list never moves it). */
  thisWindow: string
  /** The list's one button that updates every machine that is out of date. */
  updateAll: string
  updateAllTitle: string
  /** Update all's confirm button, counting the machines it updates. */
  updateAllConfirm: (count: number) => string
  updateAllDesc: string
  updateAllNothing: string
  /** Update all lists a machine it could not check, and leaves it alone. */
  updateAllUnknown: string
}

const en: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'Checking version…',
  unknown: 'Version unknown',
  upToDate: 'Up to date',
  updateAvailable: 'Update available',
  updateAvailableMove: (from, to) => `Update available (v${from} → v${to})`,
  cloudManaged: 'Updated by Hermes Cloud',
  updateOnRemote: 'Run `hermes update` on that machine',
  updateInContainer: 'Runs in a container, such as Docker: pull a newer image and recreate it',
  update: 'Update',
  updating: 'Updating…',
  confirmTitle: machine => `Update ${machine}?`,
  confirmDesc: 'Hermes updates and restarts on this machine. Chats running on it stop until it is back.',
  started: 'Update started',
  failed: 'Couldn’t update this machine',
  machineAvailable: machine => `${machine}: update available`,
  machineAvailableBody: (from, to) => `Currently on v${from}. Updating installs v${to}.`,
  machinesAvailable: count => `Updates for ${count} machines`,
  machinesTitle: 'Machines',
  machineUpdates: 'Machine updates',
  thisWindow: 'This window',
  updateAll: 'Update all',
  updateAllTitle: 'Update the machines that are out of date?',
  updateAllConfirm: count => (count === 1 ? 'Update 1 machine' : `Update ${count} machines`),
  updateAllDesc:
    'Hermes updates and restarts the machines that are out of date. Chats running on them stop until they are back.',
  updateAllNothing: 'Every machine is up to date.',
  updateAllUnknown: 'Couldn’t check, so it is left as is'
}

const de: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'Version wird geprüft…',
  unknown: 'Version unbekannt',
  upToDate: 'Aktuell',
  updateAvailable: 'Update verfügbar',
  updateAvailableMove: (from, to) => `Update verfügbar (v${from} → v${to})`,
  cloudManaged: 'Wird von Hermes Cloud aktualisiert',
  updateOnRemote: 'Auf diesem Rechner `hermes update` ausführen',
  updateInContainer: 'Läuft in einem Container, etwa Docker: neueres Image laden und Container neu erstellen',
  update: 'Aktualisieren',
  updating: 'Wird aktualisiert…',
  confirmTitle: machine => `${machine} aktualisieren?`,
  confirmDesc:
    'Hermes wird auf diesem Rechner aktualisiert und neu gestartet. Laufende Chats darauf pausieren, bis er wieder da ist.',
  started: 'Update gestartet',
  failed: 'Dieser Rechner konnte nicht aktualisiert werden',
  machineAvailable: machine => `${machine}: Update verfügbar`,
  machineAvailableBody: (from, to) => `Läuft mit v${from}. Das Update installiert v${to}.`,
  machinesAvailable: count => `Updates für ${count} Rechner`,
  machinesTitle: 'Rechner',
  machineUpdates: 'Rechner-Updates',
  thisWindow: 'Dieses Fenster',
  updateAll: 'Alle aktualisieren',
  updateAllTitle: 'Veraltete Rechner aktualisieren?',
  updateAllConfirm: count => (count === 1 ? '1 Rechner aktualisieren' : `${count} Rechner aktualisieren`),
  updateAllDesc:
    'Hermes aktualisiert die Rechner, die nicht aktuell sind, und startet sie neu. Laufende Chats darauf pausieren, bis sie wieder da sind.',
  updateAllNothing: 'Alle Rechner sind aktuell.',
  updateAllUnknown: 'Konnte nicht geprüft werden, bleibt unverändert'
}

const es: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'Comprobando versión…',
  unknown: 'Versión desconocida',
  upToDate: 'Al día',
  updateAvailable: 'Actualización disponible',
  updateAvailableMove: (from, to) => `Actualización disponible (v${from} → v${to})`,
  cloudManaged: 'Lo actualiza Hermes Cloud',
  updateOnRemote: 'Ejecuta `hermes update` en esa máquina',
  updateInContainer: 'Se ejecuta en un contenedor, como Docker: descarga una imagen más reciente y vuelve a crearlo',
  update: 'Actualizar',
  updating: 'Actualizando…',
  confirmTitle: machine => `¿Actualizar ${machine}?`,
  confirmDesc:
    'Hermes se actualiza y se reinicia en esta máquina. Los chats que se ejecutan en ella se detienen hasta que vuelva.',
  started: 'Actualización iniciada',
  failed: 'No se pudo actualizar esta máquina',
  machineAvailable: machine => `${machine}: actualización disponible`,
  machineAvailableBody: (from, to) => `Ejecuta v${from}. Al actualizar se instala v${to}.`,
  machinesAvailable: count => `Actualizaciones para ${count} máquinas`,
  machinesTitle: 'Máquinas',
  machineUpdates: 'Actualiz. máquinas',
  thisWindow: 'Esta ventana',
  updateAll: 'Actualizar todo',
  updateAllTitle: '¿Actualizar las máquinas desactualizadas?',
  updateAllConfirm: count => (count === 1 ? 'Actualizar 1 máquina' : `Actualizar ${count} máquinas`),
  updateAllDesc:
    'Hermes actualiza y reinicia las máquinas que no están al día. Los chats que se ejecutan en ellas se detienen hasta que vuelvan.',
  updateAllNothing: 'Todas las máquinas están al día.',
  updateAllUnknown: 'No se pudo comprobar, se deja como está'
}

const fr: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'Vérification de la version…',
  unknown: 'Version inconnue',
  upToDate: 'À jour',
  updateAvailable: 'Mise à jour disponible',
  updateAvailableMove: (from, to) => `Mise à jour disponible (v${from} → v${to})`,
  cloudManaged: 'Mis à jour par Hermes Cloud',
  updateOnRemote: 'Exécutez `hermes update` sur cette machine',
  updateInContainer: 'Fonctionne dans un conteneur, par exemple Docker : téléchargez une image plus récente et recréez-le',
  update: 'Mettre à jour',
  updating: 'Mise à jour…',
  confirmTitle: machine => `Mettre à jour ${machine} ?`,
  confirmDesc:
    'Hermes se met à jour et redémarre sur cette machine. Les conversations en cours dessus s’arrêtent jusqu’à son retour.',
  started: 'Mise à jour lancée',
  failed: 'Impossible de mettre à jour cette machine',
  machineAvailable: machine => `${machine} : mise à jour disponible`,
  machineAvailableBody: (from, to) => `Elle exécute v${from}. La mise à jour installe v${to}.`,
  machinesAvailable: count => `Mises à jour pour ${count} machines`,
  machinesTitle: 'Machines',
  machineUpdates: 'Màj des machines',
  thisWindow: 'Cette fenêtre',
  updateAll: 'Tout mettre à jour',
  updateAllTitle: 'Mettre à jour les machines en retard ?',
  updateAllConfirm: count => (count === 1 ? 'Mettre à jour 1 machine' : `Mettre à jour ${count} machines`),
  updateAllDesc:
    'Hermes met à jour et redémarre les machines en retard. Les conversations en cours dessus s’arrêtent jusqu’à leur retour.',
  updateAllNothing: 'Toutes les machines sont à jour.',
  updateAllUnknown: 'Vérification impossible, laissée telle quelle'
}

const ja: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'バージョンを確認中…',
  unknown: 'バージョン不明',
  upToDate: '最新',
  updateAvailable: 'アップデートあり',
  updateAvailableMove: (from, to) => `アップデートあり（v${from} → v${to}）`,
  cloudManaged: 'Hermes Cloud が更新します',
  updateOnRemote: 'そのマシンで `hermes update` を実行',
  updateInContainer: 'Docker などのコンテナで動作中です。新しいイメージを取得してコンテナを再作成してください',
  update: 'アップデート',
  updating: 'アップデート中…',
  confirmTitle: machine => `${machine} をアップデートしますか？`,
  confirmDesc: 'このマシンで Hermes を更新して再起動します。実行中のチャットは再開まで止まります。',
  started: 'アップデートを開始しました',
  failed: 'このマシンをアップデートできませんでした',
  machineAvailable: machine => `${machine}：アップデートあり`,
  machineAvailableBody: (from, to) => `現在 v${from}。アップデートで v${to} をインストールします。`,
  machinesAvailable: count => `${count} 台のマシンにアップデートあり`,
  machinesTitle: 'マシン',
  machineUpdates: 'マシンの更新',
  thisWindow: 'このウィンドウ',
  updateAll: 'すべてアップデート',
  updateAllTitle: '古いマシンをアップデートしますか？',
  updateAllConfirm: count => `${count} 台をアップデート`,
  updateAllDesc: '最新でないマシンの Hermes を更新して再起動します。実行中のチャットは再開まで止まります。',
  updateAllNothing: 'すべてのマシンが最新です。',
  updateAllUnknown: '確認できないため、そのままにします'
}

const zh: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: '正在检查版本…',
  unknown: '版本未知',
  upToDate: '已是最新',
  updateAvailable: '有可用更新',
  updateAvailableMove: (from, to) => `有可用更新（v${from} → v${to}）`,
  cloudManaged: '由 Hermes Cloud 更新',
  updateOnRemote: '在该机器上运行 `hermes update`',
  updateInContainer: '在 Docker 等容器中运行：请拉取较新的镜像并重新创建容器',
  update: '更新',
  updating: '正在更新…',
  confirmTitle: machine => `更新 ${machine}？`,
  confirmDesc: 'Hermes 会在这台机器上更新并重启。其上正在运行的对话会暂停，直到它恢复。',
  started: '已开始更新',
  failed: '无法更新这台机器',
  machineAvailable: machine => `${machine}：有可用更新`,
  machineAvailableBody: (from, to) => `当前运行 v${from}。更新将安装 v${to}。`,
  machinesAvailable: count => `${count} 台机器有可用更新`,
  machinesTitle: '机器',
  machineUpdates: '机器更新',
  thisWindow: '此窗口',
  updateAll: '全部更新',
  updateAllTitle: '更新版本落后的机器？',
  updateAllConfirm: count => `更新 ${count} 台机器`,
  updateAllDesc: 'Hermes 会更新并重启版本落后的机器。其上正在运行的对话会暂停，直到它们恢复。',
  updateAllNothing: '所有机器都已是最新。',
  updateAllUnknown: '无法检查，保持不变'
}

const zhHant: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: '正在檢查版本…',
  unknown: '版本未知',
  upToDate: '已是最新',
  updateAvailable: '有可用更新',
  updateAvailableMove: (from, to) => `有可用更新（v${from} → v${to}）`,
  cloudManaged: '由 Hermes Cloud 更新',
  updateOnRemote: '在該機器上執行 `hermes update`',
  updateInContainer: '在 Docker 等容器中執行：請拉取較新的映像並重新建立容器',
  update: '更新',
  updating: '正在更新…',
  confirmTitle: machine => `更新 ${machine}？`,
  confirmDesc: 'Hermes 會在這台機器上更新並重新啟動。其上正在執行的對話會暫停，直到它恢復。',
  started: '已開始更新',
  failed: '無法更新這台機器',
  machineAvailable: machine => `${machine}：有可用更新`,
  machineAvailableBody: (from, to) => `目前執行 v${from}。更新將安裝 v${to}。`,
  machinesAvailable: count => `${count} 台機器有可用更新`,
  machinesTitle: '機器',
  machineUpdates: '機器更新',
  thisWindow: '此視窗',
  updateAll: '全部更新',
  updateAllTitle: '更新版本落後的機器？',
  updateAllConfirm: count => `更新 ${count} 台機器`,
  updateAllDesc: 'Hermes 會更新並重新啟動版本落後的機器。其上正在執行的對話會暫停，直到它們恢復。',
  updateAllNothing: '所有機器都已是最新。',
  updateAllUnknown: '無法檢查，維持不變'
}

const ru: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'Проверка версии…',
  unknown: 'Версия неизвестна',
  upToDate: 'Актуально',
  updateAvailable: 'Доступно обновление',
  updateAvailableMove: (from, to) => `Доступно обновление (v${from} → v${to})`,
  cloudManaged: 'Обновляется Hermes Cloud',
  updateOnRemote: 'Запустите `hermes update` на этой машине',
  updateInContainer: 'Работает в контейнере, например Docker: загрузите более новый образ и пересоздайте контейнер',
  update: 'Обновить',
  updating: 'Обновление…',
  confirmTitle: machine => `Обновить ${machine}?`,
  confirmDesc:
    'Hermes обновится и перезапустится на этой машине. Запущенные на ней чаты остановятся, пока она не вернётся.',
  started: 'Обновление запущено',
  failed: 'Не удалось обновить эту машину',
  machineAvailable: machine => `${machine}: доступно обновление`,
  machineAvailableBody: (from, to) => `Сейчас v${from}. Обновление установит v${to}.`,
  machinesAvailable: count => `Обновления для машин: ${count}`,
  machinesTitle: 'Машины',
  machineUpdates: 'Обновления машин',
  thisWindow: 'Это окно',
  updateAll: 'Обновить все',
  updateAllTitle: 'Обновить устаревшие машины?',
  updateAllConfirm: count => `Обновить машины: ${count}`,
  updateAllDesc:
    'Hermes обновит и перезапустит отстающие машины. Запущенные на них чаты остановятся, пока они не вернутся.',
  updateAllNothing: 'Все машины в актуальном состоянии.',
  updateAllUnknown: 'Не удалось проверить, остаётся как есть'
}

const ar: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'جارٍ التحقق من الإصدار…',
  unknown: 'الإصدار غير معروف',
  upToDate: 'محدّث',
  updateAvailable: 'يتوفر تحديث',
  updateAvailableMove: (from, to) => `يتوفر تحديث (v${from} → v${to})`,
  cloudManaged: 'يحدّثه Hermes Cloud',
  updateOnRemote: 'شغّل `hermes update` على ذلك الجهاز',
  updateInContainer: 'يعمل في حاوية مثل Docker: اسحب صورة أحدث وأعد إنشاء الحاوية',
  update: 'تحديث',
  updating: 'جارٍ التحديث…',
  confirmTitle: machine => `تحديث ${machine}؟`,
  confirmDesc: 'سيُحدَّث Hermes ويُعاد تشغيله على هذا الجهاز. تتوقف المحادثات الجارية عليه حتى يعود.',
  started: 'بدأ التحديث',
  failed: 'تعذّر تحديث هذا الجهاز',
  machineAvailable: machine => `${machine}: يتوفر تحديث`,
  machineAvailableBody: (from, to) => `يعمل بالإصدار v${from}. يثبّت التحديث الإصدار v${to}.`,
  machinesAvailable: count => `تحديثات لـ ${count} أجهزة`,
  machinesTitle: 'الأجهزة',
  machineUpdates: 'تحديثات الأجهزة',
  thisWindow: 'هذه النافذة',
  updateAll: 'تحديث الكل',
  updateAllTitle: 'تحديث الأجهزة المتأخرة؟',
  updateAllConfirm: count => (count === 1 ? 'تحديث جهاز واحد' : `تحديث ${count} أجهزة`),
  updateAllDesc: 'يحدّث Hermes الأجهزة المتأخرة ويعيد تشغيلها. تتوقف المحادثات الجارية عليها حتى تعود.',
  updateAllNothing: 'كل الأجهزة محدّثة.',
  updateAllUnknown: 'تعذّر التحقق، فيبقى كما هو'
}

const ptBR: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'Verificando a versão…',
  unknown: 'Versão desconhecida',
  upToDate: 'Em dia',
  updateInContainer: 'Roda em um container, como Docker: baixe uma imagem mais nova e recrie o container',
  updateAvailable: 'Atualização disponível',
  updateAvailableMove: (from, to) => `Atualização disponível (v${from} → v${to})`,
  cloudManaged: 'Atualizado pelo Hermes Cloud',
  update: 'Atualizar',
  updating: 'Atualizando…',
  confirmTitle: machine => `Atualizar ${machine}?`,
  confirmDesc:
    'O Hermes será atualizado e reiniciado nesta máquina. Os chats em execução nela param até ela voltar.',
  started: 'Atualização iniciada',
  failed: 'Não foi possível atualizar esta máquina',
  machineAvailable: machine => `${machine}: atualização disponível`,
  machineAvailableBody: (from, to) => `Atualmente está na v${from}. A atualização instala a v${to}.`,
  machinesAvailable: count => `Atualizações para ${count} máquinas`,
  machinesTitle: 'Máquinas',
  thisWindow: 'Esta janela',
  updateAll: 'Atualizar tudo',
  updateAllTitle: 'Atualizar as máquinas que estão desatualizadas?',
  updateAllConfirm: count => (count === 1 ? 'Atualizar 1 máquina' : `Atualizar ${count} máquinas`),
  updateAllDesc:
    'O Hermes atualiza e reinicia as máquinas desatualizadas. Os chats em execução nelas param até elas voltarem.',
  updateAllNothing: 'Todas as máquinas estão em dia.',
  updateAllUnknown: 'Não foi possível verificar, então fica como está',
  updateOnRemote: 'Execute `hermes update` nessa máquina',
  machineUpdates: 'Atualizações de máquina'
}

const COPY: Record<BundledLocale, MachineVersionCopy> = { en, de, es, fr, ja, zh, 'zh-hant': zhHant, ru, ar, 'pt-br': ptBR }

export const machineVersionCopy = redesignCopy('machineVersions', COPY)

export function useMachineVersionCopy(): MachineVersionCopy {
  return machineVersionCopy(useI18n().locale)
}

/** The words a bulk update's plan and its toasts use. The redesign says "machine"; the classic
 *  shell keeps its own catalog's "instance" wording, so its Update all is just as informed. */
export type MachinePlanCopy = Pick<
  MachineVersionCopy,
  | 'cloudManaged'
  | 'updateAllNothing'
  | 'updateAllUnknown'
  | 'updateAvailable'
  | 'updateInContainer'
  | 'updateOnRemote'
  | 'upToDate'
  | 'version'
>

export function machinePlanCopy(
  locale: Locale,
  redesign: boolean,
  s: Translations['settings']['connections']
): MachinePlanCopy {
  if (redesign) {
    return machineVersionCopy(locale)
  }

  return {
    cloudManaged: s.updateSkippedCloud,
    updateAllNothing: s.updateAllNothing,
    updateAllUnknown: s.updateAllUnknown,
    updateAvailable: s.updateAvailableShort,
    updateInContainer: machineVersionCopy(locale).updateInContainer,
    updateOnRemote: machineVersionCopy(locale).updateOnRemote,
    upToDate: s.updateUpToDate,
    version: version => `v${version}`
  }
}

/** The Update all line of a machine whose update check did not run. */
export function uncheckedMachineLine(version: MachineVersion | undefined, copy: MachinePlanCopy): string {
  return version?.state === 'known' && version.unchecked === 'container' ? copy.updateInContainer : copy.updateAllUnknown
}

/** A bulk update left this machine out although it is behind: say so, what to run there, and why. */
export function blockedMachineNotice({ blocker, connection }: BlockedMachine, copy: MachinePlanCopy) {
  return {
    detail: blocker.message,
    message: `${copy.updateAvailable} · ${copy.updateOnRemote}`,
    title: connection.label
  }
}
