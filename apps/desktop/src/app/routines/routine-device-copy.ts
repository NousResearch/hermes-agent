import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

import type { UnattendedGap } from './routine-device'

/** Routines ▸ a routine ▸ "Where it runs": the machine it runs on, the computer it needs
 *  (`requires_device`) and how fresh the last check of that computer is (routine-device.ts). */
export interface RoutineDeviceCopy {
  heading: string
  runsOn: string
  hostThisComputer: string
  hostAgentMachine: string
  needs: string
  needsNothing: string
  needsThisComputer: string
  needsChatComputer: string
  lastCheck: string
  neverChecked: string
  connectedAt: (when: string) => string
  missingAt: (when: string) => string
  staleAt: (when: string) => string
  lastSeen: (when: string) => string
  neverSeen: string
  requireThis: string
  requireHint: string
  warnTitle: string
  warnBody: string
  gaps: Record<Exclude<UnattendedGap, 'agentOff'>, string>
  agentOff: (agent: string) => string
  requireAnyway: string
  resumeAnyway: string
  saveFailed: string
}

const en: RoutineDeviceCopy = {
  heading: 'Where it runs',
  runsOn: 'Runs on',
  hostThisComputer: 'This computer',
  hostAgentMachine: 'The agent’s machine',
  needs: 'Needs',
  needsNothing: 'Nothing on your computer',
  needsThisComputer: 'This computer, connected',
  needsChatComputer: 'The computer its chat is on, connected',
  lastCheck: 'Last check',
  neverChecked: 'Not checked yet. It’s checked just before each run.',
  connectedAt: when => `Connected · ${when}`,
  missingAt: when => `Not connected · ${when}`,
  staleAt: when => `${when}. It may have changed since.`,
  lastSeen: when => `Last seen connected ${when}`,
  neverSeen: 'Never seen connected by this routine',
  requireThis: 'Needs this computer',
  requireHint: 'Runs are skipped while this computer isn’t connected. They never move to another machine.',
  warnTitle: 'This computer may not be connected when it runs',
  warnBody: 'While it isn’t, runs are skipped and reported, never run elsewhere:',
  gaps: {
    noBridge: 'Only the Hermes Desktop app can keep a computer connected. This window can’t.',
    otherComputer: 'It needs another computer. Check that computer’s Hermes Desktop app instead.',
    appCloses: 'Closing Hermes disconnects it. Turn on Minimize to tray to keep it running.',
    sleeps: 'It disconnects when this computer sleeps. Set Keep awake to Always.'
  },
  agentOff: agent => `This computer is Off for ${agent}.`,
  requireAnyway: 'Require it anyway',
  resumeAnyway: 'Resume anyway',
  saveFailed: 'Couldn’t change what this routine needs.'
}

const fr: RoutineDeviceCopy = {
  heading: 'Où elle s’exécute',
  runsOn: 'S’exécute sur',
  hostThisComputer: 'Cet ordinateur',
  hostAgentMachine: 'La machine de l’agent',
  needs: 'Nécessite',
  needsNothing: 'Rien sur votre ordinateur',
  needsThisComputer: 'Cet ordinateur, connecté',
  needsChatComputer: 'L’ordinateur de sa conversation, connecté',
  lastCheck: 'Dernière vérification',
  neverChecked: 'Pas encore vérifié. La vérification a lieu juste avant chaque exécution.',
  connectedAt: when => `Connecté · ${when}`,
  missingAt: when => `Non connecté · ${when}`,
  staleAt: when => `${when}. Cela a pu changer depuis.`,
  lastSeen: when => `Vu connecté pour la dernière fois ${when}`,
  neverSeen: 'Jamais vu connecté par cette routine',
  requireThis: 'Nécessite cet ordinateur',
  requireHint:
    'Les exécutions sont ignorées tant que cet ordinateur n’est pas connecté. Elles ne passent jamais sur une autre machine.',
  warnTitle: 'Cet ordinateur risque de ne pas être connecté au moment de l’exécution',
  warnBody: 'Dans ce cas, les exécutions sont ignorées et signalées, jamais lancées ailleurs :',
  gaps: {
    noBridge: 'Seule l’application Hermes Desktop peut garder un ordinateur connecté. Cette fenêtre ne le peut pas.',
    otherComputer:
      'Elle nécessite un autre ordinateur. Vérifiez plutôt l’application Hermes Desktop de cet ordinateur.',
    appCloses: 'Fermer Hermes le déconnecte. Activez Réduire dans la barre d’état pour le garder actif.',
    sleeps: 'Il se déconnecte quand cet ordinateur se met en veille. Réglez Rester éveillé sur Toujours.'
  },
  agentOff: agent => `Cet ordinateur est désactivé pour ${agent}.`,
  requireAnyway: 'L’exiger quand même',
  resumeAnyway: 'Reprendre quand même',
  saveFailed: 'Impossible de modifier ce dont cette routine a besoin.'
}

const de: RoutineDeviceCopy = {
  heading: 'Wo sie läuft',
  runsOn: 'Läuft auf',
  hostThisComputer: 'Dieser Computer',
  hostAgentMachine: 'Rechner des Agenten',
  needs: 'Benötigt',
  needsNothing: 'Nichts auf deinem Computer',
  needsThisComputer: 'Diesen Computer, verbunden',
  needsChatComputer: 'Den Computer ihres Chats, verbunden',
  lastCheck: 'Letzte Prüfung',
  neverChecked: 'Noch nicht geprüft. Geprüft wird direkt vor jeder Ausführung.',
  connectedAt: when => `Verbunden · ${when}`,
  missingAt: when => `Nicht verbunden · ${when}`,
  staleAt: when => `${when}. Das kann sich inzwischen geändert haben.`,
  lastSeen: when => `Zuletzt verbunden gesehen ${when}`,
  neverSeen: 'Von dieser Routine nie verbunden gesehen',
  requireThis: 'Benötigt diesen Computer',
  requireHint:
    'Ausführungen werden übersprungen, solange dieser Computer nicht verbunden ist. Sie wechseln nie auf einen anderen Rechner.',
  warnTitle: 'Dieser Computer ist beim Ausführen eventuell nicht verbunden',
  warnBody: 'Dann werden Ausführungen übersprungen und gemeldet, nie anderswo ausgeführt:',
  gaps: {
    noBridge: 'Nur die Hermes-Desktop-App kann einen Computer verbunden halten. Dieses Fenster kann es nicht.',
    otherComputer: 'Sie benötigt einen anderen Computer. Prüfe stattdessen die Hermes-Desktop-App auf diesem Computer.',
    appCloses:
      'Wenn du Hermes schließt, wird er getrennt. Aktiviere „In den Infobereich minimieren“, damit es weiterläuft.',
    sleeps: 'Er wird getrennt, wenn dieser Computer in den Ruhezustand geht. Stelle „Wach halten“ auf „Immer“.'
  },
  agentOff: agent => `Dieser Computer ist für ${agent} ausgeschaltet.`,
  requireAnyway: 'Trotzdem verlangen',
  resumeAnyway: 'Trotzdem fortsetzen',
  saveFailed: 'Konnte nicht ändern, was diese Routine benötigt.'
}

const es: RoutineDeviceCopy = {
  heading: 'Dónde se ejecuta',
  runsOn: 'Se ejecuta en',
  hostThisComputer: 'Este ordenador',
  hostAgentMachine: 'La máquina del agente',
  needs: 'Necesita',
  needsNothing: 'Nada de tu ordenador',
  needsThisComputer: 'Este ordenador, conectado',
  needsChatComputer: 'El ordenador de su chat, conectado',
  lastCheck: 'Última comprobación',
  neverChecked: 'Aún sin comprobar. Se comprueba justo antes de cada ejecución.',
  connectedAt: when => `Conectado · ${when}`,
  missingAt: when => `Sin conexión · ${when}`,
  staleAt: when => `${when}. Puede haber cambiado desde entonces.`,
  lastSeen: when => `Visto conectado por última vez ${when}`,
  neverSeen: 'Esta rutina nunca lo ha visto conectado',
  requireThis: 'Necesita este ordenador',
  requireHint: 'Las ejecuciones se omiten mientras este ordenador no está conectado. Nunca pasan a otra máquina.',
  warnTitle: 'Puede que este ordenador no esté conectado cuando se ejecute',
  warnBody: 'Mientras no lo esté, las ejecuciones se omiten y se notifican, nunca se ejecutan en otro sitio:',
  gaps: {
    noBridge: 'Solo la app Hermes Desktop puede mantener un ordenador conectado. Esta ventana no puede.',
    otherComputer: 'Necesita otro ordenador. Revisa la app Hermes Desktop de ese ordenador.',
    appCloses: 'Cerrar Hermes lo desconecta. Activa Minimizar a la bandeja para que siga en marcha.',
    sleeps: 'Se desconecta cuando este ordenador entra en reposo. Pon Mantener activo en Siempre.'
  },
  agentOff: agent => `Este ordenador está desactivado para ${agent}.`,
  requireAnyway: 'Exigirlo igualmente',
  resumeAnyway: 'Reanudar igualmente',
  saveFailed: 'No se pudo cambiar lo que necesita esta rutina.'
}

const ja: RoutineDeviceCopy = {
  heading: '実行場所',
  runsOn: '実行するマシン',
  hostThisComputer: 'このコンピューター',
  hostAgentMachine: 'エージェントのマシン',
  needs: '必要なもの',
  needsNothing: 'あなたのコンピューターは不要',
  needsThisComputer: 'このコンピューター（接続中であること）',
  needsChatComputer: 'チャットのコンピューター（接続中であること）',
  lastCheck: '最終確認',
  neverChecked: 'まだ確認していません。毎回の実行直前に確認します。',
  connectedAt: when => `接続中 · ${when}`,
  missingAt: when => `未接続 · ${when}`,
  staleAt: when => `${when}。その後変わっている可能性があります。`,
  lastSeen: when => `最後に接続を確認: ${when}`,
  neverSeen: 'このルーティンでは一度も接続を確認していません',
  requireThis: 'このコンピューターが必要',
  requireHint: 'このコンピューターが未接続の間は実行をスキップします。別のマシンで実行されることはありません。',
  warnTitle: '実行時にこのコンピューターが接続されていない可能性があります',
  warnBody: 'その間の実行はスキップして報告され、ほかの場所では実行されません：',
  gaps: {
    noBridge: 'コンピューターを接続したままにできるのは Hermes Desktop アプリだけです。このウィンドウではできません。',
    otherComputer: '別のコンピューターが必要です。そのコンピューターの Hermes Desktop アプリを確認してください。',
    appCloses: 'Hermes を閉じると切断されます。「トレイに最小化」をオンにすると動作し続けます。',
    sleeps: 'このコンピューターがスリープすると切断されます。「スリープさせない」を「常に」にしてください。'
  },
  agentOff: agent => `${agent} ではこのコンピューターがオフです。`,
  requireAnyway: 'それでも必須にする',
  resumeAnyway: 'それでも再開',
  saveFailed: 'このルーティンに必要なものを変更できませんでした。'
}

const zh: RoutineDeviceCopy = {
  heading: '运行位置',
  runsOn: '运行于',
  hostThisComputer: '这台电脑',
  hostAgentMachine: '智能体所在的机器',
  needs: '需要',
  needsNothing: '不需要你的电脑',
  needsThisComputer: '这台电脑处于连接状态',
  needsChatComputer: '其聊天所在的电脑处于连接状态',
  lastCheck: '上次检查',
  neverChecked: '尚未检查。每次运行前都会检查。',
  connectedAt: when => `已连接 · ${when}`,
  missingAt: when => `未连接 · ${when}`,
  staleAt: when => `${when}。之后可能已有变化。`,
  lastSeen: when => `上次连接于 ${when}`,
  neverSeen: '此例行任务从未检测到它已连接',
  requireThis: '需要这台电脑',
  requireHint: '这台电脑未连接时会跳过运行，绝不会改到其他机器上运行。',
  warnTitle: '运行时这台电脑可能未连接',
  warnBody: '未连接期间，运行会被跳过并报告，绝不会在别处运行：',
  gaps: {
    noBridge: '只有 Hermes Desktop 应用能让电脑保持连接，此窗口不能。',
    otherComputer: '它需要另一台电脑。请改为检查那台电脑上的 Hermes Desktop 应用。',
    appCloses: '关闭 Hermes 会断开连接。打开“最小化到托盘”以保持运行。',
    sleeps: '这台电脑睡眠时会断开连接。请将“保持唤醒”设为“始终”。'
  },
  agentOff: agent => `${agent} 的“这台电脑”设置为关闭。`,
  requireAnyway: '仍然设为需要',
  resumeAnyway: '仍然恢复',
  saveFailed: '无法更改此例行任务的需求。'
}

const zhHant: RoutineDeviceCopy = {
  heading: '執行位置',
  runsOn: '執行於',
  hostThisComputer: '這台電腦',
  hostAgentMachine: '代理所在的機器',
  needs: '需要',
  needsNothing: '不需要你的電腦',
  needsThisComputer: '這台電腦保持連線',
  needsChatComputer: '其聊天所在的電腦保持連線',
  lastCheck: '上次檢查',
  neverChecked: '尚未檢查。每次執行前都會檢查。',
  connectedAt: when => `已連線 · ${when}`,
  missingAt: when => `未連線 · ${when}`,
  staleAt: when => `${when}。之後可能已有變化。`,
  lastSeen: when => `上次連線於 ${when}`,
  neverSeen: '此例行工作從未偵測到它已連線',
  requireThis: '需要這台電腦',
  requireHint: '這台電腦未連線時會略過執行，絕不會改到其他機器上執行。',
  warnTitle: '執行時這台電腦可能未連線',
  warnBody: '未連線期間，執行會被略過並回報，絕不會在別處執行：',
  gaps: {
    noBridge: '只有 Hermes Desktop 應用程式能讓電腦保持連線，此視窗不能。',
    otherComputer: '它需要另一台電腦。請改為檢查那台電腦上的 Hermes Desktop 應用程式。',
    appCloses: '關閉 Hermes 會中斷連線。開啟「最小化到系統匣」以保持執行。',
    sleeps: '這台電腦睡眠時會中斷連線。請將「保持喚醒」設為「永遠」。'
  },
  agentOff: agent => `${agent} 的「這台電腦」設定為關閉。`,
  requireAnyway: '仍然設為需要',
  resumeAnyway: '仍然繼續',
  saveFailed: '無法變更此例行工作的需求。'
}

const ru: RoutineDeviceCopy = {
  heading: 'Где выполняется',
  runsOn: 'Выполняется на',
  hostThisComputer: 'Этот компьютер',
  hostAgentMachine: 'Машина агента',
  needs: 'Требуется',
  needsNothing: 'Ничего на вашем компьютере',
  needsThisComputer: 'Этот компьютер, подключённый',
  needsChatComputer: 'Компьютер её чата, подключённый',
  lastCheck: 'Последняя проверка',
  neverChecked: 'Ещё не проверялось. Проверка идёт прямо перед каждым запуском.',
  connectedAt: when => `Подключён · ${when}`,
  missingAt: when => `Не подключён · ${when}`,
  staleAt: when => `${when}. С тех пор могло измениться.`,
  lastSeen: when => `В последний раз был подключён ${when}`,
  neverSeen: 'Эта задача ни разу не видела его подключённым',
  requireThis: 'Нужен этот компьютер',
  requireHint: 'Пока этот компьютер не подключён, запуски пропускаются. На другую машину они не переносятся.',
  warnTitle: 'Во время запуска этот компьютер может быть не подключён',
  warnBody: 'Тогда запуски пропускаются с уведомлением и никогда не выполняются в другом месте:',
  gaps: {
    noBridge: 'Держать компьютер подключённым может только приложение Hermes Desktop. Это окно не может.',
    otherComputer: 'Нужен другой компьютер. Проверьте приложение Hermes Desktop на нём.',
    appCloses: 'Закрытие Hermes отключает его. Включите «Сворачивать в трей», чтобы приложение продолжало работать.',
    sleeps: 'Он отключается, когда компьютер засыпает. Установите «Не засыпать» в значение «Всегда».'
  },
  agentOff: agent => `Для ${agent} этот компьютер выключен.`,
  requireAnyway: 'Всё равно требовать',
  resumeAnyway: 'Всё равно возобновить',
  saveFailed: 'Не удалось изменить, что нужно этой задаче.'
}

const ar: RoutineDeviceCopy = {
  heading: 'مكان التشغيل',
  runsOn: 'تعمل على',
  hostThisComputer: 'هذا الكمبيوتر',
  hostAgentMachine: 'جهاز الوكيل',
  needs: 'تحتاج إلى',
  needsNothing: 'لا شيء على جهازك',
  needsThisComputer: 'هذا الكمبيوتر متصلًا',
  needsChatComputer: 'الكمبيوتر الذي عليه محادثتها متصلًا',
  lastCheck: 'آخر فحص',
  neverChecked: 'لم يُفحص بعد. يُفحص قبل كل تشغيل مباشرة.',
  connectedAt: when => `متصل · ${when}`,
  missingAt: when => `غير متصل · ${when}`,
  staleAt: when => `${when}. ربما تغيّر ذلك منذئذٍ.`,
  lastSeen: when => `شوهد متصلًا آخر مرة ${when}`,
  neverSeen: 'لم ترَه هذه المهمة متصلًا قط',
  requireThis: 'تحتاج إلى هذا الكمبيوتر',
  requireHint: 'تُتخطى مرات التشغيل ما دام هذا الكمبيوتر غير متصل، ولا تنتقل أبدًا إلى جهاز آخر.',
  warnTitle: 'قد لا يكون هذا الكمبيوتر متصلًا وقت التشغيل',
  warnBody: 'حينها تُتخطى مرات التشغيل ويُبلَّغ عنها، ولا تعمل في مكان آخر أبدًا:',
  gaps: {
    noBridge: 'وحده تطبيق Hermes Desktop يستطيع إبقاء الكمبيوتر متصلًا، وهذه النافذة لا تستطيع.',
    otherComputer: 'تحتاج إلى كمبيوتر آخر. افحص تطبيق Hermes Desktop على ذلك الكمبيوتر بدلًا من ذلك.',
    appCloses: 'إغلاق Hermes يقطع الاتصال. فعّل «التصغير إلى شريط المهام» ليبقى يعمل.',
    sleeps: 'ينقطع الاتصال عند سكون هذا الكمبيوتر. اضبط «إبقاء الجهاز مستيقظًا» على «دائمًا».'
  },
  agentOff: agent => `هذا الكمبيوتر متوقف لـ ${agent}.`,
  requireAnyway: 'اشترطه على أي حال',
  resumeAnyway: 'استئناف على أي حال',
  saveFailed: 'تعذّر تغيير ما تحتاج إليه هذه المهمة.'
}

const COPY: Record<BundledLocale, RoutineDeviceCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar }

export const routineDeviceCopy = redesignCopy('routineDevice', COPY)

export function useRoutineDeviceCopy(): RoutineDeviceCopy {
  return routineDeviceCopy(useI18n().locale)
}
