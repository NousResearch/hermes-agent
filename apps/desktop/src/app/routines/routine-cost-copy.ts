import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The words for a routine's cost: the schedule preview in the routine sheet, the Usage column of its
 *  run history, its period summary, and the Routines card on Settings ▸ Usage. Amounts arrive already
 *  formatted (the backend's USD, the locale's digits). */
export interface RoutineCostCopy {
  /** Checks the schedule makes over the next 24 hours. */
  checksNextDay: (count: number, formatted: string) => string
  /** The run limit leaves fewer runs than the schedule would fire. */
  cappedByLimit: (remaining: string) => string
  eachCheckRunsAgent: string
  /** A script gate decides whether the agent runs. */
  gatedChecks: (max: string) => string
  scriptOnly: string
  /** Recent runs' pace: model calls per run, and spend per run when it is priced. */
  pace: (calls: string, cost: null | string) => string
  dayCost: (cost: string) => string
  dayCostRange: (min: string, max: string) => string
  costUnknown: string
  included: string
  noHistory: string
  frequentHint: string
  /** Opens a chat with the routine's agent to put a script gate in front of the model call. */
  gateInChat: string
  /** The chat's starter: an existing routine by name and id, or a new one. */
  gateInChatPrompt: (name: string, id: null | string) => string
  // Run history
  usageColumn: string
  noModelCall: string
  retry: (attempt: number) => string
  runTokens: (tokens: string, calls: number) => string
  unknownShort: string
  includedShort: string
  /** The routine's period line above its runs. */
  periodSummary: (days: number, runs: number, tokens: string, cost: null | string) => string
  shareOfAgent: (percent: string) => string
  // Settings ▸ Usage
  cardTitle: string
  cardDescription: string
  columns: {
    routine: string
    checks: string
    tokens: string
    perRun: string
    spend: string
    lastRun: string
  }
  silentChecks: (count: number) => string
  retries: (count: number) => string
  failed: (count: number) => string
  rankedByTokens: string
  rankedBySpend: string
  /** The runs of a period whose spend no route reported. */
  unknownRuns: (count: number) => string
  historyLimited: string
  noneInPeriod: string
  unavailable: string
  /** Some agents' reads failed, so their routines are missing from the ranking. */
  missingAgents: (agents: string) => string
  pause: string
  paused: string
  pauseConfirm: (name: string) => string
  pauseConfirmHint: string
  keepRunning: string
  pauseFailed: (name: string) => string
}

const plural = (count: number, one: string, other: string) => (count === 1 ? one : other)

const en: RoutineCostCopy = {
  checksNextDay: (count, n) =>
    count === 0 ? 'No checks in the next 24 hours.' : `${n} ${plural(count, 'check', 'checks')} in the next 24 hours.`,
  cappedByLimit: remaining => `Capped by the ${remaining} left in its run limit.`,
  eachCheckRunsAgent: 'Each check runs the agent.',
  gatedChecks: max => `Each check runs its script first; the agent runs only when the script wakes it (0 to ${max} agent runs).`,
  scriptOnly: 'Script only: no model calls.',
  pace: (calls, cost) => `Recent runs averaged ${calls} model calls${cost ? ` and ${cost}` : ''} each.`,
  dayCost: cost => `About ${cost} a day at this pace.`,
  dayCostRange: (min, max) => `Between ${min} and ${max} a day at this pace.`,
  costUnknown: "Cost unknown: this route doesn't report a price.",
  included: 'Runs are included in your plan and use its allowance.',
  noHistory: 'Model calls per run show here after it runs.',
  frequentHint: 'This calls the model on every check. A script that wakes the agent only when something changed keeps quiet checks free.',
  gateInChat: 'Set up a script gate in chat',
  gateInChatPrompt: (name, id) =>
    id
      ? `Change my routine "${name}" (id ${id}) so a script checks first and wakes you only when something changed.`
      : 'Set up a routine that runs a script on each check and wakes you only when something changed: ',
  usageColumn: 'Usage',
  noModelCall: 'No model call',
  retry: attempt => `Retry ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} tokens · ${calls} ${plural(calls, 'call', 'calls')}`,
  unknownShort: 'Cost unknown',
  includedShort: 'Included',
  periodSummary: (days, runs, tokens, cost) =>
    `Last ${days} days: ${runs} model ${plural(runs, 'run', 'runs')} · ${tokens} tokens${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `${percent} of this agent's tokens`,
  cardTitle: 'Routines',
  cardDescription: 'What each routine used in this period. Chats are counted in the totals above.',
  columns: { routine: 'Routine', checks: 'Checks', tokens: 'Tokens', perRun: 'Per run', spend: 'Spend', lastRun: 'Last run' },
  silentChecks: count => `${count} without a model call`,
  retries: count => `${count} ${plural(count, 'retry', 'retries')}`,
  failed: count => `${count} failed`,
  rankedByTokens: 'Ranked by tokens, highest first: some runs have no reported price.',
  rankedBySpend: 'Ranked by spend, highest first.',
  unknownRuns: count => `cost unknown for ${count} ${plural(count, 'run', 'runs')}`,
  historyLimited: 'Older attempts were pruned, so check counts may be low.',
  noneInPeriod: 'No routine ran in this period.',
  unavailable: 'Routine usage needs a newer Hermes on this machine.',
  missingAgents: agents => `Routines on ${agents} could not be read, so they are missing from this list.`,
  pause: 'Pause',
  paused: 'Paused',
  pauseConfirm: name => `Pause ${name}?`,
  pauseConfirmHint: 'It stops running until you resume it on the Routines page.',
  keepRunning: 'Keep running',
  pauseFailed: name => `Could not pause ${name}.`
}

const fr: RoutineCostCopy = {
  checksNextDay: (count, n) =>
    count === 0 ? 'Aucune vérification dans les prochaines 24 heures.' : `${n} ${plural(count, 'vérification', 'vérifications')} dans les prochaines 24 heures.`,
  cappedByLimit: remaining => `Limité aux ${remaining} exécutions restantes de sa limite.`,
  eachCheckRunsAgent: "Chaque vérification lance l'agent.",
  gatedChecks: max => `Chaque vérification lance d'abord son script ; l'agent ne s'exécute que si le script le réveille (0 à ${max} exécutions de l'agent).`,
  scriptOnly: 'Script uniquement : aucun appel au modèle.',
  pace: (calls, cost) => `Les dernières exécutions ont fait en moyenne ${calls} appels au modèle${cost ? ` pour ${cost}` : ''} chacune.`,
  dayCost: cost => `Environ ${cost} par jour à ce rythme.`,
  dayCostRange: (min, max) => `Entre ${min} et ${max} par jour à ce rythme.`,
  costUnknown: "Coût inconnu : cette route n'indique pas de prix.",
  included: 'Les exécutions sont incluses dans votre forfait et utilisent son quota.',
  noHistory: 'Les appels au modèle par exécution apparaîtront ici après une exécution.',
  frequentHint: "Ceci appelle le modèle à chaque vérification. Un script qui ne réveille l'agent qu'en cas de changement rend les vérifications calmes gratuites.",
  gateInChat: 'Configurer un script déclencheur dans le chat',
  gateInChatPrompt: (name, id) =>
    id
      ? `Modifie ma routine « ${name} » (id ${id}) pour qu’un script vérifie d’abord et ne te réveille que si quelque chose a changé.`
      : 'Crée une routine qui lance un script à chaque vérification et ne te réveille que si quelque chose a changé : ',
  usageColumn: 'Utilisation',
  noModelCall: 'Aucun appel au modèle',
  retry: attempt => `Nouvel essai ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} jetons · ${calls} ${plural(calls, 'appel', 'appels')}`,
  unknownShort: 'Coût inconnu',
  includedShort: 'Inclus',
  periodSummary: (days, runs, tokens, cost) =>
    `${days} derniers jours : ${runs} ${plural(runs, 'exécution', 'exécutions')} du modèle · ${tokens} jetons${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `${percent} des jetons de cet agent`,
  cardTitle: 'Routines',
  cardDescription: 'Ce que chaque routine a utilisé sur la période. Les conversations sont comptées dans les totaux ci-dessus.',
  columns: { routine: 'Routine', checks: 'Vérifications', tokens: 'Jetons', perRun: 'Par exécution', spend: 'Dépense', lastRun: 'Dernière exécution' },
  silentChecks: count => `${count} sans appel au modèle`,
  retries: count => `${count} ${plural(count, 'nouvel essai', 'nouveaux essais')}`,
  failed: count => `${count} en échec`,
  rankedByTokens: 'Classé par jetons, du plus grand au plus petit : certaines exécutions n’ont pas de prix indiqué.',
  rankedBySpend: 'Classé par dépense, de la plus élevée à la plus faible.',
  unknownRuns: count => `coût inconnu pour ${count} ${plural(count, 'exécution', 'exécutions')}`,
  historyLimited: 'Les anciennes tentatives ont été purgées : le nombre de vérifications peut être sous-estimé.',
  noneInPeriod: "Aucune routine ne s'est exécutée sur cette période.",
  unavailable: "L'utilisation des routines nécessite une version plus récente de Hermes sur cette machine.",
  missingAgents: agents => `Les routines de ${agents} n'ont pas pu être lues : elles manquent dans cette liste.`,
  pause: 'Suspendre',
  paused: 'Suspendue',
  pauseConfirm: name => `Suspendre ${name} ?`,
  pauseConfirmHint: "Elle ne s'exécute plus jusqu'à ce que vous la repreniez depuis la page Routines.",
  keepRunning: 'Laisser active',
  pauseFailed: name => `Impossible de suspendre ${name}.`
}

const de: RoutineCostCopy = {
  checksNextDay: (count, n) =>
    count === 0 ? 'Keine Prüfungen in den nächsten 24 Stunden.' : `${n} ${plural(count, 'Prüfung', 'Prüfungen')} in den nächsten 24 Stunden.`,
  cappedByLimit: remaining => `Begrenzt auf die ${remaining} verbleibenden Läufe des Limits.`,
  eachCheckRunsAgent: 'Jede Prüfung startet den Agenten.',
  gatedChecks: max => `Jede Prüfung führt zuerst ihr Skript aus; der Agent läuft nur, wenn das Skript ihn weckt (0 bis ${max} Agentenläufe).`,
  scriptOnly: 'Nur Skript: keine Modellaufrufe.',
  pace: (calls, cost) => `Die letzten Läufe machten im Schnitt je ${calls} Modellaufrufe${cost ? ` für ${cost}` : ''}.`,
  dayCost: cost => `Etwa ${cost} pro Tag bei diesem Tempo.`,
  dayCostRange: (min, max) => `Zwischen ${min} und ${max} pro Tag bei diesem Tempo.`,
  costUnknown: 'Kosten unbekannt: Diese Route meldet keinen Preis.',
  included: 'Die Läufe sind in deinem Tarif enthalten und nutzen dessen Kontingent.',
  noHistory: 'Modellaufrufe pro Lauf erscheinen hier nach dem ersten Lauf.',
  frequentHint: 'Dies ruft bei jeder Prüfung das Modell auf. Ein Skript, das den Agenten nur bei Änderungen weckt, hält ruhige Prüfungen kostenlos.',
  gateInChat: 'Skript-Auslöser im Chat einrichten',
  gateInChatPrompt: (name, id) =>
    id
      ? `Ändere meine Routine „${name}“ (ID ${id}) so, dass zuerst ein Skript prüft und dich nur weckt, wenn sich etwas geändert hat.`
      : 'Richte eine Routine ein, die bei jeder Prüfung ein Skript ausführt und dich nur weckt, wenn sich etwas geändert hat: ',
  usageColumn: 'Nutzung',
  noModelCall: 'Kein Modellaufruf',
  retry: attempt => `Wiederholung ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} Tokens · ${calls} ${plural(calls, 'Aufruf', 'Aufrufe')}`,
  unknownShort: 'Kosten unbekannt',
  includedShort: 'Enthalten',
  periodSummary: (days, runs, tokens, cost) =>
    `Letzte ${days} Tage: ${runs} ${plural(runs, 'Modelllauf', 'Modellläufe')} · ${tokens} Tokens${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `${percent} der Tokens dieses Agenten`,
  cardTitle: 'Routinen',
  cardDescription: 'Was jede Routine in diesem Zeitraum verbraucht hat. Chats sind in den Summen oben enthalten.',
  columns: { routine: 'Routine', checks: 'Prüfungen', tokens: 'Tokens', perRun: 'Pro Lauf', spend: 'Kosten', lastRun: 'Letzter Lauf' },
  silentChecks: count => `${count} ohne Modellaufruf`,
  retries: count => `${count} ${plural(count, 'Wiederholung', 'Wiederholungen')}`,
  failed: count => `${count} fehlgeschlagen`,
  rankedByTokens: 'Nach Tokens sortiert, höchste zuerst: Einige Läufe haben keinen gemeldeten Preis.',
  rankedBySpend: 'Nach Ausgaben sortiert, höchste zuerst.',
  unknownRuns: count => `Kosten unbekannt für ${count} ${plural(count, 'Lauf', 'Läufe')}`,
  historyLimited: 'Ältere Versuche wurden bereinigt, die Zahl der Prüfungen kann daher zu niedrig sein.',
  noneInPeriod: 'In diesem Zeitraum lief keine Routine.',
  unavailable: 'Die Routinen-Nutzung erfordert eine neuere Hermes-Version auf diesem Rechner.',
  missingAgents: agents => `Die Routinen von ${agents} konnten nicht gelesen werden und fehlen in dieser Liste.`,
  pause: 'Pausieren',
  paused: 'Pausiert',
  pauseConfirm: name => `${name} pausieren?`,
  pauseConfirmHint: 'Sie läuft nicht mehr, bis du sie auf der Seite „Routinen“ fortsetzt.',
  keepRunning: 'Weiterlaufen lassen',
  pauseFailed: name => `${name} konnte nicht pausiert werden.`
}

const es: RoutineCostCopy = {
  checksNextDay: (count, n) =>
    count === 0 ? 'Ninguna comprobación en las próximas 24 horas.' : `${n} ${plural(count, 'comprobación', 'comprobaciones')} en las próximas 24 horas.`,
  cappedByLimit: remaining => `Limitado a las ${remaining} ejecuciones que quedan en su límite.`,
  eachCheckRunsAgent: 'Cada comprobación ejecuta el agente.',
  gatedChecks: max => `Cada comprobación ejecuta primero su script; el agente solo se ejecuta si el script lo despierta (de 0 a ${max} ejecuciones del agente).`,
  scriptOnly: 'Solo script: sin llamadas al modelo.',
  pace: (calls, cost) => `Las últimas ejecuciones hicieron de media ${calls} llamadas al modelo${cost ? ` por ${cost}` : ''} cada una.`,
  dayCost: cost => `Unos ${cost} al día a este ritmo.`,
  dayCostRange: (min, max) => `Entre ${min} y ${max} al día a este ritmo.`,
  costUnknown: 'Coste desconocido: esta ruta no informa de un precio.',
  included: 'Las ejecuciones están incluidas en tu plan y usan su cupo.',
  noHistory: 'Las llamadas al modelo por ejecución aparecerán aquí después de ejecutarse.',
  frequentHint: 'Esto llama al modelo en cada comprobación. Un script que despierta al agente solo cuando algo cambia hace gratis las comprobaciones sin novedades.',
  gateInChat: 'Configurar un script de activación en el chat',
  gateInChatPrompt: (name, id) =>
    id
      ? `Cambia mi rutina «${name}» (id ${id}) para que un script compruebe primero y solo te despierte cuando algo haya cambiado.`
      : 'Configura una rutina que ejecute un script en cada comprobación y solo te despierte cuando algo haya cambiado: ',
  usageColumn: 'Uso',
  noModelCall: 'Sin llamada al modelo',
  retry: attempt => `Reintento ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} tokens · ${calls} ${plural(calls, 'llamada', 'llamadas')}`,
  unknownShort: 'Coste desconocido',
  includedShort: 'Incluido',
  periodSummary: (days, runs, tokens, cost) =>
    `Últimos ${days} días: ${runs} ${plural(runs, 'ejecución', 'ejecuciones')} del modelo · ${tokens} tokens${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `${percent} de los tokens de este agente`,
  cardTitle: 'Rutinas',
  cardDescription: 'Lo que usó cada rutina en este periodo. Los chats se cuentan en los totales de arriba.',
  columns: { routine: 'Rutina', checks: 'Comprobaciones', tokens: 'Tokens', perRun: 'Por ejecución', spend: 'Gasto', lastRun: 'Última ejecución' },
  silentChecks: count => `${count} sin llamada al modelo`,
  retries: count => `${count} ${plural(count, 'reintento', 'reintentos')}`,
  failed: count => `${count} con error`,
  rankedByTokens: 'Ordenado por tokens, de mayor a menor: algunas ejecuciones no tienen precio informado.',
  rankedBySpend: 'Ordenado por gasto, de mayor a menor.',
  unknownRuns: count => `coste desconocido en ${count} ${plural(count, 'ejecución', 'ejecuciones')}`,
  historyLimited: 'Se depuraron los intentos antiguos, así que el número de comprobaciones puede ser menor.',
  noneInPeriod: 'Ninguna rutina se ejecutó en este periodo.',
  unavailable: 'El uso de las rutinas requiere una versión más reciente de Hermes en este equipo.',
  missingAgents: agents => `No se pudieron leer las rutinas de ${agents}, así que faltan en esta lista.`,
  pause: 'Pausar',
  paused: 'En pausa',
  pauseConfirm: name => `¿Pausar ${name}?`,
  pauseConfirmHint: 'Deja de ejecutarse hasta que la reanudes en la página Rutinas.',
  keepRunning: 'Mantenerla activa',
  pauseFailed: name => `No se pudo pausar ${name}.`
}

const ja: RoutineCostCopy = {
  checksNextDay: (count, n) => (count === 0 ? '今後24時間のチェックはありません。' : `今後24時間で${n}回チェックします。`),
  cappedByLimit: remaining => `実行回数の上限により、残り${remaining}回までです。`,
  eachCheckRunsAgent: 'チェックのたびにエージェントが実行されます。',
  gatedChecks: max => `各チェックはまずスクリプトを実行し、スクリプトが起こしたときだけエージェントが実行されます（エージェントの実行は0〜${max}回）。`,
  scriptOnly: 'スクリプトのみ：モデル呼び出しはありません。',
  pace: (calls, cost) => `最近の実行は1回あたり平均${calls}回のモデル呼び出し${cost ? `、${cost}` : ''}でした。`,
  dayCost: cost => `このペースで1日あたり約${cost}。`,
  dayCostRange: (min, max) => `このペースで1日あたり${min}〜${max}。`,
  costUnknown: '費用不明：このルートは価格を報告しません。',
  included: '実行はプランに含まれ、その利用枠を使います。',
  noHistory: '実行後、ここに1回あたりのモデル呼び出し数が表示されます。',
  frequentHint: 'チェックのたびにモデルを呼び出します。変化があったときだけエージェントを起こすスクリプトにすれば、変化のないチェックは無料です。',
  gateInChat: 'チャットでスクリプトの起動条件を設定',
  gateInChatPrompt: (name, id) =>
    id
      ? `ルーティン「${name}」（ID ${id}）を、まずスクリプトで確認し、変化があったときだけあなたを起こすように変更して。`
      : 'チェックのたびにスクリプトを実行し、変化があったときだけあなたを起こすルーティンを設定して：',
  usageColumn: '使用量',
  noModelCall: 'モデル呼び出しなし',
  retry: attempt => `再試行 ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} トークン · ${calls} 回`,
  unknownShort: '費用不明',
  includedShort: 'プランに含む',
  periodSummary: (days, runs, tokens, cost) => `過去${days}日間：モデル実行${runs}回 · ${tokens} トークン${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `このエージェントのトークンの${percent}`,
  cardTitle: 'ルーティン',
  cardDescription: 'この期間に各ルーティンが使った量です。チャットは上の合計に含まれます。',
  columns: { routine: 'ルーティン', checks: 'チェック', tokens: 'トークン', perRun: '1回あたり', spend: '費用', lastRun: '最終実行' },
  silentChecks: count => `モデル呼び出しなし ${count}回`,
  retries: count => `再試行 ${count}回`,
  failed: count => `失敗 ${count}回`,
  rankedByTokens: 'トークンの多い順に表示しています：価格が報告されない実行があります。',
  rankedBySpend: '費用の高い順に表示しています。',
  unknownRuns: count => `${count}回の実行は費用不明`,
  historyLimited: '古い試行は削除されたため、チェック数が少なく表示されることがあります。',
  noneInPeriod: 'この期間に実行されたルーティンはありません。',
  unavailable: 'ルーティンの使用量を表示するには、このマシンの Hermes を更新してください。',
  missingAgents: agents => `${agents} のルーティンを読み込めなかったため、この一覧には含まれていません。`,
  pause: '一時停止',
  paused: '一時停止中',
  pauseConfirm: name => `${name}を一時停止しますか？`,
  pauseConfirmHint: 'ルーティンページで再開するまで実行されません。',
  keepRunning: '実行を続ける',
  pauseFailed: name => `${name}を一時停止できませんでした。`
}

const zh: RoutineCostCopy = {
  checksNextDay: (count, n) => (count === 0 ? '未来 24 小时内没有检查。' : `未来 24 小时内检查 ${n} 次。`),
  cappedByLimit: remaining => `受运行次数上限限制，仅剩 ${remaining} 次。`,
  eachCheckRunsAgent: '每次检查都会运行智能体。',
  gatedChecks: max => `每次检查先运行脚本；只有脚本唤醒时智能体才会运行（智能体运行 0 到 ${max} 次）。`,
  scriptOnly: '仅脚本：不调用模型。',
  pace: (calls, cost) => `最近每次运行平均调用模型 ${calls} 次${cost ? `，花费 ${cost}` : ''}。`,
  dayCost: cost => `按此节奏每天约 ${cost}。`,
  dayCostRange: (min, max) => `按此节奏每天 ${min} 到 ${max}。`,
  costUnknown: '费用未知：此线路不报告价格。',
  included: '运行包含在你的套餐中，会使用其额度。',
  noHistory: '运行后，这里会显示每次运行的模型调用次数。',
  frequentHint: '每次检查都会调用模型。用一个只在有变化时唤醒智能体的脚本，没有变化的检查就不花钱。',
  gateInChat: '在聊天中设置脚本触发',
  gateInChatPrompt: (name, id) =>
    id
      ? `把我的例行任务“${name}”（ID ${id}）改成先由脚本检查，只有在有变化时才唤醒你。`
      : '设置一个例行任务：每次检查先运行脚本，只有在有变化时才唤醒你：',
  usageColumn: '用量',
  noModelCall: '未调用模型',
  retry: attempt => `重试 ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} 个 token · ${calls} 次调用`,
  unknownShort: '费用未知',
  includedShort: '套餐内',
  periodSummary: (days, runs, tokens, cost) => `最近 ${days} 天：模型运行 ${runs} 次 · ${tokens} 个 token${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `占此智能体 token 的 ${percent}`,
  cardTitle: '例行任务',
  cardDescription: '此期间每个例行任务的用量。聊天计入上方的总计。',
  columns: { routine: '例行任务', checks: '检查', tokens: 'Token', perRun: '每次', spend: '花费', lastRun: '上次运行' },
  silentChecks: count => `${count} 次未调用模型`,
  retries: count => `${count} 次重试`,
  failed: count => `${count} 次失败`,
  rankedByTokens: '按 token 从高到低排序：部分运行没有报告价格。',
  rankedBySpend: '按花费从高到低排序。',
  unknownRuns: count => `${count} 次运行费用未知`,
  historyLimited: '较早的尝试已被清理，检查次数可能偏少。',
  noneInPeriod: '此期间没有运行任何例行任务。',
  unavailable: '查看例行任务用量需要此机器上更新版本的 Hermes。',
  missingAgents: agents => `无法读取 ${agents} 的例行任务，因此它们未列在此列表中。`,
  pause: '暂停',
  paused: '已暂停',
  pauseConfirm: name => `暂停 ${name}？`,
  pauseConfirmHint: '在“例行任务”页面恢复之前，它不会再运行。',
  keepRunning: '继续运行',
  pauseFailed: name => `无法暂停 ${name}。`
}

const zhHant: RoutineCostCopy = {
  checksNextDay: (count, n) => (count === 0 ? '未來 24 小時內沒有檢查。' : `未來 24 小時內檢查 ${n} 次。`),
  cappedByLimit: remaining => `受執行次數上限限制，僅剩 ${remaining} 次。`,
  eachCheckRunsAgent: '每次檢查都會執行代理。',
  gatedChecks: max => `每次檢查先執行腳本；只有腳本喚醒時代理才會執行（代理執行 0 到 ${max} 次）。`,
  scriptOnly: '僅腳本：不呼叫模型。',
  pace: (calls, cost) => `最近每次執行平均呼叫模型 ${calls} 次${cost ? `，花費 ${cost}` : ''}。`,
  dayCost: cost => `依此節奏每天約 ${cost}。`,
  dayCostRange: (min, max) => `依此節奏每天 ${min} 到 ${max}。`,
  costUnknown: '費用未知：此路線不回報價格。',
  included: '執行包含在你的方案中，會使用其額度。',
  noHistory: '執行後，這裡會顯示每次執行的模型呼叫次數。',
  frequentHint: '每次檢查都會呼叫模型。改用只在有變化時喚醒代理的腳本，沒有變化的檢查就不花錢。',
  gateInChat: '在聊天中設定腳本觸發',
  gateInChatPrompt: (name, id) =>
    id
      ? `把我的例行工作「${name}」（ID ${id}）改成先由腳本檢查，只有在有變化時才喚醒你。`
      : '設定一個例行工作：每次檢查先執行腳本，只有在有變化時才喚醒你：',
  usageColumn: '用量',
  noModelCall: '未呼叫模型',
  retry: attempt => `重試 ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} 個 token · ${calls} 次呼叫`,
  unknownShort: '費用未知',
  includedShort: '方案內',
  periodSummary: (days, runs, tokens, cost) => `最近 ${days} 天：模型執行 ${runs} 次 · ${tokens} 個 token${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `佔此代理 token 的 ${percent}`,
  cardTitle: '例行工作',
  cardDescription: '此期間每個例行工作的用量。聊天計入上方的總計。',
  columns: { routine: '例行工作', checks: '檢查', tokens: 'Token', perRun: '每次', spend: '花費', lastRun: '上次執行' },
  silentChecks: count => `${count} 次未呼叫模型`,
  retries: count => `${count} 次重試`,
  failed: count => `${count} 次失敗`,
  rankedByTokens: '依 token 由高到低排序：部分執行沒有回報價格。',
  rankedBySpend: '依花費由高到低排序。',
  unknownRuns: count => `${count} 次執行費用未知`,
  historyLimited: '較早的嘗試已被清除，檢查次數可能偏少。',
  noneInPeriod: '此期間沒有執行任何例行工作。',
  unavailable: '查看例行工作用量需要此電腦上較新版本的 Hermes。',
  missingAgents: agents => `無法讀取 ${agents} 的例行工作，因此它們未列在此清單中。`,
  pause: '暫停',
  paused: '已暫停',
  pauseConfirm: name => `暫停 ${name}？`,
  pauseConfirmHint: '在「例行工作」頁面恢復之前，它不會再執行。',
  keepRunning: '繼續執行',
  pauseFailed: name => `無法暫停 ${name}。`
}

const RU_PLURAL = (count: number, one: string, few: string, many: string) => {
  const mod10 = count % 10
  const mod100 = count % 100

  if (mod10 === 1 && mod100 !== 11) {
    return one
  }

  return mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14) ? few : many
}

const ru: RoutineCostCopy = {
  checksNextDay: (count, n) =>
    count === 0
      ? 'В ближайшие 24 часа проверок нет.'
      : `${n} ${RU_PLURAL(count, 'проверка', 'проверки', 'проверок')} в ближайшие 24 часа.`,
  cappedByLimit: remaining => `Ограничено оставшимися запусками: ${remaining}.`,
  eachCheckRunsAgent: 'Каждая проверка запускает агента.',
  gatedChecks: max => `Каждая проверка сначала запускает свой скрипт; агент работает, только когда скрипт его будит (от 0 до ${max} запусков агента).`,
  scriptOnly: 'Только скрипт: без обращений к модели.',
  pace: (calls, cost) => `Последние запуски в среднем делали по ${calls} обращений к модели${cost ? ` на ${cost}` : ''}.`,
  dayCost: cost => `Около ${cost} в день при таком темпе.`,
  dayCostRange: (min, max) => `От ${min} до ${max} в день при таком темпе.`,
  costUnknown: 'Стоимость неизвестна: этот маршрут не сообщает цену.',
  included: 'Запуски входят в ваш тариф и расходуют его лимит.',
  noHistory: 'Число обращений к модели за запуск появится здесь после запуска.',
  frequentHint: 'Модель вызывается при каждой проверке. Скрипт, который будит агента только при изменениях, делает спокойные проверки бесплатными.',
  gateInChat: 'Настроить скрипт-фильтр в чате',
  gateInChatPrompt: (name, id) =>
    id
      ? `Измени мою регулярную задачу «${name}» (id ${id}): пусть сначала проверяет скрипт и будит тебя, только когда что-то изменилось.`
      : 'Настрой регулярную задачу, которая при каждой проверке запускает скрипт и будит тебя, только когда что-то изменилось: ',
  usageColumn: 'Расход',
  noModelCall: 'Без обращения к модели',
  retry: attempt => `Повтор ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} токенов · ${calls} ${RU_PLURAL(calls, 'обращение', 'обращения', 'обращений')}`,
  unknownShort: 'Стоимость неизвестна',
  includedShort: 'В тарифе',
  periodSummary: (days, runs, tokens, cost) =>
    `Последние ${days} дн.: ${runs} ${RU_PLURAL(runs, 'запуск', 'запуска', 'запусков')} модели · ${tokens} токенов${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `${percent} токенов этого агента`,
  cardTitle: 'Регулярные задачи',
  cardDescription: 'Сколько потратила каждая регулярная задача за период. Чаты учтены в итогах выше.',
  columns: { routine: 'Задача', checks: 'Проверки', tokens: 'Токены', perRun: 'За запуск', spend: 'Расходы', lastRun: 'Последний запуск' },
  silentChecks: count => `${count} без обращения к модели`,
  retries: count => `${count} ${RU_PLURAL(count, 'повтор', 'повтора', 'повторов')}`,
  failed: count => `${count} с ошибкой`,
  rankedByTokens: 'Отсортировано по токенам, сначала самые крупные: у некоторых запусков нет цены.',
  rankedBySpend: 'Отсортировано по расходам, сначала самые дорогие.',
  unknownRuns: count => `стоимость неизвестна для ${count} ${RU_PLURAL(count, 'запуска', 'запусков', 'запусков')}`,
  historyLimited: 'Старые попытки удалены, поэтому число проверок может быть занижено.',
  noneInPeriod: 'За этот период не запускалась ни одна регулярная задача.',
  unavailable: 'Для расхода регулярных задач нужна более новая версия Hermes на этом компьютере.',
  missingAgents: agents => `Не удалось прочитать регулярные задачи ${agents}, поэтому их нет в этом списке.`,
  pause: 'Приостановить',
  paused: 'Приостановлена',
  pauseConfirm: name => `Приостановить «${name}»?`,
  pauseConfirmHint: 'Она не будет запускаться, пока вы не возобновите её на странице регулярных задач.',
  keepRunning: 'Оставить',
  pauseFailed: name => `Не удалось приостановить «${name}».`
}

const ar: RoutineCostCopy = {
  checksNextDay: (count, n) => (count === 0 ? 'لا عمليات تحقق خلال الـ24 ساعة القادمة.' : `${n} عمليات تحقق خلال الـ24 ساعة القادمة.`),
  cappedByLimit: remaining => `محدودة بالمرات المتبقية في حد التشغيل: ${remaining}.`,
  eachCheckRunsAgent: 'كل عملية تحقق تشغّل الوكيل.',
  gatedChecks: max => `كل عملية تحقق تشغّل نصّها البرمجي أولًا؛ ولا يعمل الوكيل إلا إذا أيقظه النص (من 0 إلى ${max} مرات تشغيل للوكيل).`,
  scriptOnly: 'نص برمجي فقط: لا استدعاءات للنموذج.',
  pace: (calls, cost) => `استخدمت مرات التشغيل الأخيرة في المتوسط ${calls} استدعاءات للنموذج${cost ? ` بتكلفة ${cost}` : ''} لكل مرة.`,
  dayCost: cost => `نحو ${cost} يوميًا بهذه الوتيرة.`,
  dayCostRange: (min, max) => `بين ${min} و${max} يوميًا بهذه الوتيرة.`,
  costUnknown: 'التكلفة غير معروفة: هذا المسار لا يُبلغ عن سعر.',
  included: 'مرات التشغيل مشمولة في خطتك وتستهلك من حصتها.',
  noHistory: 'سيظهر هنا عدد استدعاءات النموذج لكل تشغيل بعد أن تعمل.',
  frequentHint: 'يستدعي هذا النموذج في كل عملية تحقق. نص برمجي يوقظ الوكيل فقط عند حدوث تغيير يجعل عمليات التحقق الهادئة مجانية.',
  gateInChat: 'إعداد نص برمجي للتشغيل في المحادثة',
  gateInChatPrompt: (name, id) =>
    id
      ? `غيّر مهمتي الروتينية «${name}» (المعرّف ${id}) بحيث يتحقق نص برمجي أولًا ولا يوقظك إلا عند حدوث تغيير.`
      : 'أعدّ مهمة روتينية تشغّل نصًا برمجيًا في كل عملية تحقق ولا توقظك إلا عند حدوث تغيير: ',
  usageColumn: 'الاستخدام',
  noModelCall: 'بلا استدعاء للنموذج',
  retry: attempt => `إعادة محاولة ${attempt - 1}`,
  runTokens: (tokens, calls) => `${tokens} رمز · ${calls} استدعاء`,
  unknownShort: 'تكلفة غير معروفة',
  includedShort: 'مشمول',
  periodSummary: (days, runs, tokens, cost) => `آخر ${days} يومًا: ${runs} مرات تشغيل للنموذج · ${tokens} رمز${cost ? ` · ${cost}` : ''}`,
  shareOfAgent: percent => `${percent} من رموز هذا الوكيل`,
  cardTitle: 'المهام الروتينية',
  cardDescription: 'ما استخدمته كل مهمة روتينية في هذه الفترة. المحادثات محسوبة في الإجماليات أعلاه.',
  columns: { routine: 'المهمة الروتينية', checks: 'عمليات التحقق', tokens: 'الرموز', perRun: 'لكل تشغيل', spend: 'الإنفاق', lastRun: 'آخر تشغيل' },
  silentChecks: count => `${count} بلا استدعاء للنموذج`,
  retries: count => `${count} إعادة محاولة`,
  failed: count => `${count} فشلت`,
  rankedByTokens: 'مرتبة حسب الرموز، الأعلى أولًا: بعض عمليات التشغيل بلا سعر مُبلغ عنه.',
  rankedBySpend: 'مرتبة حسب الإنفاق، الأعلى أولًا.',
  unknownRuns: count => `التكلفة غير معروفة لـ ${count} من عمليات التشغيل`,
  historyLimited: 'حُذفت المحاولات الأقدم، لذا قد يكون عدد عمليات التحقق أقل من الفعلي.',
  noneInPeriod: 'لم تعمل أي مهمة روتينية في هذه الفترة.',
  unavailable: 'يتطلب استخدام المهام الروتينية إصدارًا أحدث من Hermes على هذا الجهاز.',
  missingAgents: agents => `تعذّرت قراءة المهام الروتينية لدى ${agents}، لذا فهي غير موجودة في هذه القائمة.`,
  pause: 'إيقاف مؤقت',
  paused: 'متوقفة مؤقتًا',
  pauseConfirm: name => `إيقاف ${name} مؤقتًا؟`,
  pauseConfirmHint: 'لن تعمل حتى تستأنفها من صفحة المهام الروتينية.',
  keepRunning: 'إبقاؤها تعمل',
  pauseFailed: name => `تعذّر إيقاف ${name} مؤقتًا.`
}

const COPY: Record<BundledLocale, RoutineCostCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar }

export const routineCostCopy = redesignCopy('routineCost', COPY)

export function useRoutineCostCopy(): RoutineCostCopy {
  return routineCostCopy(useI18n().locale)
}
