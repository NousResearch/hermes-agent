import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** Redesigned sidebar copy for moving several search results into a project (portal-search-move.tsx). */
export interface SearchMoveCopy {
  select: string
  selectLabel: string
  cancel: string
  checkLabel: (title: string) => string
  selected: (count: number) => string
  /** Heading over checked chats the current results no longer list. */
  notInResults: string
  moveTo: string
  title: (count: number) => string
  destination: string
  noProjects: string
  working: string
  willMove: string
  busy: string
  otherAgent: (agent: string) => string
  alreadyThere: string
  confirm: (count: number) => string
  moving: string
  moved: string
  failed: string
  undo: (count: number) => string
  restored: string
  kept: string
  done: string
}

const COPY: Record<BundledLocale, SearchMoveCopy> = {
  en: {
    select: 'Select',
    selectLabel: 'Select chats from these results',
    cancel: 'Cancel',
    checkLabel: title => `Select ${title}`,
    selected: count => (count === 1 ? '1 chat selected' : `${count} chats selected`),
    notInResults: 'Selected, not in these results',
    moveTo: 'Move to project…',
    title: count => (count === 1 ? 'Move 1 chat' : `Move ${count} chats`),
    destination: 'Move into',
    noProjects: 'No projects to move into yet.',
    working: 'Working',
    willMove: 'Moves',
    busy: 'Stays: a turn is running. Move it when it finishes.',
    otherAgent: agent => `Stays: it belongs to ${agent}, and a project only holds its own agent's chats.`,
    alreadyThere: 'Stays: already in this project.',
    confirm: count => (count === 1 ? 'Move 1 chat' : `Move ${count} chats`),
    moving: 'Moving…',
    moved: 'Moved',
    failed: 'Could not move it.',
    undo: count => (count === 1 ? 'Undo 1 move' : `Undo ${count} moves`),
    restored: 'Moved back',
    kept: 'Changed since the move; left as it is.',
    done: 'Done'
  },
  fr: {
    select: 'Sélectionner',
    selectLabel: 'Sélectionner des conversations parmi ces résultats',
    cancel: 'Annuler',
    checkLabel: title => `Sélectionner ${title}`,
    selected: count => (count === 1 ? '1 conversation sélectionnée' : `${count} conversations sélectionnées`),
    notInResults: 'Sélectionnées, hors de ces résultats',
    moveTo: 'Déplacer vers un projet…',
    title: count => (count === 1 ? 'Déplacer 1 conversation' : `Déplacer ${count} conversations`),
    destination: 'Déplacer dans',
    noProjects: 'Aucun projet où déplacer pour le moment.',
    working: 'En cours',
    willMove: 'Déplacée',
    busy: 'Reste : un tour est en cours. Déplacez-la quand il sera terminé.',
    otherAgent: agent =>
      `Reste : elle appartient à ${agent}, et un projet ne contient que les conversations de son propre agent.`,
    alreadyThere: 'Reste : déjà dans ce projet.',
    confirm: count => (count === 1 ? 'Déplacer 1 conversation' : `Déplacer ${count} conversations`),
    moving: 'Déplacement…',
    moved: 'Déplacée',
    failed: 'Impossible de la déplacer.',
    undo: count => (count === 1 ? 'Annuler 1 déplacement' : `Annuler ${count} déplacements`),
    restored: 'Remise en place',
    kept: 'Modifiée depuis le déplacement ; laissée telle quelle.',
    done: 'Terminé'
  },
  de: {
    select: 'Auswählen',
    selectLabel: 'Chats aus diesen Ergebnissen auswählen',
    cancel: 'Abbrechen',
    checkLabel: title => `${title} auswählen`,
    selected: count => (count === 1 ? '1 Chat ausgewählt' : `${count} Chats ausgewählt`),
    notInResults: 'Ausgewählt, nicht in diesen Ergebnissen',
    moveTo: 'In Projekt verschieben…',
    title: count => (count === 1 ? '1 Chat verschieben' : `${count} Chats verschieben`),
    destination: 'Verschieben nach',
    noProjects: 'Noch keine Projekte zum Verschieben.',
    working: 'Läuft',
    willMove: 'Wird verschoben',
    busy: 'Bleibt: Eine Antwort läuft noch. Verschieben Sie ihn, wenn sie fertig ist.',
    otherAgent: agent => `Bleibt: Er gehört zu ${agent}, und ein Projekt enthält nur Chats seines eigenen Agenten.`,
    alreadyThere: 'Bleibt: bereits in diesem Projekt.',
    confirm: count => (count === 1 ? '1 Chat verschieben' : `${count} Chats verschieben`),
    moving: 'Wird verschoben…',
    moved: 'Verschoben',
    failed: 'Konnte nicht verschoben werden.',
    undo: count => (count === 1 ? '1 Verschiebung rückgängig machen' : `${count} Verschiebungen rückgängig machen`),
    restored: 'Zurückverschoben',
    kept: 'Seit dem Verschieben geändert; unverändert gelassen.',
    done: 'Fertig'
  },
  es: {
    select: 'Seleccionar',
    selectLabel: 'Seleccionar chats de estos resultados',
    cancel: 'Cancelar',
    checkLabel: title => `Seleccionar ${title}`,
    selected: count => (count === 1 ? '1 chat seleccionado' : `${count} chats seleccionados`),
    notInResults: 'Seleccionados, fuera de estos resultados',
    moveTo: 'Mover a un proyecto…',
    title: count => (count === 1 ? 'Mover 1 chat' : `Mover ${count} chats`),
    destination: 'Mover a',
    noProjects: 'Todavía no hay proyectos a los que mover.',
    working: 'En curso',
    willMove: 'Se mueve',
    busy: 'Se queda: hay un turno en curso. Muévelo cuando termine.',
    otherAgent: agent => `Se queda: pertenece a ${agent}, y un proyecto solo contiene chats de su propio agente.`,
    alreadyThere: 'Se queda: ya está en este proyecto.',
    confirm: count => (count === 1 ? 'Mover 1 chat' : `Mover ${count} chats`),
    moving: 'Moviendo…',
    moved: 'Movido',
    failed: 'No se pudo mover.',
    undo: count => (count === 1 ? 'Deshacer 1 movimiento' : `Deshacer ${count} movimientos`),
    restored: 'Devuelto',
    kept: 'Cambió después del movimiento; se deja como está.',
    done: 'Listo'
  },
  ja: {
    select: '選択',
    selectLabel: 'この結果からチャットを選択',
    cancel: 'キャンセル',
    checkLabel: title => `${title} を選択`,
    selected: count => `${count} 件のチャットを選択中`,
    notInResults: '選択済み（この結果にはありません）',
    moveTo: 'プロジェクトへ移動…',
    title: count => `${count} 件のチャットを移動`,
    destination: '移動先',
    noProjects: '移動先のプロジェクトはまだありません。',
    working: '実行中',
    willMove: '移動します',
    busy: '移動しません: ターンを実行中です。終わってから移動してください。',
    otherAgent: agent =>
      `移動しません: ${agent} のチャットです。プロジェクトには同じエージェントのチャットだけが入ります。`,
    alreadyThere: '移動しません: すでにこのプロジェクトにあります。',
    confirm: count => `${count} 件のチャットを移動`,
    moving: '移動中…',
    moved: '移動しました',
    failed: '移動できませんでした。',
    undo: count => `${count} 件の移動を元に戻す`,
    restored: '元に戻しました',
    kept: '移動後に変更されたため、そのままにしました。',
    done: '完了'
  },
  zh: {
    select: '选择',
    selectLabel: '从这些结果中选择对话',
    cancel: '取消',
    checkLabel: title => `选择 ${title}`,
    selected: count => `已选择 ${count} 个对话`,
    notInResults: '已选择，但不在当前结果中',
    moveTo: '移动到项目…',
    title: count => `移动 ${count} 个对话`,
    destination: '移动到',
    noProjects: '还没有可移入的项目。',
    working: '运行中',
    willMove: '将移动',
    busy: '保留原处：正在运行一轮对话。结束后再移动。',
    otherAgent: agent => `保留原处：它属于 ${agent}，项目只包含其所属智能体的对话。`,
    alreadyThere: '保留原处：已在此项目中。',
    confirm: count => `移动 ${count} 个对话`,
    moving: '正在移动…',
    moved: '已移动',
    failed: '无法移动。',
    undo: count => `撤销 ${count} 次移动`,
    restored: '已移回',
    kept: '移动后已被更改，保持现状。',
    done: '完成'
  },
  'zh-hant': {
    select: '選取',
    selectLabel: '從這些結果中選取對話',
    cancel: '取消',
    checkLabel: title => `選取 ${title}`,
    selected: count => `已選取 ${count} 個對話`,
    notInResults: '已選取，但不在目前結果中',
    moveTo: '移動到專案…',
    title: count => `移動 ${count} 個對話`,
    destination: '移動到',
    noProjects: '還沒有可移入的專案。',
    working: '執行中',
    willMove: '將移動',
    busy: '保留原處：正在執行一輪對話。結束後再移動。',
    otherAgent: agent => `保留原處：它屬於 ${agent}，專案只包含其所屬代理的對話。`,
    alreadyThere: '保留原處：已在此專案中。',
    confirm: count => `移動 ${count} 個對話`,
    moving: '正在移動…',
    moved: '已移動',
    failed: '無法移動。',
    undo: count => `復原 ${count} 次移動`,
    restored: '已移回',
    kept: '移動後已被變更，維持現狀。',
    done: '完成'
  },
  ru: {
    select: 'Выбрать',
    selectLabel: 'Выбрать чаты из этих результатов',
    cancel: 'Отмена',
    checkLabel: title => `Выбрать ${title}`,
    selected: count => `Выбрано чатов: ${count}`,
    notInResults: 'Выбраны, но не в этих результатах',
    moveTo: 'Переместить в проект…',
    title: count => `Переместить чаты: ${count}`,
    destination: 'Куда переместить',
    noProjects: 'Пока нет проектов для перемещения.',
    working: 'Работает',
    willMove: 'Будет перемещён',
    busy: 'Останется: идёт ход. Переместите чат, когда он закончится.',
    otherAgent: agent => `Останется: чат принадлежит ${agent}, а проект содержит только чаты своего агента.`,
    alreadyThere: 'Останется: уже в этом проекте.',
    confirm: count => `Переместить чаты: ${count}`,
    moving: 'Перемещение…',
    moved: 'Перемещён',
    failed: 'Не удалось переместить.',
    undo: count => `Отменить перемещения: ${count}`,
    restored: 'Возвращён',
    kept: 'Изменён после перемещения; оставлен как есть.',
    done: 'Готово'
  },
  ar: {
    select: 'تحديد',
    selectLabel: 'تحديد محادثات من هذه النتائج',
    cancel: 'إلغاء',
    checkLabel: title => `تحديد ${title}`,
    selected: count => `المحادثات المحددة: ${count}`,
    notInResults: 'محددة، وليست ضمن هذه النتائج',
    moveTo: 'نقل إلى مشروع…',
    title: count => `نقل المحادثات: ${count}`,
    destination: 'النقل إلى',
    noProjects: 'لا توجد مشاريع للنقل إليها بعد.',
    working: 'قيد العمل',
    willMove: 'ستُنقل',
    busy: 'تبقى: هناك دور قيد التشغيل. انقلها عندما ينتهي.',
    otherAgent: agent => `تبقى: إنها تخص ${agent}، والمشروع لا يضم إلا محادثات وكيله.`,
    alreadyThere: 'تبقى: موجودة بالفعل في هذا المشروع.',
    confirm: count => `نقل المحادثات: ${count}`,
    moving: 'جارٍ النقل…',
    moved: 'نُقلت',
    failed: 'تعذّر نقلها.',
    undo: count => `التراجع عن عمليات النقل: ${count}`,
    restored: 'أُعيدت',
    kept: 'تغيّرت بعد النقل؛ تُركت كما هي.',
    done: 'تم'
  }
}

export const searchMoveCopy = redesignCopy('portalSearchMove', COPY)

export function useSearchMoveCopy(): SearchMoveCopy {
  return searchMoveCopy(useI18n().locale)
}
