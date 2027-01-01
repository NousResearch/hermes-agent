import type { CANONICAL_GROUP_LOCALES } from './canonical-group-locales'
import { GROUP_CHAT_CHROME, type GroupChatChromeMessages } from './group-chrome-locales'
import { GROUP_CHAT_ERRORS, type GroupChatErrorMessages } from './group-error-locales'

/** Shared group chat copy, including the Desktop member picker and roster. */
export interface GroupChatMessages extends GroupChatChromeMessages, GroupChatErrorMessages {
  mentionBot: string
  mentionEveryone: string
  mentionUser: string
  createDesc: (max: number) => string
  manageMembersDesc: (max: number, group: string) => string
  deleteDesc: (group: string) => string
  memberSizeError: (max: number) => string
  manageMembers: string
  remoteMemberLocked: string
  memberNameConflict: string
  memberUnavailable: string
  memberEditBusy: string
  memberEditFailed: string
  saveMembers: string
  deleted: (group: string) => string
  globalCount: (count: number) => string
  noBots: string
  noBotsMatch: (query: string) => string
  createBotFirst: string
  /** Lead-in when bots exist but none can be seated; each is listed with its reason. */
  noSeatableBots: string
  /** Lead-in for the bots listed under the seatable ones that cannot join here, each with its reason. */
  cannotJoinHere: string
  /** The picked-bots row before anything is picked (redesign). */
  nonePicked: string
  /** Why a bot on this connection is missing from the picker: the gateway's `seatable_profiles` excludes it. */
  unseatableHere: string
  startInComposer: () => string
  memberAdded: (bot: string, group: string) => string
  memberRemoved: (bot: string, group: string) => string
  newGroup: string
  namePlaceholder: string
  created: (group: string, count: number) => string
  memberGroups: (groups: string) => string
  createAction: string
  browserCommentsAdded: (count: number, group: string) => string
  memberCount: (count: number) => string
  allHeldStatus: (count: number) => string
  availableCount: (available: number, total: number) => string
  disbandDescPrefix: string
  disbandDescSuffix: (count: number) => string
  pinGroup: string
  unpinGroup: string
  groupPinned: (group: string) => string
  groupUnpinned: (group: string) => string
}

export function russianNoun(count: number, one: string, few: string, many: string): string {
  return count % 10 === 1 && count % 100 !== 11
    ? one
    : count % 10 >= 2 && count % 10 <= 4 && (count % 100 < 12 || count % 100 > 14)
      ? few
      : many
}

function arabicBots(count: number, dual = 'روبوتان'): string {
  return count === 0
    ? 'لا روبوتات'
    : count === 1
      ? 'روبوت واحد'
      : count === 2
        ? dual
        : `${count} ${count % 100 >= 3 && count % 100 <= 10 ? 'روبوتات' : count % 100 >= 11 ? 'روبوتًا' : 'روبوت'}`
}

export const GROUP_CHAT_LOCALES = {
  en: {
    ...GROUP_CHAT_CHROME['en'],
    ...GROUP_CHAT_ERRORS['en'],
    mentionBot: 'Bot in this group chat',
    mentionEveryone: 'Everyone in the group chat',
    mentionUser: 'You — the group chat is waiting on a human',
    createDesc: max =>
      `Pick 2–${max} bots. Local memberships sync through each bot profile; for bots on other computers, membership is saved in this group chat only.`,
    manageMembersDesc: (max, group) =>
      `Pick 2–${max} bots for “${group}”. The group chat, its history and its member sessions stay as they are.`,
    deleteDesc: group =>
      `This removes “${group}” from its bots and clears the shared group chat history. The bots and their individual chats are kept.`,
    memberSizeError: max => `A group chat needs between 2 and ${max} bots`,
    manageMembers: 'Manage members',
    remoteMemberLocked: 'On another gateway · kept in this group chat',
    memberNameConflict: 'This name or handle is already in use in this group chat.',
    memberUnavailable: 'No longer available. Uncheck it or wait for it to return to save.',
    memberEditBusy: 'Finish or stop the current group chat work before editing members.',
    memberEditFailed: 'Couldn’t save the group chat members. Try again.',
    saveMembers: 'Save members',
    deleted: group => `Deleted group “${group}”`,
    globalCount: count => `${count} global group chat${count === 1 ? '' : 's'}`,
    noBots: 'No bots in this group chat',
    noBotsMatch: query => `No bots match “${query}”`,
    createBotFirst: 'No bots yet — create one first.',
    noSeatableBots: 'None of your bots can join a group chat here yet:',
    cannotJoinHere: 'These bots can’t join a group chat here:',
    nonePicked: 'No bots picked yet',
    unseatableHere: 'this gateway doesn’t seat it in group chats — it isn’t served here, or it’s being retired',
    startInComposer: () => 'New group chats start in the group composer.',
    memberAdded: (bot, group) => `${bot} added to “${group}”`,
    memberRemoved: (bot, group) => `${bot} removed from “${group}”`,
    newGroup: 'New group…',
    namePlaceholder: 'Group name (e.g. Research)',
    created: (group, count) => `“${group}” created with ${count} bot${count === 1 ? '' : 's'}`,
    memberGroups: groups => `in ${groups}`,
    createAction: 'Create group',
    browserCommentsAdded: (count, group) =>
      `${count} browser comment${count === 1 ? '' : 's'} added to ${group}. Review the new thread draft before sending.`,
    memberCount: count => `${count} bot${count === 1 ? '' : 's'}`,
    allHeldStatus: count => (count === 1 ? 'The bot is paused' : `All ${count} bots are paused`),
    availableCount: (available, total) => `${available} of ${total} available`,
    disbandDescPrefix: 'This removes the ',
    disbandDescSuffix: count =>
      ` grouping from its ${count} bot${count === 1 ? '' : 's'} and clears the shared group chat log. ${count === 1 ? 'The bot itself and its per-group sessions are' : 'The bots themselves and their per-group sessions are'} kept.`,
    pinGroup: 'Pin to top',
    unpinGroup: 'Unpin',
    groupPinned: group => `${group} pinned to top`,
    groupUnpinned: group => `${group} unpinned`
  },
  ja: {
    ...GROUP_CHAT_CHROME['ja'],
    ...GROUP_CHAT_ERRORS['ja'],
    mentionBot: 'このグループチャットのボット',
    mentionEveryone: 'グループチャットの全員',
    mentionUser: 'あなた — グループチャットは人による対応を待っています',
    createDesc: max =>
      `ボットを2〜${max}体選んでください。同じコンピューター上のメンバー情報は各ボットのプロファイルを通じて同期されます。ほかのコンピューターのボットの参加情報は、このグループチャット内だけで保持されます。`,
    manageMembersDesc: (max, group) =>
      `「${group}」のボットを2〜${max}体選んでください。グループチャット、履歴、メンバーのセッションはそのまま保持されます。`,
    deleteDesc: group =>
      `「${group}」からボットを外し、グループチャットの共有履歴を消去します。ボットと個別のチャットは保持されます。`,
    memberSizeError: max => `グループチャットには2〜${max}体のボットが必要です`,
    manageMembers: 'メンバーを管理',
    remoteMemberLocked: '別のゲートウェイ · このグループチャットに残ります',
    memberNameConflict: 'このボットの名前またはハンドルは、すでにこのグループチャットで使われています。',
    memberUnavailable: '現在は利用できません。保存するにはチェックを外すか、復帰を待ってください。',
    memberEditBusy: 'メンバーを編集する前に、グループチャットで進行中の作業を完了するか停止してください。',
    memberEditFailed: 'グループチャットのメンバーを保存できませんでした。もう一度お試しください。',
    saveMembers: 'メンバーを保存',
    deleted: group => `グループ「${group}」を削除しました`,
    globalCount: count => `全体のグループチャット${count}件`,
    noBots: 'このグループチャットにはボットがいません',
    noBotsMatch: query => `「${query}」に一致するボットはありません`,
    createBotFirst: 'まだボットがいません。まず作成してください。',
    noSeatableBots: 'ここではまだどのボットもグループチャットに参加できません：',
    cannotJoinHere: 'これらのボットはここではグループチャットに参加できません：',
    nonePicked: 'まだボットが選ばれていません',
    unseatableHere:
      'このゲートウェイはこのボットをグループチャットに参加させません — ここで提供されていないか、廃止中です',
    startInComposer: () => '新しいグループチャットはグループの入力欄から始めます。',
    memberAdded: (bot, group) => `${bot}を「${group}」に追加しました`,
    memberRemoved: (bot, group) => `${bot}を「${group}」から外しました`,
    newGroup: '新しいグループ…',
    namePlaceholder: 'グループ名（例：リサーチ）',
    created: (group, count) => `ボット${count}体で「${group}」を作成しました`,
    memberGroups: groups => `${groups}に参加`,
    createAction: 'グループを作成',
    browserCommentsAdded: (count, group) =>
      `ブラウザーのコメント${count}件を${group}に追加しました。送信前に新しいスレッドの下書きを確認してください。`,
    memberCount: count => `ボット${count}体`,
    allHeldStatus: count => `すべてのボット（${count}体）が一時停止中`,
    availableCount: (available, total) => `${total}体中${available}体が利用可能`,
    disbandDescPrefix: '',
    disbandDescSuffix: count =>
      `からボット${count}体を外し、グループチャットの共有履歴を消去します。ボット自体と各グループのセッションは保持されます。`,
    pinGroup: '先頭にピン留め',
    unpinGroup: 'ピン留めを解除',
    groupPinned: group => `${group}を先頭にピン留めしました`,
    groupUnpinned: group => `${group}のピン留めを解除しました`
  },
  zh: {
    ...GROUP_CHAT_CHROME['zh'],
    ...GROUP_CHAT_ERRORS['zh'],
    mentionBot: '此群聊中的机器人',
    mentionEveryone: '群聊中的所有人',
    mentionUser: '你 — 群聊正在等待人工回应',
    createDesc: max =>
      `选择 2–${max} 个机器人。本机成员关系通过各机器人的配置文件同步；其他电脑上机器人的成员关系仅保存在此群聊中。`,
    manageMembersDesc: (max, group) => `为“${group}”选择 2–${max} 个机器人。群聊、历史记录和成员会话均保持不变。`,
    deleteDesc: group => `这将把机器人移出“${group}”并清除群聊的共享历史记录。机器人及其单独聊天会保留。`,
    memberSizeError: max => `群聊需要 2 到 ${max} 个机器人`,
    manageMembers: '管理成员',
    remoteMemberLocked: '位于其他网关 · 保留在此群聊',
    memberNameConflict: '此机器人的名称或用户名已在此群聊中使用。',
    memberUnavailable: '已不可用。取消勾选或等待其恢复后才能保存。',
    memberEditBusy: '请先完成或停止群聊中正在进行的工作，再编辑成员。',
    memberEditFailed: '无法保存群聊成员。请重试。',
    saveMembers: '保存成员',
    deleted: group => `已删除群组“${group}”`,
    globalCount: count => `${count} 个全局群聊`,
    noBots: '此群聊中没有机器人',
    noBotsMatch: query => `没有匹配“${query}”的机器人`,
    createBotFirst: '还没有机器人，请先创建一个。',
    noSeatableBots: '这里还没有可加入群聊的机器人：',
    cannotJoinHere: '这些机器人无法在此加入群聊：',
    nonePicked: '尚未选择机器人',
    unseatableHere: '此网关不会让它加入群聊——它不在此处提供，或正在停用',
    startInComposer: () => '请在群组消息输入框中开始新群聊。',
    memberAdded: (bot, group) => `已将 ${bot} 加入“${group}”`,
    memberRemoved: (bot, group) => `已将 ${bot} 移出“${group}”`,
    newGroup: '新建群组…',
    namePlaceholder: '群组名称（例如：研究）',
    created: (group, count) => `已创建“${group}”，包含 ${count} 个机器人`,
    memberGroups: groups => `所在群组：${groups}`,
    createAction: '创建群组',
    browserCommentsAdded: (count, group) => `已将 ${count} 条浏览器评论添加到 ${group}。发送前请检查新话题草稿。`,
    memberCount: count => `${count} 个机器人`,
    allHeldStatus: count => `全部 ${count} 个机器人已暂停`,
    availableCount: (available, total) => `${total} 个中 ${available} 个可用`,
    disbandDescPrefix: '',
    disbandDescSuffix: count =>
      ` 的分组将从 ${count} 个机器人中移除，并清空共享群聊日志。机器人本身及其各群组会话都会保留。`,
    pinGroup: '置顶',
    unpinGroup: '取消置顶',
    groupPinned: group => `已将 ${group} 置顶`,
    groupUnpinned: group => `已取消置顶 ${group}`
  },
  'zh-hant': {
    ...GROUP_CHAT_CHROME['zh-hant'],
    ...GROUP_CHAT_ERRORS['zh-hant'],
    mentionBot: '此群組聊天中的機器人',
    mentionEveryone: '群組聊天中的所有人',
    mentionUser: '你 — 群組聊天正在等待人工回應',
    createDesc: max =>
      `選擇 2–${max} 個機器人。本機成員關係透過各機器人的設定檔同步；其他電腦上機器人的成員關係僅保存在此群組聊天中。`,
    manageMembersDesc: (max, group) =>
      `為「${group}」選擇 2–${max} 個機器人。群組聊天、歷史記錄和成員工作階段均保持不變。`,
    deleteDesc: group => `這會將機器人移出「${group}」並清除群組聊天的共用歷史記錄。機器人及其個別聊天會保留。`,
    memberSizeError: max => `群組聊天需要 2 到 ${max} 個機器人`,
    manageMembers: '管理成員',
    remoteMemberLocked: '位於其他閘道 · 保留在此聊天室',
    memberNameConflict: '此機器人的名稱或使用者名稱已在此群組聊天中使用。',
    memberUnavailable: '已無法使用。請取消勾選或等待其恢復後再儲存。',
    memberEditBusy: '請先完成或停止群組聊天中正在進行的工作，再編輯成員。',
    memberEditFailed: '無法儲存群組聊天成員。請重試。',
    saveMembers: '儲存成員',
    deleted: group => `已刪除群組「${group}」`,
    globalCount: count => `${count} 個全域群組聊天`,
    noBots: '此群組聊天中沒有機器人',
    noBotsMatch: query => `沒有符合「${query}」的機器人`,
    createBotFirst: '還沒有機器人，請先建立一個。',
    noSeatableBots: '這裡還沒有可加入群組聊天的機器人：',
    cannotJoinHere: '這些機器人無法在此加入群組聊天：',
    nonePicked: '尚未選擇機器人',
    unseatableHere: '此閘道不會讓它加入群組聊天——它不在此處提供，或正在停用',
    startInComposer: () => '請在群組訊息輸入框中開始新的群組聊天。',
    memberAdded: (bot, group) => `已將 ${bot} 加入「${group}」`,
    memberRemoved: (bot, group) => `已將 ${bot} 移出「${group}」`,
    newGroup: '新增群組…',
    namePlaceholder: '群組名稱（例如：研究）',
    created: (group, count) => `已建立「${group}」，包含 ${count} 個機器人`,
    memberGroups: groups => `所在群組：${groups}`,
    createAction: '建立群組',
    browserCommentsAdded: (count, group) => `已將 ${count} 則瀏覽器留言加入 ${group}。傳送前請檢查新討論串草稿。`,
    memberCount: count => `${count} 個機器人`,
    allHeldStatus: count => `全部 ${count} 個機器人已暫停`,
    availableCount: (available, total) => `${total} 個中 ${available} 個可用`,
    disbandDescPrefix: '',
    disbandDescSuffix: count =>
      ` 的分組將從 ${count} 個機器人中移除，並清空共享群組聊天日誌。機器人本身及其各群組工作階段都會保留。`,
    pinGroup: '釘選到頂端',
    unpinGroup: '取消釘選',
    groupPinned: group => `已將 ${group} 釘選到頂端`,
    groupUnpinned: group => `已取消釘選 ${group}`
  },
  ar: {
    ...GROUP_CHAT_CHROME['ar'],
    ...GROUP_CHAT_ERRORS['ar'],
    mentionBot: 'روبوت في محادثة المجموعة هذه',
    mentionEveryone: 'الجميع في محادثة المجموعة',
    mentionUser: 'أنت — محادثة المجموعة تنتظر ردًا من شخص',
    createDesc: max =>
      `اختر ما بين روبوتين و${arabicBots(max, 'روبوتين')}. تُزامَن العضويات المحلية عبر ملف تعريف كل روبوت؛ أما عضوية الروبوتات على أجهزة أخرى فتُحفظ في محادثة المجموعة هذه فقط.`,
    manageMembersDesc: (max, group) =>
      `اختر ما بين روبوتين و${arabicBots(max, 'روبوتين')} لـ «${group}». تبقى محادثة المجموعة وسجلها وجلسات أعضائها كما هي.`,
    deleteDesc: group =>
      `يؤدي هذا إلى إزالة «${group}» من روبوتاتها ومسح السجل المشترك لمحادثة المجموعة. تبقى الروبوتات ومحادثاتها الفردية محفوظة.`,
    memberSizeError: max => `تحتاج محادثة المجموعة إلى ما بين روبوتين و${arabicBots(max, 'روبوتين')}`,
    manageMembers: 'إدارة الأعضاء',
    remoteMemberLocked: 'على بوابة أخرى · يبقى في محادثة المجموعة',
    memberNameConflict: 'اسم هذا الروبوت أو معرّفه مستخدم بالفعل في محادثة المجموعة.',
    memberUnavailable: 'لم يعد متاحًا. ألغِ تحديده أو انتظر عودته للحفظ.',
    memberEditBusy: 'أكمل العمل الحالي في محادثة المجموعة أو أوقفه قبل تعديل الأعضاء.',
    memberEditFailed: 'تعذّر حفظ أعضاء محادثة المجموعة. حاول مجددًا.',
    saveMembers: 'حفظ الأعضاء',
    deleted: group => `حُذفت المجموعة «${group}»`,
    globalCount: count => `محادثات المجموعات العامة: ${count}`,
    noBots: 'لا توجد روبوتات في محادثة المجموعة هذه',
    noBotsMatch: query => `لا توجد روبوتات تطابق «${query}»`,
    createBotFirst: 'لا توجد روبوتات بعد — أنشئ واحدًا أولًا.',
    noSeatableBots: 'لا يمكن لأي من روبوتاتك الانضمام إلى محادثة مجموعة هنا بعد:',
    cannotJoinHere: 'لا يمكن لهذه الروبوتات الانضمام إلى محادثة مجموعة هنا:',
    nonePicked: 'لم يتم اختيار أي روبوت بعد',
    unseatableHere: 'لا تضمّه هذه البوابة إلى محادثات المجموعات — فهو غير مُقدَّم هنا أو قيد الإيقاف',
    startInComposer: () => 'ابدأ محادثات المجموعات الجديدة من مربع كتابة رسائل المجموعة.',
    memberAdded: (bot, group) => `أُضيف ${bot} إلى «${group}»`,
    memberRemoved: (bot, group) => `أُزيل ${bot} من «${group}»`,
    newGroup: 'مجموعة جديدة…',
    namePlaceholder: 'اسم المجموعة (مثلًا: البحث)',
    created: (group, count) => `أُنشئت «${group}». عدد الروبوتات: ${count}`,
    memberGroups: groups => `في ${groups}`,
    createAction: 'إنشاء مجموعة',
    browserCommentsAdded: (count, group) =>
      `أُضيفت تعليقات المتصفح إلى ${group} (العدد: ${count}). راجع مسودة سلسلة الرسائل الجديدة قبل الإرسال.`,
    memberCount: count => arabicBots(count),
    allHeldStatus: count =>
      count === 0
        ? 'لا توجد روبوتات لإيقافها مؤقتًا'
        : count === 1
          ? 'الروبوت متوقف مؤقتًا'
          : count === 2
            ? 'الروبوتان متوقفان مؤقتًا'
            : `جميع الروبوتات متوقفة مؤقتًا (${count})`,
    availableCount: (available, total) => `المتاح: ${available} من ${total}`,
    disbandDescPrefix: 'يؤدي هذا إلى إزالة المجموعة ',
    disbandDescSuffix: count =>
      ` من أعضائها (${arabicBots(count, 'روبوتين')}) ومسح السجل المشترك لمحادثة المجموعة. ${count === 1 ? 'يبقى الروبوت نفسه وجلساته الخاصة بكل مجموعة محفوظة.' : count === 2 ? 'يبقى الروبوتان وجلساتهما الخاصة بكل مجموعة محفوظة.' : 'تبقى الروبوتات نفسها وجلساتها الخاصة بكل مجموعة محفوظة.'}`,
    pinGroup: 'تثبيت في الأعلى',
    unpinGroup: 'إلغاء التثبيت',
    groupPinned: group => `تم تثبيت ${group} في الأعلى`,
    groupUnpinned: group => `تم إلغاء تثبيت ${group}`
  },
  ru: {
    ...GROUP_CHAT_CHROME['ru'],
    ...GROUP_CHAT_ERRORS['ru'],
    mentionBot: 'Бот в этом групповом чате',
    mentionEveryone: 'Все участники группового чата',
    mentionUser: 'Вы — групповой чат ждёт ответа человека',
    createDesc: max =>
      `Выберите от 2 до ${max} ботов. Локальное членство синхронизируется через профиль каждого бота; для ботов с других компьютеров сведения об участии хранятся только в этом групповом чате.`,
    manageMembersDesc: (max, group) =>
      `Выберите от 2 до ${max} ботов для «${group}». Групповой чат, его история и сеансы участников сохранятся.`,
    deleteDesc: group =>
      `Группа «${group}» будет удалена из списка групп её ботов, а общая история группового чата будет очищена. Боты и их личные чаты сохранятся.`,
    memberSizeError: max => `Для группового чата нужно от 2 до ${max} ботов`,
    manageMembers: 'Управление участниками',
    remoteMemberLocked: 'На другом шлюзе · остаётся в чате',
    memberNameConflict: 'Имя или псевдоним этого бота уже используется в групповом чате.',
    memberUnavailable: 'Больше недоступен. Снимите отметку или дождитесь его возвращения, чтобы сохранить.',
    memberEditBusy: 'Прежде чем менять участников, завершите или остановите текущую работу в групповом чате.',
    memberEditFailed: 'Не удалось сохранить список участников группового чата. Попробуйте ещё раз.',
    saveMembers: 'Сохранить участников',
    deleted: group => `Группа «${group}» удалена`,
    globalCount: count =>
      `${count} ${russianNoun(count, 'общий групповой чат', 'общих групповых чата', 'общих групповых чатов')}`,
    noBots: 'В этом групповом чате нет ботов',
    noBotsMatch: query => `Нет ботов по запросу «${query}»`,
    createBotFirst: 'Ботов пока нет — сначала создайте бота.',
    noSeatableBots: 'Пока ни один ваш бот не может присоединиться к групповому чату здесь:',
    cannotJoinHere: 'Эти боты не могут присоединиться к групповому чату здесь:',
    nonePicked: 'Боты ещё не выбраны',
    unseatableHere: 'этот шлюз не добавляет его в групповые чаты — он здесь не обслуживается или выводится из работы',
    startInComposer: () => 'Начинайте новые групповые чаты в поле ввода сообщений группы.',
    memberAdded: (bot, group) => `${bot} добавлен в «${group}»`,
    memberRemoved: (bot, group) => `${bot} удалён из «${group}»`,
    newGroup: 'Новая группа…',
    namePlaceholder: 'Название группы (например, Исследования)',
    created: (group, count) =>
      `Группа «${group}» создана. В ней ${count} ${russianNoun(count, 'бот', 'бота', 'ботов')}.`,
    memberGroups: groups => `в ${groups}`,
    createAction: 'Создать группу',
    browserCommentsAdded: (count, group) =>
      `В «${group}» добавлены комментарии из браузера: ${count}. Проверьте черновик новой ветки перед отправкой.`,
    memberCount: count => `${count} ${russianNoun(count, 'бот', 'бота', 'ботов')}`,
    allHeldStatus: count => (count === 1 ? 'Бот приостановлен' : `Все боты приостановлены (${count})`),
    availableCount: (available, total) => `Доступно: ${available} из ${total}`,
    disbandDescPrefix: 'Группа ',
    disbandDescSuffix: count =>
      ` будет удалена у ${count} ${russianNoun(count, 'бота', 'ботов', 'ботов')}, а общая история группового чата будет очищена. ${count === 1 ? 'Сам бот и его сеансы' : 'Сами боты и их сеансы'} в группах сохранятся.`,
    pinGroup: 'Закрепить наверху',
    unpinGroup: 'Открепить',
    groupPinned: group => `Группа «${group}» закреплена наверху`,
    groupUnpinned: group => `Группа «${group}» откреплена`
  },
  fr: {
    ...GROUP_CHAT_CHROME['fr'],
    ...GROUP_CHAT_ERRORS['fr'],
    mentionBot: 'Bot de cette discussion de groupe',
    mentionEveryone: 'Tous les membres de la discussion de groupe',
    mentionUser: 'Vous — la discussion de groupe attend une intervention humaine',
    createDesc: max =>
      `Choisissez de 2 à ${max} bots. Les appartenances locales se synchronisent via le profil de chaque bot ; pour les bots sur d’autres ordinateurs, l’appartenance n’est enregistrée que dans cette discussion de groupe.`,
    manageMembersDesc: (max, group) =>
      `Choisissez de 2 à ${max} bots pour « ${group} ». La discussion de groupe, son historique et les sessions de ses membres sont conservés.`,
    deleteDesc: group =>
      `Ceci retire « ${group} » des groupes de ses bots et efface l’historique partagé de la discussion de groupe. Les bots et leurs discussions individuelles sont conservés.`,
    memberSizeError: max => `Une discussion de groupe nécessite de 2 à ${max} bots`,
    manageMembers: 'Gérer les membres',
    remoteMemberLocked: 'Sur une autre passerelle · reste dans le groupe',
    memberNameConflict: 'Le nom ou l’identifiant de ce bot est déjà utilisé dans la discussion de groupe.',
    memberUnavailable: 'N’est plus disponible. Décochez-le ou attendez son retour pour enregistrer.',
    memberEditBusy:
      'Terminez ou arrêtez les tâches en cours dans la discussion de groupe avant de modifier ses membres.',
    memberEditFailed: 'Impossible d’enregistrer les membres de la discussion de groupe. Réessayez.',
    saveMembers: 'Enregistrer les membres',
    deleted: group => `Groupe « ${group} » supprimé`,
    globalCount: count => `${count} discussion${count > 1 ? 's' : ''} de groupe globale${count > 1 ? 's' : ''}`,
    noBots: 'Aucun bot dans cette discussion de groupe',
    noBotsMatch: query => `Aucun bot ne correspond à « ${query} »`,
    createBotFirst: 'Aucun bot pour le moment — créez-en un d’abord.',
    noSeatableBots: 'Aucun de vos bots ne peut encore rejoindre une discussion de groupe ici :',
    cannotJoinHere: 'Ces bots ne peuvent pas rejoindre une discussion de groupe ici :',
    nonePicked: 'Aucun bot choisi pour l’instant',
    unseatableHere:
      'cette passerelle ne l’accepte pas dans les discussions de groupe — il n’est pas servi ici ou il est en cours de retrait',
    startInComposer: () => 'Les nouvelles discussions de groupe commencent dans le champ de saisie du groupe.',
    memberAdded: (bot, group) => `${bot} ajouté à « ${group} »`,
    memberRemoved: (bot, group) => `${bot} retiré de « ${group} »`,
    newGroup: 'Nouveau groupe…',
    namePlaceholder: 'Nom du groupe (par ex. Recherche)',
    created: (group, count) => `« ${group} » créé avec ${count} bot${count > 1 ? 's' : ''}`,
    memberGroups: groups => `dans ${groups}`,
    createAction: 'Créer le groupe',
    browserCommentsAdded: (count, group) =>
      `${count} commentaire${count > 1 ? 's' : ''} du navigateur ajouté${count > 1 ? 's' : ''} à ${group}. Vérifiez le brouillon du nouveau fil avant l’envoi.`,
    memberCount: count => `${count} bot${count > 1 ? 's' : ''}`,
    allHeldStatus: count => (count === 1 ? 'Le bot est en pause' : `Les ${count} bots sont tous en pause`),
    availableCount: (available, total) => `${available} sur ${total} disponible${available > 1 ? 's' : ''}`,
    disbandDescPrefix: 'Ceci retire le groupe ',
    disbandDescSuffix: count =>
      ` de ${count === 1 ? 'son bot' : `ses ${count} bots`} et efface l’historique partagé de la discussion de groupe. ${count === 1 ? 'Le bot et ses sessions' : 'Les bots et leurs sessions'} par groupe sont conservés.`,
    pinGroup: 'Épingler en haut',
    unpinGroup: 'Désépingler',
    groupPinned: group => `Groupe « ${group} » épinglé en haut`,
    groupUnpinned: group => `Groupe « ${group} » désépinglé`
  },
  de: {
    ...GROUP_CHAT_CHROME['de'],
    ...GROUP_CHAT_ERRORS['de'],
    mentionBot: 'Bot in diesem Gruppenchat',
    mentionEveryone: 'Alle im Gruppenchat',
    mentionUser: 'Sie — der Gruppenchat wartet auf eine menschliche Antwort',
    createDesc: max =>
      `Wählen Sie 2–${max} Bots. Lokale Mitgliedschaften werden über das jeweilige Bot-Profil synchronisiert; für Bots auf anderen Computern wird die Mitgliedschaft nur in diesem Gruppenchat gespeichert.`,
    manageMembersDesc: (max, group) =>
      `Wählen Sie 2–${max} Bots für „${group}“. Der Gruppenchat, sein Verlauf und die Sitzungen seiner Mitglieder bleiben erhalten.`,
    deleteDesc: group =>
      `Dies entfernt „${group}“ aus den Gruppen seiner Bots und löscht den gemeinsamen Verlauf des Gruppenchats. Die Bots und ihre einzelnen Chats bleiben erhalten.`,
    memberSizeError: max => `Ein Gruppenchat braucht 2 bis ${max} Bots`,
    manageMembers: 'Mitglieder verwalten',
    remoteMemberLocked: 'Auf einem anderen Gateway · bleibt im Chat',
    memberNameConflict: 'Der Name oder Benutzername dieses Bots wird in diesem Gruppenchat bereits verwendet.',
    memberUnavailable:
      'Nicht mehr verfügbar. Entfernen Sie das Häkchen oder warten Sie, bis er zurück ist, um zu speichern.',
    memberEditBusy: 'Beenden oder stoppen Sie die laufende Arbeit im Gruppenchat, bevor Sie Mitglieder bearbeiten.',
    memberEditFailed: 'Die Mitglieder des Gruppenchats konnten nicht gespeichert werden. Versuchen Sie es erneut.',
    saveMembers: 'Mitglieder speichern',
    deleted: group => `Gruppe „${group}“ gelöscht`,
    globalCount: count => `${count} globale${count === 1 ? 'r Gruppenchat' : ' Gruppenchats'}`,
    noBots: 'Keine Bots in diesem Gruppenchat',
    noBotsMatch: query => `Keine Bots für „${query}“ gefunden`,
    createBotFirst: 'Noch keine Bots — erstellen Sie zuerst einen.',
    noSeatableBots: 'Noch keiner Ihrer Bots kann hier einem Gruppenchat beitreten:',
    cannotJoinHere: 'Diese Bots können hier keinem Gruppenchat beitreten:',
    nonePicked: 'Noch keine Bots ausgewählt',
    unseatableHere:
      'dieses Gateway nimmt ihn nicht in Gruppenchats auf – er wird hier nicht bereitgestellt oder wird gerade stillgelegt',
    startInComposer: () => 'Neue Gruppenchats beginnen im Eingabefeld der Gruppe.',
    memberAdded: (bot, group) => `${bot} zu „${group}“ hinzugefügt`,
    memberRemoved: (bot, group) => `${bot} aus „${group}“ entfernt`,
    newGroup: 'Neue Gruppe…',
    namePlaceholder: 'Gruppenname (z. B. Recherche)',
    created: (group, count) => `„${group}“ mit ${count} Bot${count === 1 ? '' : 's'} erstellt`,
    memberGroups: groups => `in ${groups}`,
    createAction: 'Gruppe erstellen',
    browserCommentsAdded: (count, group) =>
      `${count} Browserkommentar${count === 1 ? '' : 'e'} zu ${group} hinzugefügt. Prüfen Sie den Entwurf des neuen Threads vor dem Senden.`,
    memberCount: count => `${count} Bot${count === 1 ? '' : 's'}`,
    allHeldStatus: count => (count === 1 ? 'Der Bot ist pausiert' : `Alle ${count} Bots sind pausiert`),
    availableCount: (available, total) => `${available} von ${total} verfügbar`,
    disbandDescPrefix: 'Dies entfernt die Gruppe ',
    disbandDescSuffix: count =>
      ` von ${count === 1 ? 'ihrem Bot' : `ihren ${count} Bots`} und löscht den gemeinsamen Verlauf des Gruppenchats. ${count === 1 ? 'Der Bot selbst und seine Sitzungen' : 'Die Bots selbst und ihre Sitzungen'} pro Gruppe bleiben erhalten.`,
    pinGroup: 'Oben anheften',
    unpinGroup: 'Lösen',
    groupPinned: group => `„${group}“ oben angeheftet`,
    groupUnpinned: group => `„${group}“ gelöst`
  },
  es: {
    ...GROUP_CHAT_CHROME['es'],
    ...GROUP_CHAT_ERRORS['es'],
    mentionBot: 'Bot de este chat de grupo',
    mentionEveryone: 'Todos los miembros del chat de grupo',
    mentionUser: 'Tú — el chat de grupo espera una respuesta humana',
    createDesc: max =>
      `Elige de 2 a ${max} bots. Las pertenencias locales se sincronizan a través del perfil de cada bot; para los bots de otros equipos, la pertenencia solo se guarda en este chat de grupo.`,
    manageMembersDesc: (max, group) =>
      `Elige de 2 a ${max} bots para «${group}». El chat de grupo, su historial y las sesiones de sus miembros se conservan.`,
    deleteDesc: group =>
      `Esto quita «${group}» de los grupos de sus bots y borra el historial compartido del chat de grupo. Los bots y sus chats individuales se conservan.`,
    memberSizeError: max => `Un chat de grupo necesita entre 2 y ${max} bots`,
    manageMembers: 'Gestionar miembros',
    remoteMemberLocked: 'En otra puerta de enlace · permanece en el chat',
    memberNameConflict: 'El nombre o alias de este bot ya se usa en este chat de grupo.',
    memberUnavailable: 'Ya no está disponible. Desmárcalo o espera a que vuelva para guardar.',
    memberEditBusy: 'Termina o detén el trabajo en curso en el chat de grupo antes de editar sus miembros.',
    memberEditFailed: 'No se pudieron guardar los miembros del chat de grupo. Inténtalo de nuevo.',
    saveMembers: 'Guardar miembros',
    deleted: group => `Grupo «${group}» eliminado`,
    globalCount: count => `${count} chat${count === 1 ? '' : 's'} de grupo global${count === 1 ? '' : 'es'}`,
    noBots: 'No hay bots en este chat de grupo',
    noBotsMatch: query => `Ningún bot coincide con «${query}»`,
    createBotFirst: 'Aún no hay bots; crea uno primero.',
    noSeatableBots: 'Ninguno de tus bots puede unirse todavía a un chat de grupo aquí:',
    cannotJoinHere: 'Estos bots no pueden unirse a un chat de grupo aquí:',
    nonePicked: 'Aún no has elegido bots',
    unseatableHere: 'esta pasarela no lo admite en chats de grupo: no se sirve aquí o se está retirando',
    startInComposer: () => 'Los nuevos chats de grupo se inician en el cuadro de mensajes del grupo.',
    memberAdded: (bot, group) => `${bot} añadido a «${group}»`,
    memberRemoved: (bot, group) => `${bot} quitado de «${group}»`,
    newGroup: 'Nuevo grupo…',
    namePlaceholder: 'Nombre del grupo (p. ej., Investigación)',
    created: (group, count) => `«${group}» creado con ${count} bot${count === 1 ? '' : 's'}`,
    memberGroups: groups => `en ${groups}`,
    createAction: 'Crear grupo',
    browserCommentsAdded: (count, group) =>
      `${count} comentario${count === 1 ? '' : 's'} del navegador añadido${count === 1 ? '' : 's'} a ${group}. Revisa el borrador del nuevo hilo antes de enviarlo.`,
    memberCount: count => `${count} bot${count === 1 ? '' : 's'}`,
    allHeldStatus: count => (count === 1 ? 'El bot está en pausa' : `Los ${count} bots están en pausa`),
    availableCount: (available, total) => `${available} de ${total} disponible${available === 1 ? '' : 's'}`,
    disbandDescPrefix: 'Esto quita el grupo ',
    disbandDescSuffix: count =>
      ` de ${count === 1 ? 'su bot' : `sus ${count} bots`} y borra el historial compartido del chat de grupo. ${count === 1 ? 'El bot y sus sesiones' : 'Los bots y sus sesiones'} por grupo se conservan.`,
    pinGroup: 'Fijar arriba',
    unpinGroup: 'Dejar de fijar',
    groupPinned: group => `Grupo «${group}» fijado arriba`,
    groupUnpinned: group => `Grupo «${group}» ya no está fijado`
  }
} satisfies Record<keyof typeof CANONICAL_GROUP_LOCALES, GroupChatMessages>
