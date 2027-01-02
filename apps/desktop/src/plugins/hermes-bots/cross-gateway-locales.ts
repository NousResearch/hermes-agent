/** Creating group chats whose bots may run on other computers: every new one is run by a gateway. Every Bot Mode locale. */
export interface CrossGatewayGroupMessages {
  /** Where the group chat will run. This device answers only while it is on. */
  runsOn: (owner: string, local?: boolean) => string
  textOnlyPeers: string
  pickBots: (max: number) => string
  gatewayMembership: string
  checkingPeers: string
  peerCheckFailed: (connection: string, local?: boolean) => string
  peerSignInNeeded: (place: string) => string
  /** The owner's Hermes cannot run group chats at all. */
  ownerUpdateRequired: (place: string) => string
  /** The owner's gateway cannot seat bots from other computers. */
  ownerCannotSeatPeers: (place: string) => string
  /** A selected bot's own computer is not connected to this Desktop. */
  peerRouteMissing: string
  /** A bot's connection now reaches another Hermes installation than the bot came from. */
  peerGatewayChanged: (place: string) => string
  /** A bot's machine is offline: Manage groups cannot change its rooms. */
  groupsOffline: (connection: string, bot: string) => string
  /** A room member's machine is offline: Manage members cannot remove it. */
  memberOffline: (connection: string, bot: string) => string
  /** Save stopped because a member's machine did not take the change. */
  memberSaveFailed: (connection: string, bot: string) => string
  /** Save stopped, and putting back a change already made on a member's machine did not land. */
  memberRollbackFailed: (connection: string, bot: string) => string
  /** Asked before sending while an agent's machine is not certain. */
  seatAsk: (name: string) => string
  seatHint: (name: string, machines: string) => string
  seatChoose: string
  seatSkip: (name: string) => string
  /** Beside that agent in Manage members. */
  seatConfirm: string
}

export const CROSS_GATEWAY_GROUP_LOCALES = {
  en: {
    seatAsk: name => `Which machine is ${name} on?`,
    seatHint: (name, machines) => `Your message is not sent yet. Hermes cannot tell whether this is still the machine ${name} was on. Connected now: ${machines}.`,
    seatChoose: 'Choose machine',
    seatSkip: name => `Send without ${name}`,
    seatConfirm: 'Not certain. Tick it if this is the right machine.',
    runsOn: (owner, local = false) => local
      ? `Runs on this device. It answers only while this computer is on; you can close this window.`
      : `Runs on ${owner}, including when this window is closed.`,
    textOnlyPeers: 'Only text is sent to bots on other computers.',
    pickBots: max => `Pick 2–${max} bots.`,
    gatewayMembership: 'Membership is saved with this group chat on its computer.',
    checkingPeers: 'Checking that every computer in this group chat is ready…',
    peerCheckFailed: (connection, local = false) => `Can’t reach ${local ? 'this device' : connection}. Make sure it is on and Hermes is running there, then retry.`,
    peerSignInNeeded: place => `Not signed in to ${place}. Sign in to it again under Machines in Settings, then retry.`,
    ownerUpdateRequired: place => `Hermes on ${place} is too old to run group chats. Update Hermes there, then retry.`,
    ownerCannotSeatPeers: place => `Hermes on ${place} can’t seat bots from other computers yet. Update Hermes there and run its gateway (hermes gateway run), then retry.`,
    peerRouteMissing: 'A selected bot’s computer isn’t connected. Reconnect it, then retry.',
    peerGatewayChanged: place => `${place} now runs a different Hermes installation than this bot came from. Reconnect it, then retry.`,
    groupsOffline: (connection, bot) => `${connection} is offline — reconnect to change ${bot}’s groups.`,
    memberOffline: (connection, bot) => `${connection} is offline — reconnect to remove ${bot}.`,
    memberSaveFailed: (connection, bot) => `Members not saved: ${connection} did not take the change for ${bot}. Nothing was changed; try again once it is reachable.`,
    memberRollbackFailed: (connection, bot) =>
      `Members not saved, and the change already made for ${bot} on ${connection} could not be undone: ${connection} may still have it. The group chat shows what ${connection} last reported; reconnect it and check the members.`
  },
  ja: {
    seatAsk: name => `${name} はどのマシンにいますか？`,
    seatHint: (name, machines) => `メッセージはまだ送信されていません。${name} がこれまでいたマシンと同じかどうか、Hermes には判断できません。現在接続中：${machines}。`,
    seatChoose: 'マシンを選択',
    seatSkip: name => `${name} なしで送信`,
    seatConfirm: '確認できていません。このマシンで正しければ選択してください。',
    runsOn: (owner, local = false) => local
      ? `このデバイスで動作します。応答するのはこのコンピューターの電源が入っている間だけです。このウィンドウは閉じてもかまいません。`
      : `このウィンドウを閉じていても ${owner} で動作します。`,
    textOnlyPeers: 'ほかのコンピューターのボットにはテキストのみが送信されます。',
    pickBots: max => `2〜${max} 個のボットを選択してください。`,
    gatewayMembership: 'メンバー情報は、このグループチャットを実行するコンピューターに保存されます。',
    checkingPeers: 'このグループチャットのすべてのコンピューターの準備ができているか確認しています…',
    peerCheckFailed: (connection, local = false) => `${local ? 'このデバイス' : connection} に接続できません。電源が入っていて Hermes が動作していることを確認してから、再試行してください。`,
    peerSignInNeeded: place => `${place} にサインインしていません。設定の「マシン」でもう一度サインインしてから、再試行してください。`,
    ownerUpdateRequired: place => `${place} の Hermes が古いため、グループチャットを実行できません。そこで Hermes を更新してから、再試行してください。`,
    ownerCannotSeatPeers: place => `${place} の Hermes は、まだほかのコンピューターのボットを参加させられません。そこで Hermes を更新し、ゲートウェイ（hermes gateway run）を実行してから、再試行してください。`,
    peerRouteMissing: '選択したボットのコンピューターが接続されていません。再接続してから、再試行してください。',
    peerGatewayChanged: place => `${place} は、このボットとは別の Hermes インストールで動作しています。再接続してから、再試行してください。`,
    groupsOffline: (connection, bot) => `${connection} はオフラインです。${bot} のグループを変更するには再接続してください。`,
    memberOffline: (connection, bot) => `${connection} はオフラインです。${bot} を外すには再接続してください。`,
    memberSaveFailed: (connection, bot) => `メンバーを保存できませんでした: ${connection} が ${bot} の変更を受け付けませんでした。何も変更されていません。接続できるようになってから再試行してください。`,
    memberRollbackFailed: (connection, bot) =>
      `メンバーを保存できませんでした。${connection} 上の ${bot} にすでに加えた変更を元に戻せませんでした。${connection} には変更が残っている可能性があります。グループチャットには ${connection} が最後に報告した状態を表示しています。再接続してメンバーを確認してください。`
  },
  zh: {
    seatAsk: name => `${name} 在哪台机器上？`,
    seatHint: (name, machines) => `消息尚未发送。Hermes 无法确定这是否仍是 ${name} 之前所在的机器。当前已连接：${machines}。`,
    seatChoose: '选择机器',
    seatSkip: name => `不发给 ${name}，直接发送`,
    seatConfirm: '尚未确认。如果就是这台机器，请勾选。',
    runsOn: (owner, local = false) => local
      ? `在此设备上运行。只有这台电脑开机时才会回复；你可以关闭此窗口。`
      : `在 ${owner} 上运行，即使此窗口已关闭。`,
    textOnlyPeers: '其他电脑上的机器人仅接收文本。',
    pickBots: max => `选择 2–${max} 个机器人。`,
    gatewayMembership: '成员关系随此群聊保存在运行它的电脑上。',
    checkingPeers: '正在检查此群聊中的每台电脑是否已就绪…',
    peerCheckFailed: (connection, local = false) => `无法连接到 ${local ? '此设备' : connection}。请确认它已开机且 Hermes 正在运行，然后重试。`,
    peerSignInNeeded: place => `尚未登录 ${place}。请在设置的“机器”中重新登录，然后重试。`,
    ownerUpdateRequired: place => `${place} 上的 Hermes 版本太旧，无法运行群聊。请在那里更新 Hermes，然后重试。`,
    ownerCannotSeatPeers: place => `${place} 上的 Hermes 暂时无法让其他电脑上的机器人加入。请在那里更新 Hermes 并运行其网关（hermes gateway run），然后重试。`,
    peerRouteMissing: '所选机器人的电脑未连接。请重新连接，然后重试。',
    peerGatewayChanged: place => `${place} 现在运行的 Hermes 安装与此机器人来源的不同。请重新连接，然后重试。`,
    groupsOffline: (connection, bot) => `${connection} 已离线——重新连接后才能更改 ${bot} 的群组。`,
    memberOffline: (connection, bot) => `${connection} 已离线——重新连接后才能移除 ${bot}。`,
    memberSaveFailed: (connection, bot) => `成员未保存：${connection} 未接受 ${bot} 的更改。未做任何更改；请在可连接后重试。`,
    memberRollbackFailed: (connection, bot) =>
      `成员未保存，且已对 ${connection} 上的 ${bot} 做出的更改无法撤销：${connection} 可能仍保留该更改。群聊显示的是 ${connection} 最后报告的状态；请重新连接并检查成员。`
  },
  'zh-hant': {
    seatAsk: name => `${name} 在哪台機器上？`,
    seatHint: (name, machines) => `訊息尚未傳送。Hermes 無法確定這是否仍是 ${name} 之前所在的機器。目前已連線：${machines}。`,
    seatChoose: '選擇機器',
    seatSkip: name => `不傳給 ${name}，直接傳送`,
    seatConfirm: '尚未確認。如果就是這台機器，請勾選。',
    runsOn: (owner, local = false) => local
      ? `在此裝置上執行。只有這台電腦開機時才會回覆；你可以關閉此視窗。`
      : `在 ${owner} 上執行，即使此視窗已關閉。`,
    textOnlyPeers: '其他電腦上的機器人僅接收文字。',
    pickBots: max => `選擇 2–${max} 個機器人。`,
    gatewayMembership: '成員關係隨此群組聊天儲存在執行它的電腦上。',
    checkingPeers: '正在檢查此群組聊天中的每台電腦是否已就緒…',
    peerCheckFailed: (connection, local = false) => `無法連線至 ${local ? '此裝置' : connection}。請確認它已開機且 Hermes 正在執行，然後再試一次。`,
    peerSignInNeeded: place => `尚未登入 ${place}。請在設定的「機器」中重新登入，然後再試一次。`,
    ownerUpdateRequired: place => `${place} 上的 Hermes 版本太舊，無法執行群組聊天。請在那裡更新 Hermes，然後再試一次。`,
    ownerCannotSeatPeers: place => `${place} 上的 Hermes 暫時無法讓其他電腦上的機器人加入。請在那裡更新 Hermes 並執行其閘道（hermes gateway run），然後再試一次。`,
    peerRouteMissing: '所選機器人的電腦未連線。請重新連線，然後再試一次。',
    peerGatewayChanged: place => `${place} 現在執行的 Hermes 安裝與此機器人來源的不同。請重新連線，然後再試一次。`,
    groupsOffline: (connection, bot) => `${connection} 已離線——重新連線後才能變更 ${bot} 的群組。`,
    memberOffline: (connection, bot) => `${connection} 已離線——重新連線後才能移除 ${bot}。`,
    memberSaveFailed: (connection, bot) => `成員未儲存：${connection} 未接受 ${bot} 的變更。未做任何變更；請在可連線後重試。`,
    memberRollbackFailed: (connection, bot) =>
      `成員未儲存，且已對 ${connection} 上的 ${bot} 做出的變更無法復原：${connection} 可能仍保留該變更。群組聊天顯示的是 ${connection} 最後回報的狀態；請重新連線並檢查成員。`
  },
  ar: {
    seatAsk: name => `على أي جهاز يوجد ${name}؟`,
    seatHint: (name, machines) => `لم تُرسل رسالتك بعد. لا يستطيع Hermes معرفة ما إذا كان هذا لا يزال الجهاز الذي كان عليه ${name}. المتصل الآن: ${machines}.`,
    seatChoose: 'اختيار الجهاز',
    seatSkip: name => `الإرسال دون ${name}`,
    seatConfirm: 'غير مؤكد. حدّده إذا كان هذا هو الجهاز الصحيح.',
    runsOn: (owner, local = false) => local
      ? `تعمل على هذا الجهاز. لا تصل الردود إلا أثناء تشغيل هذا الكمبيوتر، ويمكنك إغلاق هذه النافذة.`
      : `تعمل على ${owner} حتى عند إغلاق هذه النافذة.`,
    textOnlyPeers: 'لا يُرسل إلى الروبوتات على الأجهزة الأخرى سوى النص.',
    pickBots: max => `اختر من 2 إلى ${max} بوتات.`,
    gatewayMembership: 'تُحفظ العضوية مع محادثة المجموعة هذه على الجهاز الذي يشغّلها.',
    checkingPeers: 'جارٍ التحقق من جاهزية كل جهاز في محادثة المجموعة هذه…',
    peerCheckFailed: (connection, local = false) => `تعذّر الوصول إلى ${local ? 'هذا الجهاز' : connection}. تأكد من أنه قيد التشغيل وأن Hermes يعمل هناك، ثم أعد المحاولة.`,
    peerSignInNeeded: place => `لم يتم تسجيل الدخول إلى ${place}. سجّل الدخول إليه مجددًا من «الأجهزة» في الإعدادات، ثم أعد المحاولة.`,
    ownerUpdateRequired: place => `إصدار Hermes على ${place} قديم جدًا لتشغيل محادثات المجموعة. حدّث Hermes هناك، ثم أعد المحاولة.`,
    ownerCannotSeatPeers: place => `لا يستطيع Hermes على ${place} بعدُ ضمّ روبوتات من أجهزة أخرى. حدّث Hermes هناك وشغّل بوابته (hermes gateway run)، ثم أعد المحاولة.`,
    peerRouteMissing: 'جهاز أحد الروبوتات المحددة غير متصل. أعد الاتصال به، ثم أعد المحاولة.',
    peerGatewayChanged: place => `يعمل ${place} الآن بتثبيت Hermes مختلف عن الذي جاء منه هذا الروبوت. أعد الاتصال به، ثم أعد المحاولة.`,
    groupsOffline: (connection, bot) => `${connection} غير متصل — أعد الاتصال لتغيير مجموعات ${bot}.`,
    memberOffline: (connection, bot) => `${connection} غير متصل — أعد الاتصال لإزالة ${bot}.`,
    memberSaveFailed: (connection, bot) => `لم تُحفظ قائمة الأعضاء: لم يقبل ${connection} التغيير الخاص بـ ${bot}. لم يتغيّر شيء؛ أعد المحاولة عندما يصبح متاحًا.`,
    memberRollbackFailed: (connection, bot) =>
      `لم تُحفظ قائمة الأعضاء، وتعذّر التراجع عن التغيير الذي أُجري بالفعل لـ ${bot} على ${connection}: قد يظل التغيير موجودًا على ${connection}. تعرض محادثة المجموعة آخر ما أبلغ عنه ${connection}؛ أعد الاتصال به وتحقق من الأعضاء.`
  },
  ru: {
    seatAsk: name => `На каком компьютере находится ${name}?`,
    seatHint: (name, machines) => `Сообщение ещё не отправлено. Hermes не может определить, тот ли это компьютер, на котором раньше работал ${name}. Сейчас подключены: ${machines}.`,
    seatChoose: 'Выбрать компьютер',
    seatSkip: name => `Отправить без ${name}`,
    seatConfirm: 'Не подтверждено. Отметьте, если это нужный компьютер.',
    runsOn: (owner, local = false) => local
      ? `Работает на этом устройстве. Ответы приходят, только пока этот компьютер включён; это окно можно закрыть.`
      : `Работает на ${owner}, даже когда это окно закрыто.`,
    textOnlyPeers: 'Ботам на других компьютерах отправляется только текст.',
    pickBots: max => `Выберите от 2 до ${max} ботов.`,
    gatewayMembership: 'Участники сохраняются вместе с групповым чатом на компьютере, где он работает.',
    checkingPeers: 'Проверяем, готов ли каждый компьютер этого группового чата…',
    peerCheckFailed: (connection, local = false) => `Не удалось найти в сети ${local ? 'это устройство' : connection}. Убедитесь, что компьютер включён и на нём запущен Hermes, и повторите.`,
    peerSignInNeeded: place => `Вход на ${place} не выполнен. Войдите снова в разделе «Компьютеры» в настройках и повторите.`,
    ownerUpdateRequired: place => `Hermes на ${place} слишком старый для групповых чатов. Обновите там Hermes и повторите.`,
    ownerCannotSeatPeers: place => `Hermes на ${place} пока не может принимать ботов с других компьютеров. Обновите там Hermes, запустите его шлюз (hermes gateway run) и повторите.`,
    peerRouteMissing: 'Компьютер одного из выбранных ботов не подключён. Переподключите его и повторите.',
    peerGatewayChanged: place => `На ${place} теперь работает другая установка Hermes, не та, из которой этот бот. Переподключите его и повторите.`,
    groupsOffline: (connection, bot) => `${connection} не в сети — переподключитесь, чтобы изменить группы ${bot}.`,
    memberOffline: (connection, bot) => `${connection} не в сети — переподключитесь, чтобы убрать ${bot}.`,
    memberSaveFailed: (connection, bot) => `Участники не сохранены: ${connection} не принял изменение для ${bot}. Ничего не изменено; повторите, когда он станет доступен.`,
    memberRollbackFailed: (connection, bot) =>
      `Участники не сохранены, и уже внесённое изменение для ${bot} на ${connection} не удалось отменить: на ${connection} оно может остаться. Групповой чат показывает последнее, что сообщил ${connection}; переподключитесь и проверьте участников.`
  },
  fr: {
    seatAsk: name => `Sur quelle machine se trouve ${name} ?`,
    seatHint: (name, machines) => `Votre message n’est pas encore envoyé. Hermes ne peut pas savoir si c’est toujours la machine où se trouvait ${name}. Connectées en ce moment : ${machines}.`,
    seatChoose: 'Choisir la machine',
    seatSkip: name => `Envoyer sans ${name}`,
    seatConfirm: 'Non confirmé. Cochez si c’est la bonne machine.',
    runsOn: (owner, local = false) => local
      ? `Fonctionne sur cet appareil. Les réponses n’arrivent que lorsque cet ordinateur est allumé ; vous pouvez fermer cette fenêtre.`
      : `Fonctionne sur ${owner}, même lorsque cette fenêtre est fermée.`,
    textOnlyPeers: 'Seul le texte est envoyé aux bots des autres ordinateurs.',
    pickBots: max => `Choisissez de 2 à ${max} bots.`,
    gatewayMembership: 'Les membres sont enregistrés avec cette discussion de groupe sur son ordinateur.',
    checkingPeers: 'Vérification que chaque ordinateur de cette discussion de groupe est prêt…',
    peerCheckFailed: (connection, local = false) => `Impossible de joindre ${local ? 'cet appareil' : connection}. Vérifiez qu’il est allumé et que Hermes y fonctionne, puis réessayez.`,
    peerSignInNeeded: place => `Session non ouverte sur ${place}. Reconnectez-vous sous Machines dans les réglages, puis réessayez.`,
    ownerUpdateRequired: place => `Hermes sur ${place} est trop ancien pour les discussions de groupe. Mettez-y Hermes à jour, puis réessayez.`,
    ownerCannotSeatPeers: place => `Hermes sur ${place} ne peut pas encore accueillir de bots d’autres ordinateurs. Mettez-y Hermes à jour et lancez sa passerelle (hermes gateway run), puis réessayez.`,
    peerRouteMissing: 'L’ordinateur d’un bot sélectionné n’est pas connecté. Reconnectez-le, puis réessayez.',
    peerGatewayChanged: place => `${place} exécute maintenant une autre installation de Hermes que celle de ce bot. Reconnectez-le, puis réessayez.`,
    groupsOffline: (connection, bot) => `${connection} est hors ligne — reconnectez-le pour modifier les groupes de ${bot}.`,
    memberOffline: (connection, bot) => `${connection} est hors ligne — reconnectez-le pour retirer ${bot}.`,
    memberSaveFailed: (connection, bot) => `Membres non enregistrés : ${connection} n’a pas pris la modification pour ${bot}. Rien n’a changé ; réessayez quand il sera joignable.`,
    memberRollbackFailed: (connection, bot) =>
      `Membres non enregistrés, et la modification déjà faite pour ${bot} sur ${connection} n’a pas pu être annulée : ${connection} l’a peut-être encore. La discussion de groupe affiche le dernier état signalé par ${connection} ; reconnectez-le et vérifiez les membres.`
  },
  de: {
    seatAsk: name => `Auf welchem Computer ist ${name}?`,
    seatHint: (name, machines) => `Deine Nachricht ist noch nicht gesendet. Hermes kann nicht erkennen, ob das noch der Computer ist, auf dem ${name} war. Jetzt verbunden: ${machines}.`,
    seatChoose: 'Computer wählen',
    seatSkip: name => `Ohne ${name} senden`,
    seatConfirm: 'Nicht sicher. Ankreuzen, wenn das der richtige Computer ist.',
    runsOn: (owner, local = false) => local
      ? `Läuft auf diesem Gerät. Antworten kommen nur, solange dieser Computer eingeschaltet ist; dieses Fenster können Sie schließen.`
      : `Läuft auf ${owner}, auch wenn dieses Fenster geschlossen ist.`,
    textOnlyPeers: 'An Bots auf anderen Computern wird nur Text gesendet.',
    pickBots: max => `Wählen Sie 2–${max} Bots.`,
    gatewayMembership: 'Die Mitglieder werden mit diesem Gruppenchat auf seinem Computer gespeichert.',
    checkingPeers: 'Es wird geprüft, ob jeder Computer dieses Gruppenchats bereit ist…',
    peerCheckFailed: (connection, local = false) => `${local ? 'Dieses Gerät' : connection} ist nicht erreichbar. Prüfen Sie, ob es eingeschaltet ist und Hermes dort läuft, und versuchen Sie es erneut.`,
    peerSignInNeeded: place => `Nicht bei ${place} angemeldet. Melden Sie sich in den Einstellungen unter „Rechner“ erneut an und versuchen Sie es noch einmal.`,
    ownerUpdateRequired: place => `Hermes auf ${place} ist zu alt für Gruppenchats. Aktualisieren Sie Hermes dort und versuchen Sie es erneut.`,
    ownerCannotSeatPeers: place => `Hermes auf ${place} kann noch keine Bots anderer Computer aufnehmen. Aktualisieren Sie Hermes dort, starten Sie sein Gateway (hermes gateway run) und versuchen Sie es erneut.`,
    peerRouteMissing: 'Der Computer eines ausgewählten Bots ist nicht verbunden. Verbinden Sie ihn neu und versuchen Sie es erneut.',
    peerGatewayChanged: place => `Auf ${place} läuft jetzt eine andere Hermes-Installation als die, von der dieser Bot stammt. Verbinden Sie ihn neu und versuchen Sie es erneut.`,
    groupsOffline: (connection, bot) => `${connection} ist offline – verbinde es neu, um die Gruppen von ${bot} zu ändern.`,
    memberOffline: (connection, bot) => `${connection} ist offline – verbinde es neu, um ${bot} zu entfernen.`,
    memberSaveFailed: (connection, bot) => `Mitglieder nicht gespeichert: ${connection} hat die Änderung für ${bot} nicht übernommen. Nichts wurde geändert; versuche es erneut, sobald es erreichbar ist.`,
    memberRollbackFailed: (connection, bot) =>
      `Mitglieder nicht gespeichert, und die bereits vorgenommene Änderung für ${bot} auf ${connection} ließ sich nicht rückgängig machen: ${connection} hat sie möglicherweise noch. Der Gruppenchat zeigt den zuletzt von ${connection} gemeldeten Stand; verbinde es neu und prüfe die Mitglieder.`
  },
  es: {
    seatAsk: name => `¿En qué equipo está ${name}?`,
    seatHint: (name, machines) => `Tu mensaje aún no se ha enviado. Hermes no puede saber si este sigue siendo el equipo en el que estaba ${name}. Conectados ahora: ${machines}.`,
    seatChoose: 'Elegir equipo',
    seatSkip: name => `Enviar sin ${name}`,
    seatConfirm: 'Sin confirmar. Márcalo si es el equipo correcto.',
    runsOn: (owner, local = false) => local
      ? `Funciona en este dispositivo. Solo responde mientras este equipo está encendido; puedes cerrar esta ventana.`
      : `Funciona en ${owner}, incluso cuando esta ventana está cerrada.`,
    textOnlyPeers: 'A los bots de otros equipos solo se les envía texto.',
    pickBots: max => `Elige de 2 a ${max} bots.`,
    gatewayMembership: 'Los miembros se guardan con este chat de grupo en el equipo que lo ejecuta.',
    checkingPeers: 'Comprobando que cada equipo de este chat de grupo está listo…',
    peerCheckFailed: (connection, local = false) => `No se puede conectar con ${local ? 'este dispositivo' : connection}. Comprueba que esté encendido y que Hermes funcione allí, y vuelve a intentarlo.`,
    peerSignInNeeded: place => `No hay sesión iniciada en ${place}. Vuelve a iniciarla en Máquinas, dentro de Ajustes, y reintenta.`,
    ownerUpdateRequired: place => `Hermes en ${place} es demasiado antiguo para los chats de grupo. Actualiza Hermes allí y vuelve a intentarlo.`,
    ownerCannotSeatPeers: place => `Hermes en ${place} todavía no puede incorporar bots de otros equipos. Actualiza Hermes allí, ejecuta su pasarela (hermes gateway run) y vuelve a intentarlo.`,
    peerRouteMissing: 'El equipo de un bot seleccionado no está conectado. Vuelve a conectarlo y vuelve a intentarlo.',
    peerGatewayChanged: place => `${place} ejecuta ahora otra instalación de Hermes distinta de la de este bot. Vuelve a conectarlo y vuelve a intentarlo.`,
    groupsOffline: (connection, bot) => `${connection} está sin conexión: vuelve a conectarlo para cambiar los grupos de ${bot}.`,
    memberOffline: (connection, bot) => `${connection} está sin conexión: vuelve a conectarlo para quitar a ${bot}.`,
    memberSaveFailed: (connection, bot) => `Miembros no guardados: ${connection} no aceptó el cambio de ${bot}. No se cambió nada; inténtalo de nuevo cuando esté disponible.`,
    memberRollbackFailed: (connection, bot) =>
      `Miembros no guardados, y el cambio ya hecho para ${bot} en ${connection} no se pudo deshacer: puede que ${connection} todavía lo tenga. El chat de grupo muestra lo último que informó ${connection}; vuelve a conectarlo y revisa los miembros.`
  },
  it: {
    seatAsk: name => `Su quale macchina si trova ${name}?`,
    seatHint: (name, machines) =>
      `Il messaggio non è ancora stato inviato. Hermes non riesce a capire se questa è ancora la macchina su cui si trovava ${name}. Connesse ora: ${machines}.`,
    seatChoose: 'Scegli la macchina',
    seatSkip: name => `Invia senza ${name}`,
    seatConfirm: 'Non è certo. Spunta la casella se la macchina è quella giusta.',
    runsOn: (owner, local = false) => local
      ? `Funziona su questo dispositivo. Risponde solo finché questo computer è acceso; puoi chiudere questa finestra.`
      : `Funziona su ${owner}, anche quando questa finestra è chiusa.`,
    textOnlyPeers: 'Ai bot sugli altri computer viene inviato solo testo.',
    pickBots: max => `Scegli da 2 a ${max} bot.`,
    gatewayMembership: 'I membri vengono salvati insieme a questa chat di gruppo sul computer che la gestisce.',
    checkingPeers: 'Verifica che ogni computer di questa chat di gruppo sia pronto…',
    peerCheckFailed: (connection, local = false) =>
      `Impossibile raggiungere ${local ? 'questo dispositivo' : connection}. Verifica che sia acceso e che Hermes sia in esecuzione lì, poi riprova.`,
    peerSignInNeeded: place => `Accesso a ${place} non effettuato. Accedi di nuovo da Macchine nelle Impostazioni, poi riprova.`,
    ownerUpdateRequired: place =>
      `Hermes su ${place} è troppo vecchio per eseguire le chat di gruppo. Aggiorna Hermes lì, poi riprova.`,
    ownerCannotSeatPeers: place =>
      `Hermes su ${place} non può ancora ospitare bot da altri computer. Aggiorna Hermes lì ed esegui il suo gateway (hermes gateway run), poi riprova.`,
    peerRouteMissing: 'Il computer di un bot selezionato non è connesso. Riconnettilo, poi riprova.',
    peerGatewayChanged: place =>
      `${place} esegue ora un’installazione di Hermes diversa da quella da cui proviene questo bot. Riconnettilo, poi riprova.`,
    groupsOffline: (connection, bot) => `${connection} è offline — riconnettiti per modificare i gruppi di ${bot}.`,
    memberOffline: (connection, bot) => `${connection} è offline — riconnettiti per rimuovere ${bot}.`,
    memberSaveFailed: (connection, bot) =>
      `Membri non salvati: ${connection} non ha accettato la modifica per ${bot}. Nulla è stato cambiato; riprova quando è di nuovo raggiungibile.`,
    memberRollbackFailed: (connection, bot) =>
      `Membri non salvati, e la modifica già apportata a ${bot} su ${connection} non ha potuto essere annullata: ${connection} potrebbe averla ancora. La chat di gruppo mostra ciò che ${connection} ha riportato per ultimo; riconnettila e controlla i membri.`
  }

} satisfies Record<string, CrossGatewayGroupMessages>
