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
}

export const CROSS_GATEWAY_GROUP_LOCALES = {
  en: {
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
  ko: {
    runsOn: (owner, local = false) => local
      ? `이 기기에서 실행됩니다. 이 컴퓨터가 켜져 있는 동안에만 응답하며, 이 창은 닫아도 됩니다.`
      : `이 창을 닫아도 ${owner}에서 계속 실행됩니다.`,
    textOnlyPeers: '다른 컴퓨터의 봇에는 텍스트만 전달됩니다.',
    pickBots: max => `봇을 2~${max}개 선택하세요.`,
    gatewayMembership: '멤버 구성은 이 그룹 채팅을 실행하는 컴퓨터에 그룹 채팅과 함께 저장됩니다.',
    checkingPeers: '이 그룹 채팅의 모든 컴퓨터가 준비되었는지 확인하는 중…',
    peerCheckFailed: (connection, local = false) => `${local ? '이 기기' : connection}에 연결할 수 없습니다. 전원이 켜져 있고 Hermes가 실행 중인지 확인한 뒤 재시도하세요.`,
    peerSignInNeeded: place => `${place}에 로그인되어 있지 않습니다. 설정 → 기기에서 다시 로그인한 뒤 재시도하세요.`,
    ownerUpdateRequired: place => `${place}의 Hermes가 너무 오래되어 그룹 채팅을 실행할 수 없습니다. 해당 컴퓨터에서 Hermes를 업데이트한 뒤 재시도하세요.`,
    ownerCannotSeatPeers: place => `${place}의 Hermes는 아직 다른 컴퓨터의 봇을 참여시킬 수 없습니다. 해당 컴퓨터에서 Hermes를 업데이트하고 게이트웨이(hermes gateway run)를 실행한 뒤 재시도하세요.`,
    peerRouteMissing: '선택한 봇의 컴퓨터가 연결되어 있지 않습니다. 다시 연결한 뒤 재시도하세요.',
    peerGatewayChanged: place => `${place}에서는 이제 이 봇이 있던 곳과 다른 Hermes 설치본이 실행 중입니다. 다시 연결한 뒤 재시도하세요.`,
    groupsOffline: (connection, bot) => `${connection} 연결이 끊겨 있습니다 — ${bot} 봇의 그룹을 바꾸려면 다시 연결하세요.`,
    memberOffline: (connection, bot) => `${connection} 연결이 끊겨 있습니다 — ${bot} 봇을 제거하려면 다시 연결하세요.`,
    memberSaveFailed: (connection, bot) => `멤버를 저장하지 못했습니다: ${connection}에서 ${bot} 봇의 변경을 받아들이지 않았습니다. 아무것도 바뀌지 않았으니 연결할 수 있게 되면 재시도하세요.`,
    memberRollbackFailed: (connection, bot) =>
      `멤버를 저장하지 못했고, ${connection}에서 ${bot} 봇에 이미 적용된 변경도 되돌리지 못했습니다. ${connection}에 변경 내용이 남아 있을 수 있습니다. 그룹 채팅에는 ${connection}에서 마지막으로 보고한 상태가 표시됩니다. 다시 연결한 뒤 멤버를 확인하세요.`
  }
} satisfies Record<string, CrossGatewayGroupMessages>
