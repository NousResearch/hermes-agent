export interface RoomOrchestrationMessages {
  partialDelegationList: string
  delegatedTasks: string
  subagentNumber: string
  delegationCompleted: string
  delegationUnknown: string
  hostOrchestrates: string
  hostOrchestratesHint: string
  roomHost: string
  chooseRoomHost: string
}

export const ROOM_ORCHESTRATION_LOCALES = {
  en: {
    partialDelegationList: 'Some delegated tasks are not shown.',
    delegatedTasks: 'Delegated tasks',
    subagentNumber: 'Subagent {n}',
    delegationCompleted: 'completed',
    delegationUnknown: 'unknown',
    hostOrchestrates: 'Host orchestrates',
    hostOrchestratesHint: 'The host receives unaddressed messages and @everyone. Named mentions go directly to those members. When the host assigns several members, they work in parallel and the host receives their results together.',
    roomHost: 'Host',
    chooseRoomHost: 'Choose a host'
  },
  ja: {
    partialDelegationList: '一部の委任タスクは表示されていません。',
    delegatedTasks: '委任したタスク',
    subagentNumber: 'サブエージェント {n}',
    delegationCompleted: '完了',
    delegationUnknown: '不明',
    hostOrchestrates: 'ホストが進行する',
    hostOrchestratesHint: '宛先のないメッセージと @everyone はホストに届きます。名前をメンションすると、そのメンバーに直接届きます。ホストが複数のメンバーに割り当てた場合、各自が並行して作業し、結果はまとめてホストに届きます。',
    roomHost: 'ホスト',
    chooseRoomHost: 'ホストを選択'
  },
  zh: {
    partialDelegationList: '部分已委派任务未显示。',
    delegatedTasks: '已委派任务',
    subagentNumber: '子代理 {n}',
    delegationCompleted: '已完成',
    delegationUnknown: '未知',
    hostOrchestrates: '由主持人协调',
    hostOrchestratesHint: '未指定对象的消息和 @everyone 会发给主持人。提及某位成员会直接发给该成员。主持人将任务分配给多位成员时，他们会并行工作，结果一起返回给主持人。',
    roomHost: '主持人',
    chooseRoomHost: '选择主持人'
  },
  'zh-hant': {
    partialDelegationList: '部分已委派任務未顯示。',
    delegatedTasks: '已委派任務',
    subagentNumber: '子代理 {n}',
    delegationCompleted: '已完成',
    delegationUnknown: '未知',
    hostOrchestrates: '由主持人協調',
    hostOrchestratesHint: '未指定對象的訊息和 @everyone 會傳給主持人。提及某位成員會直接傳給該成員。主持人將任務分配給多位成員時，他們會並行工作，結果一併回傳給主持人。',
    roomHost: '主持人',
    chooseRoomHost: '選擇主持人'
  },
  ar: {
    partialDelegationList: 'لا تظهر بعض المهام المفوضة.',
    delegatedTasks: 'المهام المفوضة',
    subagentNumber: 'الوكيل الفرعي {n}',
    delegationCompleted: 'مكتمل',
    delegationUnknown: 'غير معروف',
    hostOrchestrates: 'يتولى المضيف التنسيق',
    hostOrchestratesHint: 'يتلقى المضيف الرسائل غير الموجهة ورسائل @everyone. تصل الإشارات بالاسم إلى أصحابها مباشرة. عندما يكلّف المضيف عدة أعضاء، يعملون بالتوازي وتصل نتائجهم إليه معًا.',
    roomHost: 'المضيف',
    chooseRoomHost: 'اختر مضيفًا'
  },
  ru: {
    partialDelegationList: 'Некоторые делегированные задачи не показаны.',
    delegatedTasks: 'Делегированные задачи',
    subagentNumber: 'Субагент {n}',
    delegationCompleted: 'завершено',
    delegationUnknown: 'неизвестно',
    hostOrchestrates: 'Координирует ведущий',
    hostOrchestratesHint: 'Сообщения без адресата и @everyone получает ведущий. Именные упоминания доставляются напрямую. Когда ведущий назначает несколько участников, они работают параллельно, а результаты возвращаются ему вместе.',
    roomHost: 'Ведущий',
    chooseRoomHost: 'Выбрать ведущего'
  },
  fr: {
    partialDelegationList: 'Certaines tâches déléguées ne sont pas affichées.',
    delegatedTasks: 'Tâches déléguées',
    subagentNumber: 'Sous-agent {n}',
    delegationCompleted: 'terminées',
    delegationUnknown: 'inconnu',
    hostOrchestrates: 'Coordination par l’hôte',
    hostOrchestratesHint: 'L’hôte reçoit les messages sans destinataire et les mentions @everyone. Les mentions nominatives vont directement aux membres concernés. Si l’hôte assigne plusieurs membres, ils travaillent en parallèle et leurs résultats lui sont remis ensemble.',
    roomHost: 'Hôte',
    chooseRoomHost: 'Choisir un hôte'
  },
  de: {
    partialDelegationList: 'Einige delegierte Aufgaben werden nicht angezeigt.',
    delegatedTasks: 'Delegierte Aufgaben',
    subagentNumber: 'Subagent {n}',
    delegationCompleted: 'abgeschlossen',
    delegationUnknown: 'unbekannt',
    hostOrchestrates: 'Host koordiniert',
    hostOrchestratesHint: 'Der Host erhält Nachrichten ohne Adressaten und @everyone. Namentliche Erwähnungen erreichen die jeweiligen Mitglieder direkt. Beauftragt der Host mehrere Mitglieder, arbeiten sie parallel und er erhält ihre Ergebnisse zusammen.',
    roomHost: 'Host',
    chooseRoomHost: 'Host auswählen'
  },
  es: {
    partialDelegationList: 'Algunas tareas delegadas no se muestran.',
    delegatedTasks: 'Tareas delegadas',
    subagentNumber: 'Subagente {n}',
    delegationCompleted: 'completadas',
    delegationUnknown: 'desconocido',
    hostOrchestrates: 'El anfitrión coordina',
    hostOrchestratesHint: 'El anfitrión recibe los mensajes sin destinatario y las menciones @everyone. Las menciones por nombre llegan directamente a sus destinatarios. Si el anfitrión asigna trabajo a varios miembros, trabajan en paralelo y sus resultados se le entregan juntos.',
    roomHost: 'Anfitrión',
    chooseRoomHost: 'Elegir anfitrión'
  }
} satisfies Record<string, RoomOrchestrationMessages>
