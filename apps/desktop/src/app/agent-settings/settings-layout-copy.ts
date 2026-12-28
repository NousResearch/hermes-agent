import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

type Row = readonly [title: string, description: string]

/** Agent › Settings page layout copy (Figma 895:*): card group names, the one-line summary under
 *  each Advanced disclosure, and the titles/descriptions of the primary rows drawn on each page. */
export interface AgentSettingsLayoutCopy {
  groups: { responses: string; memory: string; longChats: string; project: string; execution: string }
  summaries: Record<
    'model' | 'chat' | 'memory' | 'workspace' | 'limits' | 'safety' | 'browser' | 'providers' | 'tools',
    string
  >
  rows: Record<string, Row>
}

const COPY: Record<BundledLocale, AgentSettingsLayoutCopy> = {
  en: {
    groups: {
      responses: 'Responses',
      memory: 'Memory',
      longChats: 'Long chats',
      project: 'Project',
      execution: 'Execution'
    },
    summaries: {
      model: 'Subagents and multi-model setups',
      chat: 'Additional chat options',
      memory: 'Budgets and compression tuning',
      workspace: 'Repository discovery, shell environment and file limits',
      limits: 'Retries, timeouts and output limits',
      safety: 'Approval timeouts, reload confirmation and private URLs',
      browser: 'Private network access and local URL routing',
      providers: 'Custom endpoints and environment variables',
      tools: 'Toolsets and tool-use enforcement'
    },
    rows: {
      'display.personality': ['Personality', 'The default style for new chats. You can still steer tone in any chat.'],
      'display.show_reasoning': ['Show reasoning', 'How the model’s thinking appears, when it shares it.'],
      'memory.memory_enabled': ['Persistent memory', 'Save durable memories that help future chats.'],
      'memory.user_profile_enabled': ['User profile', 'Keep a compact profile of your preferences.'],
      'memory.provider': ['Memory provider', 'Where memories are stored.'],
      'context.engine': ['Context engine', 'What keeps long chats within the model’s context.'],
      'compression.enabled': ['Auto-compression', 'Summarize older context when a chat gets long.'],
      'stt.enabled': ['Speech to text', 'Turn your voice messages into text.'],
      'stt.provider': ['Speech-to-text provider', 'Transcribes what you say.'],
      'voice.auto_tts': ['Read responses aloud', 'Speak this agent’s replies automatically.'],
      'tts.provider': ['Text-to-speech provider', 'Turns replies into speech.'],
      'terminal.cwd': ['Working directory', 'Default folder for this agent’s tool and terminal work.'],
      'code_execution.mode': ['Code execution mode', 'How strictly code stays inside the current project.'],
      'terminal.backend': ['Execution backend', 'Where terminal commands run.'],
      'agent.max_turns': ['Max agent steps', 'Most tool-calling turns before a run stops.'],
      vault: ['Passwords & logins', 'Credentials the browser agent can use.']
    }
  },
  fr: {
    groups: {
      responses: 'Réponses',
      memory: 'Mémoire',
      longChats: 'Longues discussions',
      project: 'Projet',
      execution: 'Exécution'
    },
    summaries: {
      model: 'Sous-agents et configurations multi-modèles',
      chat: 'Options de discussion supplémentaires',
      memory: 'Budgets et réglage de la compression',
      workspace: 'Découverte des dépôts, environnement du shell et limites de fichiers',
      limits: 'Nouvelles tentatives, délais et limites de sortie',
      safety: 'Délais d’approbation, confirmation de rechargement et URL privées',
      browser: 'Accès au réseau privé et routage des URL locales',
      providers: 'Points de terminaison personnalisés et variables d’environnement',
      tools: 'Toolsets et application de l’usage des outils'
    },
    rows: {
      'display.personality': [
        'Personnalité',
        'Le style par défaut des nouvelles discussions. Vous pouvez toujours ajuster le ton.'
      ],
      'display.show_reasoning': [
        'Afficher le raisonnement',
        'Comment la réflexion du modèle s’affiche quand il la partage.'
      ],
      'memory.memory_enabled': [
        'Mémoire persistante',
        'Enregistre des souvenirs durables utiles aux prochaines discussions.'
      ],
      'memory.user_profile_enabled': ['Profil utilisateur', 'Garde un profil compact de vos préférences.'],
      'memory.provider': ['Fournisseur de mémoire', 'Où les souvenirs sont stockés.'],
      'context.engine': ['Moteur de contexte', 'Ce qui garde les longues discussions dans le contexte du modèle.'],
      'compression.enabled': ['Compression automatique', 'Résume l’ancien contexte quand une discussion s’allonge.'],
      'stt.enabled': ['Reconnaissance vocale', 'Transforme vos messages vocaux en texte.'],
      'stt.provider': ['Fournisseur de reconnaissance vocale', 'Transcrit ce que vous dites.'],
      'voice.auto_tts': ['Lire les réponses à voix haute', 'Lit automatiquement les réponses de cet agent.'],
      'tts.provider': ['Fournisseur de synthèse vocale', 'Transforme les réponses en voix.'],
      'terminal.cwd': ['Dossier de travail', 'Dossier par défaut pour les outils et le terminal de cet agent.'],
      'code_execution.mode': ['Mode d’exécution du code', 'À quel point le code reste dans le projet actuel.'],
      'terminal.backend': ['Environnement d’exécution', 'Où les commandes du terminal s’exécutent.'],
      'agent.max_turns': ['Étapes maximales', 'Nombre maximal de tours d’outils avant l’arrêt d’une exécution.'],
      vault: ['Mots de passe et identifiants', 'Les identifiants que l’agent de navigation peut utiliser.']
    }
  },
  de: {
    groups: {
      responses: 'Antworten',
      memory: 'Gedächtnis',
      longChats: 'Lange Chats',
      project: 'Projekt',
      execution: 'Ausführung'
    },
    summaries: {
      model: 'Subagenten und Multi-Modell-Setups',
      chat: 'Weitere Chat-Optionen',
      memory: 'Budgets und Komprimierung',
      workspace: 'Repository-Suche, Shell-Umgebung und Dateilimits',
      limits: 'Wiederholungen, Zeitlimits und Ausgabegrenzen',
      safety: 'Zeitlimits für Freigaben, Neuladebestätigung und private URLs',
      browser: 'Zugriff aufs private Netzwerk und lokales URL-Routing',
      providers: 'Eigene Endpunkte und Umgebungsvariablen',
      tools: 'Toolsets und Durchsetzung der Tool-Nutzung'
    },
    rows: {
      'display.personality': [
        'Persönlichkeit',
        'Der Standardstil neuer Chats. Den Ton kannst du in jedem Chat anpassen.'
      ],
      'display.show_reasoning': ['Denken anzeigen', 'Wie das Denken des Modells erscheint, wenn es es teilt.'],
      'memory.memory_enabled': ['Dauerhaftes Gedächtnis', 'Speichert Erinnerungen, die künftigen Chats helfen.'],
      'memory.user_profile_enabled': ['Benutzerprofil', 'Hält ein kompaktes Profil deiner Vorlieben.'],
      'memory.provider': ['Gedächtnisanbieter', 'Wo Erinnerungen gespeichert werden.'],
      'context.engine': ['Kontext-Engine', 'Hält lange Chats im Kontext des Modells.'],
      'compression.enabled': ['Automatische Komprimierung', 'Fasst älteren Kontext zusammen, wenn ein Chat lang wird.'],
      'stt.enabled': ['Sprache zu Text', 'Wandelt deine Sprachnachrichten in Text um.'],
      'stt.provider': ['Spracherkennungsanbieter', 'Transkribiert, was du sagst.'],
      'voice.auto_tts': ['Antworten vorlesen', 'Liest die Antworten dieses Agenten automatisch vor.'],
      'tts.provider': ['Sprachausgabeanbieter', 'Wandelt Antworten in Sprache um.'],
      'terminal.cwd': ['Arbeitsverzeichnis', 'Standardordner für die Tool- und Terminalarbeit dieses Agenten.'],
      'code_execution.mode': ['Codeausführungsmodus', 'Wie streng Code im aktuellen Projekt bleibt.'],
      'terminal.backend': ['Ausführungsumgebung', 'Wo Terminalbefehle laufen.'],
      'agent.max_turns': ['Maximale Agentenschritte', 'Höchstzahl an Tool-Runden, bevor ein Lauf stoppt.'],
      vault: ['Passwörter & Anmeldungen', 'Zugangsdaten, die der Browser-Agent verwenden kann.']
    }
  },
  es: {
    groups: {
      responses: 'Respuestas',
      memory: 'Memoria',
      longChats: 'Chats largos',
      project: 'Proyecto',
      execution: 'Ejecución'
    },
    summaries: {
      model: 'Subagentes y configuraciones multimodelo',
      chat: 'Opciones adicionales de chat',
      memory: 'Presupuestos y ajuste de la compresión',
      workspace: 'Descubrimiento de repositorios, entorno del shell y límites de archivos',
      limits: 'Reintentos, tiempos de espera y límites de salida',
      safety: 'Tiempos de aprobación, confirmación de recarga y URL privadas',
      browser: 'Acceso a la red privada y enrutamiento de URL locales',
      providers: 'Endpoints personalizados y variables de entorno',
      tools: 'Conjuntos de herramientas y aplicación del uso de herramientas'
    },
    rows: {
      'display.personality': [
        'Personalidad',
        'El estilo predeterminado de los chats nuevos. Puedes ajustar el tono en cualquier chat.'
      ],
      'display.show_reasoning': ['Mostrar razonamiento', 'Cómo aparece el razonamiento del modelo cuando lo comparte.'],
      'memory.memory_enabled': ['Memoria persistente', 'Guarda recuerdos duraderos que ayudan en chats futuros.'],
      'memory.user_profile_enabled': ['Perfil de usuario', 'Mantiene un perfil breve de tus preferencias.'],
      'memory.provider': ['Proveedor de memoria', 'Dónde se guardan los recuerdos.'],
      'context.engine': ['Motor de contexto', 'Mantiene los chats largos dentro del contexto del modelo.'],
      'compression.enabled': ['Compresión automática', 'Resume el contexto antiguo cuando un chat se alarga.'],
      'stt.enabled': ['Voz a texto', 'Convierte tus mensajes de voz en texto.'],
      'stt.provider': ['Proveedor de voz a texto', 'Transcribe lo que dices.'],
      'voice.auto_tts': ['Leer respuestas en voz alta', 'Lee automáticamente las respuestas de este agente.'],
      'tts.provider': ['Proveedor de texto a voz', 'Convierte las respuestas en voz.'],
      'terminal.cwd': [
        'Directorio de trabajo',
        'Carpeta predeterminada para las herramientas y la terminal de este agente.'
      ],
      'code_execution.mode': [
        'Modo de ejecución de código',
        'Qué tan estrictamente el código se queda en el proyecto actual.'
      ],
      'terminal.backend': ['Entorno de ejecución', 'Dónde se ejecutan los comandos de terminal.'],
      'agent.max_turns': [
        'Pasos máximos del agente',
        'Máximo de turnos con herramientas antes de detener una ejecución.'
      ],
      vault: ['Contraseñas e inicios de sesión', 'Credenciales que puede usar el agente del navegador.']
    }
  },
  'pt-br': {
    groups: {
      responses: 'Respostas',
      memory: 'Memória',
      longChats: 'Chats longos',
      project: 'Projeto',
      execution: 'Execução'
    },
    summaries: {
      model: 'Subagentes e configurações multimodelo',
      chat: 'Opções de chat adicionais',
      memory: 'Limites e ajustes de compressão',
      workspace: 'Descoberta de repositórios, ambiente do shell e limites de arquivos',
      limits: 'Novas tentativas, tempos limite e limites de saída',
      safety: 'Tempos limite de aprovação, confirmação de recarregamento e URLs privadas',
      browser: 'Acesso à rede privada e roteamento de URLs locais',
      providers: 'Endpoints personalizados e variáveis de ambiente',
      tools: 'Conjuntos de ferramentas e aplicação do uso de ferramentas'
    },
    rows: {
      'display.personality': [
        'Personalidade',
        'O estilo padrão para novos chats. Você ainda pode ajustar o tom em qualquer chat.'
      ],
      'display.show_reasoning': ['Mostrar raciocínio', 'Como o raciocínio do modelo aparece quando ele o compartilha.'],
      'memory.memory_enabled': ['Memória persistente', 'Salva memórias duradouras que ajudam em chats futuros.'],
      'memory.user_profile_enabled': ['Perfil de usuário', 'Mantém um perfil compacto das suas preferências.'],
      'memory.provider': ['Provedor de memória', 'Onde as memórias são armazenadas.'],
      'context.engine': ['Motor de contexto', 'O que mantém chats longos dentro do contexto do modelo.'],
      'compression.enabled': ['Compressão automática', 'Resume o contexto mais antigo quando um chat fica longo.'],
      'stt.enabled': ['Fala para texto', 'Transforma suas mensagens de voz em texto.'],
      'stt.provider': ['Provedor de fala para texto', 'Transcreve o que você diz.'],
      'voice.auto_tts': ['Ler respostas em voz alta', 'Fala as respostas deste agente automaticamente.'],
      'tts.provider': ['Provedor de texto para fala', 'Transforma respostas em fala.'],
      'terminal.cwd': [
        'Diretório de trabalho',
        'Pasta padrão para as ferramentas e o terminal deste agente.'
      ],
      'code_execution.mode': [
        'Modo de execução de código',
        'Quão rigorosamente o código permanece dentro do projeto atual.'
      ],
      'terminal.backend': ['Backend de execução', 'Onde os comandos do terminal são executados.'],
      'agent.max_turns': [
        'Etapas máximas do agente',
        'Máximo de turnos de chamadas de ferramentas antes de uma execução parar.'
      ],
      vault: ['Senhas & logins', 'Credenciais que o agente do navegador pode usar.']
    }
  },
  ja: {
    groups: {
      responses: '応答',
      memory: 'メモリー',
      longChats: '長いチャット',
      project: 'プロジェクト',
      execution: '実行'
    },
    summaries: {
      model: 'サブエージェントと複数モデルの構成',
      chat: 'チャットの追加オプション',
      memory: '上限と圧縮の調整',
      workspace: 'リポジトリの検出、シェル環境、ファイルの上限',
      limits: '再試行、タイムアウト、出力の上限',
      safety: '承認のタイムアウト、再読み込みの確認、プライベート URL',
      browser: 'プライベートネットワークへのアクセスとローカル URL のルーティング',
      providers: 'カスタムエンドポイントと環境変数',
      tools: 'ツールセットとツール使用の適用'
    },
    rows: {
      'display.personality': ['パーソナリティ', '新しいチャットの既定の話し方です。チャットごとに調整もできます。'],
      'display.show_reasoning': ['思考を表示', 'モデルが共有したときの思考の表示方法です。'],
      'memory.memory_enabled': ['永続メモリー', '今後のチャットに役立つ記憶を保存します。'],
      'memory.user_profile_enabled': ['ユーザープロフィール', 'あなたの好みを簡潔なプロフィールに保ちます。'],
      'memory.provider': ['メモリープロバイダー', '記憶の保存先です。'],
      'context.engine': ['コンテキストエンジン', '長いチャットをモデルのコンテキスト内に収めます。'],
      'compression.enabled': ['自動圧縮', 'チャットが長くなったら古い文脈を要約します。'],
      'stt.enabled': ['音声入力', '音声メッセージをテキストにします。'],
      'stt.provider': ['音声認識プロバイダー', '話した内容を文字起こしします。'],
      'voice.auto_tts': ['応答を読み上げる', 'このエージェントの返信を自動で読み上げます。'],
      'tts.provider': ['音声合成プロバイダー', '返信を音声にします。'],
      'terminal.cwd': ['作業ディレクトリ', 'このエージェントのツールとターミナルの既定フォルダーです。'],
      'code_execution.mode': ['コード実行モード', 'コードを現在のプロジェクト内にどれだけ厳しく留めるかです。'],
      'terminal.backend': ['実行環境', 'ターミナルのコマンドを実行する場所です。'],
      'agent.max_turns': ['最大ステップ数', '実行を止めるまでのツール呼び出しの最大回数です。'],
      vault: ['パスワードとログイン', 'ブラウザエージェントが使える認証情報です。']
    }
  },
  zh: {
    groups: { responses: '回复', memory: '记忆', longChats: '长对话', project: '项目', execution: '执行' },
    summaries: {
      model: '子智能体和多模型配置',
      chat: '更多聊天选项',
      memory: '预算与压缩调整',
      workspace: '仓库发现、Shell 环境和文件限制',
      limits: '重试、超时和输出限制',
      safety: '审批超时、重新加载确认和私有 URL',
      browser: '私有网络访问和本地 URL 路由',
      providers: '自定义端点和环境变量',
      tools: '工具集和工具使用约束'
    },
    rows: {
      'display.personality': ['个性', '新对话的默认风格。你仍可在任何对话中调整语气。'],
      'display.show_reasoning': ['显示推理', '模型分享思考时的显示方式。'],
      'memory.memory_enabled': ['持久记忆', '保存对以后对话有帮助的长期记忆。'],
      'memory.user_profile_enabled': ['用户画像', '保留一份简洁的偏好画像。'],
      'memory.provider': ['记忆提供方', '记忆的存储位置。'],
      'context.engine': ['上下文引擎', '让长对话保持在模型的上下文之内。'],
      'compression.enabled': ['自动压缩', '对话变长时总结较早的上下文。'],
      'stt.enabled': ['语音转文字', '把你的语音消息转成文字。'],
      'stt.provider': ['语音识别提供方', '转写你说的话。'],
      'voice.auto_tts': ['朗读回复', '自动朗读此智能体的回复。'],
      'tts.provider': ['语音合成提供方', '把回复转成语音。'],
      'terminal.cwd': ['工作目录', '此智能体工具和终端工作的默认文件夹。'],
      'code_execution.mode': ['代码执行模式', '代码限制在当前项目内的严格程度。'],
      'terminal.backend': ['执行后端', '终端命令运行的位置。'],
      'agent.max_turns': ['最大步数', '一次运行停止前的最多工具调用轮数。'],
      vault: ['密码与登录', '浏览器智能体可以使用的凭据。']
    }
  },
  'zh-hant': {
    groups: { responses: '回覆', memory: '記憶', longChats: '長對話', project: '專案', execution: '執行' },
    summaries: {
      model: '子智慧體與多模型設定',
      chat: '更多對話選項',
      memory: '預算與壓縮調整',
      workspace: '儲存庫探索、Shell 環境與檔案限制',
      limits: '重試、逾時與輸出限制',
      safety: '核准逾時、重新載入確認與私人 URL',
      browser: '私人網路存取與本機 URL 路由',
      providers: '自訂端點與環境變數',
      tools: '工具集與工具使用約束'
    },
    rows: {
      'display.personality': ['個性', '新對話的預設風格。你仍可在任何對話中調整語氣。'],
      'display.show_reasoning': ['顯示推理', '模型分享思考時的顯示方式。'],
      'memory.memory_enabled': ['持久記憶', '儲存對日後對話有幫助的長期記憶。'],
      'memory.user_profile_enabled': ['使用者輪廓', '保留一份精簡的偏好輪廓。'],
      'memory.provider': ['記憶提供者', '記憶的儲存位置。'],
      'context.engine': ['上下文引擎', '讓長對話保持在模型的上下文之內。'],
      'compression.enabled': ['自動壓縮', '對話變長時摘要較早的內容。'],
      'stt.enabled': ['語音轉文字', '將你的語音訊息轉成文字。'],
      'stt.provider': ['語音辨識提供者', '轉錄你說的話。'],
      'voice.auto_tts': ['朗讀回覆', '自動朗讀此智慧體的回覆。'],
      'tts.provider': ['語音合成提供者', '將回覆轉成語音。'],
      'terminal.cwd': ['工作目錄', '此智慧體工具與終端機工作的預設資料夾。'],
      'code_execution.mode': ['程式碼執行模式', '程式碼限制在目前專案內的嚴格程度。'],
      'terminal.backend': ['執行後端', '終端機指令執行的位置。'],
      'agent.max_turns': ['最大步數', '一次執行停止前的最多工具呼叫輪數。'],
      vault: ['密碼與登入', '瀏覽器智慧體可以使用的憑證。']
    }
  },
  ru: {
    groups: {
      responses: 'Ответы',
      memory: 'Память',
      longChats: 'Длинные чаты',
      project: 'Проект',
      execution: 'Выполнение'
    },
    summaries: {
      model: 'Субагенты и многомодельные настройки',
      chat: 'Дополнительные параметры чата',
      memory: 'Лимиты и настройка сжатия',
      workspace: 'Поиск репозиториев, окружение оболочки и лимиты файлов',
      limits: 'Повторы, тайм-ауты и лимиты вывода',
      safety: 'Тайм-ауты подтверждений, подтверждение перезагрузки и частные URL',
      browser: 'Доступ к частной сети и маршрутизация локальных URL',
      providers: 'Свои эндпоинты и переменные окружения',
      tools: 'Наборы инструментов и контроль использования инструментов'
    },
    rows: {
      'display.personality': ['Характер', 'Стиль новых чатов по умолчанию. Тон можно менять в любом чате.'],
      'display.show_reasoning': [
        'Показывать рассуждения',
        'Как отображаются размышления модели, когда она ими делится.'
      ],
      'memory.memory_enabled': ['Постоянная память', 'Сохраняет воспоминания, полезные в будущих чатах.'],
      'memory.user_profile_enabled': ['Профиль пользователя', 'Хранит краткий профиль ваших предпочтений.'],
      'memory.provider': ['Провайдер памяти', 'Где хранятся воспоминания.'],
      'context.engine': ['Движок контекста', 'Удерживает длинные чаты в контексте модели.'],
      'compression.enabled': ['Автосжатие', 'Сжимает старый контекст, когда чат становится длинным.'],
      'stt.enabled': ['Речь в текст', 'Превращает голосовые сообщения в текст.'],
      'stt.provider': ['Провайдер распознавания речи', 'Расшифровывает то, что вы говорите.'],
      'voice.auto_tts': ['Читать ответы вслух', 'Автоматически озвучивает ответы этого агента.'],
      'tts.provider': ['Провайдер синтеза речи', 'Превращает ответы в речь.'],
      'terminal.cwd': ['Рабочая папка', 'Папка по умолчанию для инструментов и терминала этого агента.'],
      'code_execution.mode': ['Режим выполнения кода', 'Насколько строго код остаётся внутри текущего проекта.'],
      'terminal.backend': ['Среда выполнения', 'Где выполняются команды терминала.'],
      'agent.max_turns': ['Максимум шагов', 'Сколько раундов с инструментами до остановки запуска.'],
      vault: ['Пароли и входы', 'Учётные данные, которые может использовать браузерный агент.']
    }
  },
  ar: {
    groups: {
      responses: 'الردود',
      memory: 'الذاكرة',
      longChats: 'المحادثات الطويلة',
      project: 'المشروع',
      execution: 'التنفيذ'
    },
    summaries: {
      model: 'الوكلاء الفرعيون وإعدادات النماذج المتعددة',
      chat: 'خيارات محادثة إضافية',
      memory: 'الحدود وضبط الضغط',
      workspace: 'اكتشاف المستودعات وبيئة الصدفة وحدود الملفات',
      limits: 'إعادة المحاولة والمهلات وحدود المخرجات',
      safety: 'مهلات الموافقة وتأكيد إعادة التحميل وعناوين URL الخاصة',
      browser: 'الوصول إلى الشبكة الخاصة وتوجيه عناوين URL المحلية',
      providers: 'نقاط نهاية مخصصة ومتغيرات البيئة',
      tools: 'مجموعات الأدوات وفرض استخدام الأدوات'
    },
    rows: {
      'display.personality': ['الشخصية', 'الأسلوب الافتراضي للمحادثات الجديدة. يمكنك تعديل النبرة في أي محادثة.'],
      'display.show_reasoning': ['إظهار التفكير', 'كيف يظهر تفكير النموذج عندما يشاركه.'],
      'memory.memory_enabled': ['ذاكرة دائمة', 'يحفظ ذكريات دائمة تفيد المحادثات القادمة.'],
      'memory.user_profile_enabled': ['ملف المستخدم', 'يحتفظ بملف موجز لتفضيلاتك.'],
      'memory.provider': ['مزوّد الذاكرة', 'مكان حفظ الذكريات.'],
      'context.engine': ['محرك السياق', 'يُبقي المحادثات الطويلة ضمن سياق النموذج.'],
      'compression.enabled': ['الضغط التلقائي', 'يلخص السياق الأقدم عندما تطول المحادثة.'],
      'stt.enabled': ['تحويل الكلام إلى نص', 'يحوّل رسائلك الصوتية إلى نص.'],
      'stt.provider': ['مزوّد التعرف على الكلام', 'يفرّغ ما تقوله نصًا.'],
      'voice.auto_tts': ['قراءة الردود بصوت عالٍ', 'ينطق ردود هذا الوكيل تلقائيًا.'],
      'tts.provider': ['مزوّد تحويل النص إلى كلام', 'يحوّل الردود إلى كلام.'],
      'terminal.cwd': ['مجلد العمل', 'المجلد الافتراضي لأدوات هذا الوكيل والطرفية.'],
      'code_execution.mode': ['وضع تنفيذ الشيفرة', 'مدى صرامة بقاء الشيفرة داخل المشروع الحالي.'],
      'terminal.backend': ['بيئة التنفيذ', 'مكان تشغيل أوامر الطرفية.'],
      'agent.max_turns': ['أقصى خطوات للوكيل', 'أقصى عدد لجولات الأدوات قبل توقف التشغيل.'],
      vault: ['كلمات المرور وتسجيلات الدخول', 'بيانات الاعتماد التي يمكن لوكيل المتصفح استخدامها.']
    }
  }
}

export const agentSettingsLayoutCopy = redesignCopy('agentSettingsLayout', COPY)

export function useAgentSettingsLayoutCopy(): AgentSettingsLayoutCopy {
  const { locale } = useI18n()

  return agentSettingsLayoutCopy(locale)
}
