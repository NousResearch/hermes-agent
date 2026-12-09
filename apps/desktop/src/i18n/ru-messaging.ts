export const ruPlatformDescriptions: Record<string, string> = {
  telegram: 'Личные сообщения, группы и темы Telegram.',
  discord: 'Личные сообщения, каналы и ветки Discord.',
  slack: 'Подключение к Slack через Socket Mode. Укажите ID участников, которым бот может отвечать.',
  mattermost: 'Каналы и личные сообщения Mattermost.',
  matrix: 'Комнаты и личные сообщения Matrix.',
  whatsapp: 'Встроенный мост WhatsApp с авторизацией по QR-коду.',
  signal: 'Подключение через REST-мост signal-cli.',
  bluebubbles: 'Обмен сообщениями iMessage через сервер BlueBubbles.',
  email: 'Работа с почтой через IMAP и SMTP.',
  sms: 'Отправка и приём SMS через Twilio.',
  dingtalk: 'Подключение к группам DingTalk.',
  feishu: 'Обмен сообщениями в Feishu и Lark.',
  google_chat: 'Подключение к Google Chat через Cloud Pub/Sub.',
  wecom: 'Групповой бот WeCom для отправки сообщений через вебхук.',
  wecom_callback: 'Двусторонний обмен сообщениями через приложение WeCom.',
  weixin: 'Личный аккаунт WeChat через API iLink Bot от Tencent.',
  qqbot: 'Подключение бота с платформы QQ.',
  api_server: 'HTTP API с поддержкой формата OpenAI для Open WebUI и других приложений.',
  webhook: 'Приём событий GitHub, GitLab и других сервисов.',
  a2a: 'Обмен сообщениями между агентами. Дополнительные пакеты не нужны.',
  buzz: 'Для работы нужна программа buzz из https://github.com/block/buzz. Добавьте её в PATH или задайте BUZZ_CLI_PATH.',
  photon: 'Подключение к iMessage через платформу Spectrum от Photon.',
  irc: 'Обмен сообщениями в канале IRC и личных чатах.',
  line: 'Подключение к LINE через вебхук LINE Messaging API.',
  msgraph_webhook: 'Уведомления Microsoft Graph об изменениях в собраниях Teams, Outlook и других сервисах.',
  teams: 'Подключение к чатам Microsoft Teams через Bot Framework.',
  ntfy: 'Общение через темы уведомлений ntfy на ntfy.sh или собственном сервере.',
  raft: 'Подключение к рабочему пространству Raft в качестве внешнего агента.',
  relay: 'Пересылка сообщений через коннектор Hermes Relay.',
  simplex: 'Общение в SimpleX Chat через локальную службу simplex-chat.',
  whatsapp_cloud: 'Облачный API WhatsApp от Meta без локального моста.'
}
export const ruPlatformIntro: Record<string, string> = {
  telegram:
    'Напишите @BotFather в Telegram, выполните /newbot и скопируйте токен. Узнайте свой числовой ID у @userinfobot.',
  discord:
    'Создайте приложение в Discord Developer Portal, добавьте бота и скопируйте токен. Пригласите бота на сервер с нужными правами.',
  slack:
    'Создайте приложение Slack, включите Socket Mode и установите приложение в рабочее пространство. Скопируйте токены бота и приложения.',
  mattermost: 'Создайте на сервере учётную запись бота или персональный токен доступа. Вставьте адрес сервера и токен.',
  matrix: 'Войдите на домашний сервер от имени бота. Скопируйте токен доступа, ID пользователя и адрес сервера.',
  whatsapp: 'Запустите встроенный мост WhatsApp, отсканируйте QR-код при первом запуске и включите канал.',
  signal: 'Запустите REST-мост signal-cli. Укажите его адрес и зарегистрированный номер телефона.',
  bluebubbles:
    'Запустите BlueBubbles Server на Mac с iMessage, откройте доступ к API и укажите адрес и пароль сервера.',
  email:
    'Используйте отдельный ящик. Для Gmail или Google Workspace создайте пароль приложения и укажите imap.gmail.com и smtp.gmail.com.',
  sms: 'В консоли Twilio найдите SID учётной записи, токен авторизации и номер с поддержкой SMS.',
  dingtalk: 'Создайте приложение в консоли разработчика DingTalk и скопируйте ID клиента (App key) и секрет.',
  feishu: 'Создайте приложение, включите бота и скопируйте ID, секрет приложения и ключи шифрования событий.',
  wecom:
    'Добавьте робота в группу WeCom и укажите ключ вебхука в WECOM_BOT_ID. Для двусторонней связи выберите приложение WeCom.',
  wecom_callback:
    'Создайте собственное приложение WeCom, откройте доступ к адресу обратного вызова и укажите ID организации и агента, секрет и ключ AES.',
  weixin:
    'Выполните hermes gateway setup, выберите Weixin и подтвердите вход по QR-коду с личного аккаунта WeChat. Данные подключения сохранятся.',
  qqbot: 'Зарегистрируйте приложение на q.qq.com и скопируйте ID приложения и секрет клиента.',
  api_server: 'Задайте ключ авторизации. Укажите в Open WebUI или LobeChat адрес и порт сервера.',
  webhook: 'Запустите HTTP-сервер для POST-запросов от других приложений. Используйте секрет для проверки подписей.'
}
export const ruFields: Record<string, { label?: string; help: string }> = {
  MATTERMOST_URL: { help: 'Укажите адрес сервера Mattermost.' },
  MATTERMOST_TOKEN: { help: 'Токен бота или персональный токен доступа.' },
  MATRIX_HOMESERVER: { help: 'Укажите адрес домашнего сервера Matrix.' },
  MATRIX_ACCESS_TOKEN: { help: 'Вход по токену предпочтительнее входа по паролю.' },
  MATRIX_USER_ID: { help: 'Используйте формат @user:server.' },
  WHATSAPP_MODE: { help: 'Выберите режим работы моста WhatsApp.' },

  TELEGRAM_WEBHOOK_SECRET: {
    label: 'Секрет вебхука',
    help: 'Telegram передаёт этот токен с каждым обновлением. Обязателен при использовании TELEGRAM_WEBHOOK_URL.'
  },
  MATRIX_DEVICE_ID: {
    label: 'ID устройства Matrix',
    help: 'Постоянный ID для сохранения сквозного шифрования после перезапуска, например HERMES_BOT.'
  },
  MATRIX_PASSWORD: {
    label: 'Пароль Matrix',
    help: 'Пароль учётной записи вместо MATRIX_ACCESS_TOKEN.'
  },
  MATRIX_RECOVERY_KEY: {
    label: 'Ключ восстановления Matrix',
    help: 'Нужен для перекрёстной проверки после смены ключей устройства. Его можно получить в Element.'
  },
  WHATSAPP_DM_POLICY: {
    label: 'Доступ к личным сообщениям',
    help: 'Выберите, кто может писать боту в WhatsApp.'
  },
  WHATSAPP_CLOUD_ACCESS_TOKEN: {
    label: 'Токен доступа',
    help: 'Бессрочный токен системного пользователя Meta.'
  },
  WHATSAPP_CLOUD_ALLOWED_USERS: {
    label: 'Разрешённые номера',
    help: 'Укажите номера телефонов WhatsApp.'
  },
  WHATSAPP_CLOUD_API_VERSION: {
    label: 'Версия Graph API',
    help: 'По умолчанию v20.0.'
  },
  WHATSAPP_CLOUD_APP_ID: {
    label: 'ID приложения Meta',
    help: ''
  },
  WHATSAPP_CLOUD_APP_SECRET: {
    label: 'Секрет приложения',
    help: 'Ключ HMAC для проверки подписи вебхука X-Hub-Signature-256.'
  },
  WHATSAPP_CLOUD_DM_POLICY: {
    label: 'Доступ к личным сообщениям',
    help: 'open, allowlist или disabled. По умолчанию используется WHATSAPP_DM_POLICY.'
  },
  WHATSAPP_CLOUD_PHONE_NUMBER_ID: {
    label: 'ID номера телефона',
    help: 'В панели Meta откройте WhatsApp → API Setup.'
  },
  WHATSAPP_CLOUD_VERIFY_TOKEN: {
    label: 'Токен проверки',
    help: 'Общий секрет для подтверждения вебхука (hub.verify_token).'
  },
  WHATSAPP_CLOUD_WABA_ID: {
    label: 'ID аккаунта WhatsApp Business',
    help: 'Если указан, принимаются только вебхуки с этим ID.'
  },
  WHATSAPP_CLOUD_WEBHOOK_HOST: {
    label: 'Адрес вебхука',
    help: 'По умолчанию все интерфейсы IPv4 и IPv6.'
  },
  WHATSAPP_CLOUD_WEBHOOK_PATH: {
    label: 'Путь вебхука',
    help: 'По умолчанию /whatsapp/webhook.'
  },
  WHATSAPP_CLOUD_WEBHOOK_PORT: {
    label: 'Порт вебхука',
    help: 'По умолчанию 8090.'
  },
  SIGNAL_GROUP_ALLOWED_USERS: {
    label: 'Разрешённые группы',
    help: 'Укажите ID групп Signal или * для всех групп.'
  },
  SIGNAL_IGNORE_STORIES: {
    label: 'Игнорировать истории',
    help: 'Значения true или false. По умолчанию true.'
  },
  BLUEBUBBLES_SERVER_URL: {
    label: 'Адрес сервера BlueBubbles',
    help: 'Например, http://192.168.1.10:1234.'
  },
  BLUEBUBBLES_PASSWORD: {
    label: 'Пароль сервера',
    help: 'В BlueBubbles Server откройте Settings → API.'
  },
  BLUEBUBBLES_ALLOWED_USERS: {
    label: 'Разрешённые адреса iMessage',
    help: 'Укажите адреса электронной почты или телефоны.'
  },
  BLUEBUBBLES_MENTION_PATTERNS: {
    label: 'Шаблоны обращений',
    help: 'Регулярные выражения для групп в виде массива JSON, через запятую или с новой строки.'
  },
  BLUEBUBBLES_SEND_READ_RECEIPTS: {
    label: 'Отчёты о прочтении',
    help: 'Автоматически отмечать входящие как прочитанные. Нужен модуль Private API. По умолчанию true.'
  },
  BLUEBUBBLES_WEBHOOK_HOST: {
    label: 'Адрес вебхука',
    help: 'По умолчанию 127.0.0.1.'
  },
  BLUEBUBBLES_WEBHOOK_PATH: {
    label: 'Путь вебхука',
    help: 'По умолчанию /bluebubbles-webhook.'
  },
  BLUEBUBBLES_WEBHOOK_PORT: {
    label: 'Порт вебхука',
    help: 'По умолчанию 8645.'
  },
  EMAIL_ADDRESS: {
    label: 'Адрес электронной почты',
    help: ''
  },
  EMAIL_PASSWORD: {
    label: 'Пароль почты',
    help: 'Пароль учётной записи или пароль приложения.'
  },
  EMAIL_IMAP_HOST: {
    label: 'Сервер входящей почты IMAP',
    help: 'Например, imap.gmail.com.'
  },
  EMAIL_SMTP_HOST: {
    label: 'Сервер исходящей почты SMTP',
    help: 'Например, smtp.gmail.com.'
  },
  EMAIL_ALLOWED_USERS: {
    label: 'Разрешённые адреса электронной почты',
    help: ''
  },
  EMAIL_AUTHSERV_ID: {
    label: 'ID сервера проверки',
    help: 'Точное значение authserv-id из верхнего заголовка Authentication-Results, например mx.google.com. Обязательно, если не задано EMAIL_TRUST_FROM_HEADER=true.'
  },
  EMAIL_SMTP_PORT: {
    label: 'Порт SMTP',
    help: 'По умолчанию 587.'
  },
  TWILIO_ACCOUNT_SID: {
    label: 'SID учётной записи Twilio',
    help: ''
  },
  TWILIO_AUTH_TOKEN: {
    label: 'Токен авторизации Twilio',
    help: ''
  },
  SMS_ALLOWED_USERS: {
    label: 'Разрешённые номера телефонов',
    help: ''
  },
  TWILIO_PHONE_NUMBER: {
    label: 'Номер Twilio',
    help: 'Номер с поддержкой SMS в формате E.164.'
  },
  DINGTALK_CLIENT_ID: {
    label: 'ID клиента DingTalk',
    help: ''
  },
  DINGTALK_CLIENT_SECRET: {
    label: 'Секрет клиента DingTalk',
    help: ''
  },
  DINGTALK_ALLOWED_USERS: {
    label: 'Разрешённые отправители',
    help: 'ID сотрудников или отправителей. Знак * разрешает всех.'
  },
  DINGTALK_WEBHOOK_URL: {
    label: 'Адрес вебхука робота',
    help: 'Постоянный адрес для доставки из других сервисов и по расписанию.'
  },
  FEISHU_APP_ID: {
    label: 'ID приложения Feishu или Lark',
    help: ''
  },
  FEISHU_APP_SECRET: {
    label: 'Секрет приложения Feishu или Lark',
    help: ''
  },
  FEISHU_ENCRYPT_KEY: {
    label: 'Ключ шифрования событий',
    help: ''
  },
  FEISHU_VERIFICATION_TOKEN: {
    label: 'Токен проверки',
    help: ''
  },
  FEISHU_ALLOWED_USERS: {
    label: 'Разрешённые пользователи',
    help: 'Укажите ID пользователей Feishu или Lark.'
  },
  FEISHU_DOMAIN: {
    label: 'Домен',
    help: 'feishu для Китая, lark для других стран.'
  },
  GOOGLE_CHAT_SERVICE_ACCOUNT_JSON: {
    label: 'Ключ сервисного аккаунта',
    help: 'Путь к файлу JSON или сам JSON. Оставьте пустым для автоматического поиска учётных данных Google.'
  },
  GOOGLE_CHAT_ALLOWED_USERS: {
    label: 'Разрешённые адреса электронной почты',
    help: ''
  },
  GOOGLE_CHAT_HTTP_EVENTS_AUDIENCE: {
    label: 'Аудитория токена',
    help: 'Получатель подписанных Google токенов HTTP-событий. По умолчанию GOOGLE_CHAT_HTTP_EVENTS_URL.'
  },
  GOOGLE_CHAT_HTTP_EVENTS_SERVICE_ACCOUNT_EMAIL: {
    label: 'Почта сервисного аккаунта',
    help: 'Ожидаемый адрес в токенах HTTP-событий Google.'
  },
  GOOGLE_CHAT_HTTP_EVENTS_URL: {
    label: 'Адрес HTTP-событий',
    help: 'Защищённый адрес для событий Google Chat.'
  },
  GOOGLE_CHAT_PROJECT_ID: {
    label: 'ID проекта Google Cloud',
    help: 'Для приёма через Pub/Sub. По умолчанию GOOGLE_CLOUD_PROJECT.'
  },
  GOOGLE_CHAT_SUBSCRIPTION_NAME: {
    label: 'Подписка Pub/Sub',
    help: 'Необязательный путь подписки для получения событий в режиме pull.'
  },
  WECOM_BOT_ID: {
    label: 'ID бота WeCom',
    help: ''
  },
  WECOM_SECRET: {
    label: 'Секрет бота WeCom',
    help: ''
  },
  WECOM_ALLOWED_USERS: {
    label: 'Разрешённые пользователи',
    help: 'Укажите ID пользователей WeCom.'
  },
  WECOM_CALLBACK_AGENT_ID: {
    label: 'ID агента WeCom',
    help: ''
  },
  WECOM_CALLBACK_CORP_ID: {
    label: 'ID организации WeCom',
    help: ''
  },
  WECOM_CALLBACK_CORP_SECRET: {
    label: 'Секрет организации WeCom',
    help: ''
  },
  WECOM_CALLBACK_ENCODING_AES_KEY: {
    label: 'Ключ шифрования сообщений',
    help: 'Значение EncodingAESKey в настройках WeCom.'
  },
  WECOM_CALLBACK_TOKEN: {
    label: 'Токен проверки входящих запросов',
    help: ''
  },
  WECOM_WEBSOCKET_URL: {
    label: 'Адрес WebSocket бота WeCom',
    help: ''
  },
  WEIXIN_ACCOUNT_ID: {
    label: 'ID аккаунта iLink',
    help: 'Получите при входе по QR-коду в hermes gateway setup.'
  },
  WEIXIN_TOKEN: {
    label: 'Токен iLink',
    help: 'Получите при входе по QR-коду в hermes gateway setup.'
  },
  WEIXIN_BASE_URL: {
    label: 'Адрес API iLink',
    help: 'Сохраняется при входе. По умолчанию https://ilinkai.weixin.qq.com.'
  },
  WEIXIN_ALLOWED_USERS: {
    label: 'Разрешённые пользователи',
    help: 'ID пользователей Weixin, которые могут писать боту лично.'
  },
  WEIXIN_CDN_BASE_URL: {
    label: 'Адрес сети доставки медиафайлов',
    help: 'По умолчанию https://novac2c.cdn.weixin.qq.com/c2c.'
  },
  WEIXIN_DM_POLICY: {
    label: 'Личные сообщения',
    help: 'pairing (по умолчанию), open, allowlist или disabled.'
  },
  WEIXIN_GROUP_ALLOWED_USERS: {
    label: 'Разрешённые группы',
    help: 'ID чатов при WEIXIN_GROUP_POLICY=allowlist.'
  },
  WEIXIN_GROUP_POLICY: {
    label: 'Групповые чаты',
    help: 'disabled (по умолчанию), open или allowlist.'
  },
  WEIXIN_SPLIT_MULTILINE_MESSAGES: {
    label: 'Разделять ответы по строкам',
    help: 'Каждая строка отправляется отдельно. По умолчанию false.'
  },
  QQ_APP_ID: {
    label: 'ID приложения QQ',
    help: ''
  },
  QQ_CLIENT_SECRET: {
    label: 'Секрет клиента QQ',
    help: ''
  },
  QQ_ALLOWED_USERS: {
    label: 'Разрешённые пользователи',
    help: 'Укажите ID пользователей QQ.'
  },
  QQ_GROUP_ALLOWED_USERS: {
    label: 'Разрешённые группы',
    help: 'Укажите ID групп QQ.'
  },
  QQ_MARKDOWN_SUPPORT: {
    label: 'Форматирование Markdown',
    help: 'Отправлять сообщения в Markdown, если у бота есть разрешение (true или false).'
  },
  QQ_PORTAL_HOST: {
    label: 'Адрес портала QQ',
    help: 'По умолчанию q.qq.com.'
  },
  QQ_SANDBOX: {
    label: 'Тестовый режим QQ',
    help: 'Включить изолированное окружение для разработки (true или false).'
  },
  QQ_STT_API_KEY: {
    label: 'Ключ API распознавания речи',
    help: 'Используется для резервной расшифровки голосовых сообщений QQ.'
  },
  QQ_STT_BASE_URL: {
    label: 'Адрес сервиса распознавания речи',
    help: ''
  },
  QQ_STT_MODEL: {
    label: 'Модель распознавания речи',
    help: ''
  },
  API_SERVER_ENABLED: {
    label: 'Включить сервер API',
    help: 'Совместимый с OpenAI сервер для подключения других приложений (true или false).'
  },
  API_SERVER_KEY: {
    label: 'Ключ API',
    help: 'Токен Bearer обязателен при включённом сервере, в том числе для локальных подключений.'
  },
  API_SERVER_PORT: {
    label: 'Порт сервера API',
    help: 'По умолчанию 8642.'
  },
  API_SERVER_HOST: {
    label: 'Адрес сервера API',
    help: 'По умолчанию 127.0.0.1. Требуется API_SERVER_KEY.'
  },
  API_SERVER_MODEL_NAME: {
    label: 'Имя модели',
    help: 'Публикуется в /v1/models. По умолчанию совпадает с именем профиля, для основного — hermes-agent.'
  },
  WEBHOOK_ENABLED: {
    label: 'Принимать вебхуки',
    help: 'Разрешить приём событий GitHub, GitLab и других сервисов.'
  },
  WEBHOOK_PORT: {
    label: 'Порт HTTP-сервера',
    help: 'По умолчанию 8644.'
  },
  WEBHOOK_SECRET: {
    label: 'Секрет для проверки подписи',
    help: 'Общий ключ HMAC. Для отдельных маршрутов его можно переопределить в config.yaml.'
  },
  A2A_AGENT_NAME: {
    label: 'Имя агента',
    help: 'Указывается в карточке агента. По умолчанию определяется по имени компьютера.'
  },
  A2A_BEARER_TOKEN: {
    label: 'Общий токен Bearer',
    help: 'При общем токене отправитель определяется по IP. Без токенов доступны только локальные подключения через 127.0.0.1.'
  },
  A2A_HOST: {
    label: 'Адрес сервера A2A',
    help: 'По умолчанию 127.0.0.1. Для 0.0.0.0 нужны токен Bearer и явное указание адреса.'
  },
  A2A_PEER_TOKENS: {
    label: 'Токены отдельных агентов',
    help: 'Формат alice:tok1,bob:tok2. Имя используется для ограничения запросов, проверки доверия и аудита.'
  },
  A2A_PORT: {
    label: 'Порт сервера A2A',
    help: 'По умолчанию 9900.'
  },
  A2A_PUSH_SECRET: {
    label: 'Ключ подписи уведомлений',
    help: 'По умолчанию для HMAC используется общий токен Bearer.'
  },
  BUZZ_RELAY_URL: {
    label: 'Адрес ретранслятора Buzz',
    help: 'Например, https://mycommunity.communities.buzz.xyz.'
  },
  BUZZ_PRIVATE_KEY: {
    label: 'Закрытый ключ Nostr',
    help: 'Ключ агента Buzz в формате nsec или hex.'
  },
  BUZZ_ALLOWED_USERS: {
    label: 'Разрешённые пользователи Buzz',
    help: 'Укажите открытые ключи npub или hex.'
  },
  BUZZ_AUTH_TAG: {
    label: 'Метка авторизации',
    help: 'Необязательное подтверждение владельца NIP-OA в JSON для входа по NIP-42 через WebSocket.'
  },
  BUZZ_CHANNELS: {
    label: 'Каналы',
    help: 'UUID каналов через запятую. По умолчанию все каналы, к которым вы присоединились.'
  },
  BUZZ_CLI_PATH: {
    label: 'Путь к программе buzz',
    help: 'По умолчанию поиск в PATH, затем в ~/bin/buzz.'
  },
  BUZZ_CREDENTIALS_FILE: {
    label: 'Файл учётных данных',
    help: 'Файл JSON с ключом nsec на случай, когда BUZZ_PRIVATE_KEY не задан.'
  },
  BUZZ_POLL_INTERVAL: {
    label: 'Интервал опроса',
    help: 'В секундах, по умолчанию 4.'
  },
  BUZZ_REPLY_IN_THREAD: {
    label: 'Отвечать в ветке',
    help: 'true (по умолчанию) для ответов под сообщением, false для отправки в канал.'
  },
  BUZZ_TRANSPORT: {
    label: 'Способ получения сообщений',
    help: 'auto (WebSocket с переходом на опрос), websocket или poll.'
  },
  PHOTON_PROJECT_ID: {
    label: 'ID проекта Spectrum',
    help: 'Значение spectrumProjectId задаётся командой hermes photon setup.'
  },
  PHOTON_PROJECT_SECRET: {
    label: 'Секрет проекта Spectrum',
    help: 'Задаётся вместе с ID командой hermes photon setup.'
  },
  PHOTON_ALLOWED_USERS: {
    label: 'Разрешённые пользователи Photon',
    help: 'Номера телефонов в формате E.164.'
  },
  PHOTON_DASHBOARD_HOST: {
    label: 'Адрес панели Photon',
    help: 'По умолчанию https://app.photon.codes.'
  },
  PHOTON_MARKDOWN: {
    label: 'Ответы в Markdown',
    help: 'iMessage поддерживает форматирование Markdown.'
  },
  PHOTON_MENTION_PATTERNS: {
    label: 'Шаблоны обращений в группах',
    help: 'Регулярные выражения в виде массива JSON, через запятую или с новой строки.'
  },
  PHOTON_NODE_BIN: {
    label: 'Путь к Node.js',
    help: 'По умолчанию используется закреплённая версия, затем поиск в PATH.'
  },
  PHOTON_REACTIONS: {
    label: 'Реакции на сообщения',
    help: 'Показывать ход обработки реакциями и передавать агенту реакции на его ответы.'
  },
  PHOTON_READ_RECEIPTS: {
    label: 'Отчёты о прочтении',
    help: 'Отмечать сообщения после передачи агенту. По умолчанию true.'
  },
  PHOTON_SIDECAR_AUTOSTART: {
    label: 'Автозапуск вспомогательного процесса',
    help: 'Запускать процесс Node.js при подключении. По умолчанию true.'
  },
  PHOTON_SIDECAR_PORT: {
    label: 'Локальный порт процесса',
    help: 'Для управления и входящих сообщений. По умолчанию 8789.'
  },
  PHOTON_SIDECAR_TOKEN: {
    label: 'Токен локального канала',
    help: 'По умолчанию создаётся заново при каждом запуске.'
  },
  PHOTON_SPECTRUM_HOST: {
    label: 'Адрес API Spectrum',
    help: 'По умолчанию https://spectrum.photon.codes.'
  },
  PHOTON_TELEMETRY: {
    label: 'Телеметрия Spectrum',
    help: 'Разрешить отправку данных из вспомогательного процесса. По умолчанию false.'
  },
  IRC_SERVER: {
    label: 'Сервер IRC',
    help: 'Например, irc.libera.chat.'
  },
  IRC_CHANNEL: {
    label: 'Канал IRC',
    help: 'Например, #hermes.'
  },
  IRC_NICKNAME: {
    label: 'Псевдоним бота',
    help: 'По умолчанию hermes-bot.'
  },
  IRC_ALLOWED_USERS: {
    label: 'Разрешённые пользователи IRC',
    help: 'Укажите псевдонимы IRC.'
  },
  IRC_NICKSERV_PASSWORD: {
    label: 'Пароль NickServ',
    help: 'Для подтверждения псевдонима.'
  },
  IRC_PORT: {
    label: 'Порт IRC',
    help: 'По умолчанию 6697 с TLS или 6667 без TLS.'
  },
  IRC_SERVER_PASSWORD: {
    label: 'Пароль сервера IRC',
    help: 'Если требуется сервером.'
  },
  IRC_USE_TLS: {
    label: 'Использовать TLS',
    help: 'Для включения укажите 1, true или yes. На порту 6697 включено по умолчанию.'
  },
  LINE_CHANNEL_ACCESS_TOKEN: {
    label: 'Токен доступа к каналу LINE',
    help: 'Долгосрочный токен из раздела Messaging API в консоли LINE Developers.'
  },
  LINE_CHANNEL_SECRET: {
    label: 'Секрет канала LINE',
    help: 'Для проверки подписи вебхука HMAC-SHA256.'
  },
  LINE_ALLOWED_GROUPS: {
    label: 'Разрешённые группы LINE',
    help: 'Укажите ID групп с префиксом C через запятую.'
  },
  LINE_ALLOWED_ROOMS: {
    label: 'Разрешённые комнаты LINE',
    help: 'Укажите ID комнат с префиксом R через запятую.'
  },
  LINE_ALLOWED_USERS: {
    label: 'Разрешённые пользователи LINE',
    help: 'ID с префиксом U для личных сообщений.'
  },
  LINE_HOST: {
    label: 'Адрес вебхука',
    help: 'По умолчанию все интерфейсы IPv4 и IPv6.'
  },
  LINE_PORT: {
    label: 'Порт вебхука',
    help: 'По умолчанию 8646.'
  },
  LINE_PUBLIC_URL: {
    label: 'Публичный адрес HTTPS',
    help: 'Базовый адрес для передачи изображений, аудио и видео в LINE.'
  },
  LINE_SLOW_RESPONSE_THRESHOLD: {
    label: 'Порог ожидания ответа',
    help: 'Число секунд до появления кнопки при долгом ответе. По умолчанию 45, для отключения укажите 0.'
  },
  TEAMS_CLIENT_ID: {
    label: 'ID клиента Teams',
    help: ''
  },
  TEAMS_CLIENT_SECRET: {
    label: 'Секрет клиента Teams',
    help: ''
  },
  TEAMS_TENANT_ID: {
    label: 'ID организации Azure AD',
    help: 'Организация, в которой зарегистрировано приложение бота.'
  },
  TEAMS_ALLOWED_USERS: {
    label: 'Разрешённые пользователи Teams',
    help: 'Укажите ID пользователей Teams или UPN.'
  },
  TEAMS_GRAPH_ACCESS_TOKEN: {
    label: 'Токен Microsoft Graph',
    help: 'Для отправки итогов встречи в режиме graph.'
  },
  TEAMS_HOST: {
    label: 'Адрес вебхука',
    help: 'По умолчанию все интерфейсы IPv4 и IPv6.'
  },
  TEAMS_INCOMING_WEBHOOK_URL: {
    label: 'Входящий вебхук',
    help: 'Для отправки итогов встречи в режиме webhook. Храните адрес в секрете.'
  },
  TEAMS_PORT: {
    label: 'Порт вебхука',
    help: 'По умолчанию 3978 для Bot Framework.'
  },
  NTFY_TOPIC: {
    label: 'Тема подписки',
    help: 'Например, hermes-in.'
  },
  NTFY_ALLOWED_USERS: {
    label: 'Разрешённые темы ntfy',
    help: 'Имена тем, которым разрешён доступ.'
  },
  NTFY_MARKDOWN: {
    label: 'Поддержка Markdown',
    help: 'Добавлять заголовок X-Markdown: true. По умолчанию false.'
  },
  NTFY_PUBLISH_TOPIC: {
    label: 'Тема ответов',
    help: 'По умолчанию NTFY_TOPIC.'
  },
  NTFY_SERVER_URL: {
    label: 'Адрес сервера ntfy',
    help: 'По умолчанию https://ntfy.sh.'
  },
  NTFY_TOKEN: {
    label: 'Авторизация',
    help: 'Необязательный токен Bearer или пара user:pass для базовой авторизации.'
  },
  RAFT_PROFILE: {
    label: 'Профиль агента Raft',
    help: 'Укажите идентификатор профиля для автоматического включения адаптера.'
  },
  SIMPLEX_WS_URL: {
    label: 'Адрес WebSocket',
    help: 'Адрес локальной службы simplex-chat, например ws://127.0.0.1:5225.'
  },
  SIMPLEX_ALLOWED_USERS: {
    label: 'Разрешённые пользователи SimpleX',
    help: 'Укажите ID контактов SimpleX.'
  },
  SIMPLEX_AUTO_ACCEPT: {
    label: 'Принимать запросы автоматически',
    help: 'Автоматически добавлять новые контакты. По умолчанию true.'
  },
  SIMPLEX_GROUP_ALLOWED: {
    label: 'Разрешённые группы SimpleX',
    help: 'ID групп через запятую или * для всех групп. Оставьте пустым, чтобы игнорировать сообщения групп.'
  }
}

export const ruPlatformNames: Record<string, string> = {
  email: 'Электронная почта',
  wecom: 'WeCom (групповой бот)',
  wecom_callback: 'WeCom (приложение)',
  weixin: 'Weixin / WeChat (личный аккаунт)',
  qqbot: 'Бот QQ',
  api_server: 'Сервер API',
  webhook: 'Вебхуки',
  msgraph_webhook: 'Вебхук Microsoft Graph',
  relay: 'Ретранслятор (экспериментальный)'
}
