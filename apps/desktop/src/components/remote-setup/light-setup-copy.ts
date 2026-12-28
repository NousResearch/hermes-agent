import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface Copy {
  welcome: string
  intro: string
  other: string
  selfHosted: string
  remoteTitle: string
  remoteHelp: string
  gateway: string
  choose: string
  search: string
  noResults: string
  selected: (count: number) => string
  signedIn: string
  personal: string
  switchAccount: string
  signInAnother: string
  choosePersonal: string
  emptyHelp: string
  returnHelp: string
  refreshList: string
}

const copy: Record<BundledLocale, Copy> = {
  en: {
    welcome: 'Welcome to Hermes Agent',
    intro: 'Create a Nous account or sign in to an existing one.',
    other: 'Other ways to use Hermes',
    selfHosted: 'Connect to a self-hosted agent',
    remoteTitle: 'Connect to an existing Hermes',
    remoteHelp: 'Enter the address of the Hermes instance you already run.',
    gateway: 'Hermes gateway URL',
    choose: 'Choose your agents',
    search: 'Search agents',
    noResults: 'No agents match your search.',
    selected: count => `${count} selected`,
    signedIn: 'Signed in to',
    personal: 'Personal account',
    switchAccount: 'Switch account',
    signInAnother: 'Sign in to another account',
    choosePersonal: 'Choose your personal account in the browser.',
    emptyHelp: 'Open Nous Portal to set up a cloud agent for this account.',
    returnHelp: 'After setting up your agent in Portal, refresh the list here.',
    refreshList: 'Refresh agent list'
  },
  de: {
    welcome: 'Willkommen bei Hermes Agent',
    intro: 'Erstelle ein Nous-Konto oder melde dich mit einem bestehenden Konto an.',
    other: 'Weitere Möglichkeiten, Hermes zu nutzen',
    selfHosted: 'Mit einem selbst gehosteten Agenten verbinden',
    remoteTitle: 'Mit bestehender Hermes-Instanz verbinden',
    remoteHelp: 'Gib die Adresse deiner laufenden Hermes-Instanz ein.',
    gateway: 'Hermes-Gateway-URL',
    choose: 'Agenten auswählen',
    search: 'Agenten suchen',
    noResults: 'Keine passenden Agenten gefunden.',
    selected: count => `${count} ausgewählt`,
    signedIn: 'Angemeldet bei',
    personal: 'Persönliches Konto',
    switchAccount: 'Konto wechseln',
    signInAnother: 'Mit einem anderen Konto anmelden',
    choosePersonal: 'Wähle im Browser dein persönliches Konto aus.',
    emptyHelp: 'Öffne das Nous-Portal, um einen Cloud-Agenten für dieses Konto einzurichten.',
    returnHelp: 'Aktualisiere die Liste hier, nachdem du deinen Agenten im Portal eingerichtet hast.',
    refreshList: 'Agentenliste aktualisieren'
  },
  es: {
    welcome: 'Te damos la bienvenida a Hermes Agent',
    intro: 'Crea una cuenta de Nous o inicia sesión con una que ya tengas.',
    other: 'Otras formas de usar Hermes',
    selfHosted: 'Conectar con un agente autoalojado',
    remoteTitle: 'Conectar con una instancia de Hermes',
    remoteHelp: 'Introduce la dirección de la instancia de Hermes que ya usas.',
    gateway: 'URL de la puerta de enlace de Hermes',
    choose: 'Elige tus agentes',
    search: 'Buscar agentes',
    noResults: 'Ningún agente coincide con tu búsqueda.',
    selected: count => `Selección: ${count}`,
    signedIn: 'Sesión iniciada en',
    personal: 'Cuenta personal',
    switchAccount: 'Cambiar de cuenta',
    signInAnother: 'Iniciar sesión en otra cuenta',
    choosePersonal: 'Elige tu cuenta personal en el navegador.',
    emptyHelp: 'Abre el portal de Nous para configurar un agente en la nube para esta cuenta.',
    returnHelp: 'Después de configurar tu agente en el portal, actualiza la lista aquí.',
    refreshList: 'Actualizar lista de agentes'
  },
  fr: {
    welcome: 'Bienvenue dans Hermes Agent',
    intro: 'Créez un compte Nous ou connectez-vous à un compte existant.',
    other: 'Autres façons d’utiliser Hermes',
    selfHosted: 'Se connecter à un agent auto-hébergé',
    remoteTitle: 'Se connecter à une instance Hermes',
    remoteHelp: 'Saisissez l’adresse de l’instance Hermes que vous utilisez déjà.',
    gateway: 'URL de la passerelle Hermes',
    choose: 'Choisissez vos agents',
    search: 'Rechercher des agents',
    noResults: 'Aucun agent ne correspond à votre recherche.',
    selected: count => `Sélection : ${count}`,
    signedIn: 'Compte connecté',
    personal: 'Compte personnel',
    switchAccount: 'Changer de compte',
    signInAnother: 'Se connecter à un autre compte',
    choosePersonal: 'Sélectionnez votre compte personnel dans le navigateur.',
    emptyHelp: 'Ouvrez le portail Nous pour configurer un agent cloud pour ce compte.',
    returnHelp: 'Une fois votre agent configuré sur le portail, actualisez la liste ici.',
    refreshList: 'Actualiser la liste des agents'
  },
  ja: {
    welcome: 'Hermes Agent へようこそ',
    intro: 'Nous アカウントを作成するか、既存のアカウントでサインインしてください。',
    other: 'Hermes を使うその他の方法',
    selfHosted: 'セルフホストのエージェントに接続',
    remoteTitle: '既存の Hermes に接続',
    remoteHelp: '稼働中の Hermes インスタンスのアドレスを入力してください。',
    gateway: 'Hermes ゲートウェイ URL',
    choose: 'エージェントを選択',
    search: 'エージェントを検索',
    noResults: '検索に一致するエージェントはありません。',
    selected: count => `${count} 件を選択中`,
    signedIn: 'サインイン先',
    personal: '個人アカウント',
    switchAccount: 'アカウントを切り替え',
    signInAnother: '別のアカウントでサインイン',
    choosePersonal: 'ブラウザで個人アカウントを選択してください。',
    emptyHelp: 'Nous ポータルを開き、このアカウントのクラウドエージェントを設定してください。',
    returnHelp: 'ポータルでの設定後、ここで一覧を更新してください。',
    refreshList: 'エージェント一覧を更新'
  },
  ru: {
    welcome: 'Добро пожаловать в Hermes Agent',
    intro: 'Создайте аккаунт Nous или войдите в существующий.',
    other: 'Другие способы использовать Hermes',
    selfHosted: 'Подключиться к агенту на своём сервере',
    remoteTitle: 'Подключение к работающему Hermes',
    remoteHelp: 'Введите адрес уже запущенного экземпляра Hermes.',
    gateway: 'URL шлюза Hermes',
    choose: 'Выберите агентов',
    search: 'Поиск агентов',
    noResults: 'По вашему запросу агенты не найдены.',
    selected: count => `Выбрано: ${count}`,
    signedIn: 'Вход выполнен в',
    personal: 'Личный аккаунт',
    switchAccount: 'Сменить аккаунт',
    signInAnother: 'Войти в другой аккаунт',
    choosePersonal: 'Выберите личный аккаунт в браузере.',
    emptyHelp: 'Откройте портал Nous, чтобы настроить облачного агента для этого аккаунта.',
    returnHelp: 'Настроив агента на портале, обновите список здесь.',
    refreshList: 'Обновить список агентов'
  },
  zh: {
    welcome: '欢迎使用 Hermes Agent',
    intro: '创建 Nous 账号或登录现有账号。',
    other: '其他使用 Hermes 的方式',
    selfHosted: '连接到自托管智能体',
    remoteTitle: '连接到现有的 Hermes',
    remoteHelp: '输入你正在运行的 Hermes 实例的地址。',
    gateway: 'Hermes 网关 URL',
    choose: '选择智能体',
    search: '搜索智能体',
    noResults: '没有匹配的智能体。',
    selected: count => `已选择 ${count} 个`,
    signedIn: '当前登录',
    personal: '个人账号',
    switchAccount: '切换账号',
    signInAnother: '登录其他账号',
    choosePersonal: '请在浏览器中选择你的个人账号。',
    emptyHelp: '打开 Nous 门户，为此账号设置云端智能体。',
    returnHelp: '在门户中设置智能体后，请在此刷新列表。',
    refreshList: '刷新智能体列表'
  },
  'zh-hant': {
    welcome: '歡迎使用 Hermes Agent',
    intro: '建立 Nous 帳號或登入現有帳號。',
    other: '其他使用 Hermes 的方式',
    selfHosted: '連線至自行架設的代理程式',
    remoteTitle: '連線至現有的 Hermes',
    remoteHelp: '輸入您正在執行的 Hermes 執行個體位址。',
    gateway: 'Hermes 閘道 URL',
    choose: '選擇代理程式',
    search: '搜尋代理程式',
    noResults: '找不到符合的代理程式。',
    selected: count => `已選取 ${count} 個`,
    signedIn: '目前登入',
    personal: '個人帳號',
    switchAccount: '切換帳號',
    signInAnother: '登入其他帳號',
    choosePersonal: '請在瀏覽器中選擇你的個人帳號。',
    emptyHelp: '開啟 Nous 入口網站，為此帳號設定雲端代理程式。',
    returnHelp: '在入口網站設定好代理程式後，請在此重新整理清單。',
    refreshList: '重新整理代理程式清單'
  },
  ar: {
    welcome: 'مرحبًا بك في Hermes Agent',
    intro: 'أنشئ حساب Nous أو سجّل الدخول إلى حساب موجود.',
    other: 'طرق أخرى لاستخدام Hermes',
    selfHosted: 'الاتصال بوكيل تستضيفه بنفسك',
    remoteTitle: 'الاتصال بنسخة Hermes موجودة',
    remoteHelp: 'أدخل عنوان نسخة Hermes التي تشغّلها بالفعل.',
    gateway: 'عنوان URL لبوابة Hermes',
    choose: 'اختر وكلاءك',
    search: 'البحث عن وكلاء',
    noResults: 'لا يوجد وكلاء يطابقون بحثك.',
    selected: count => `عدد الوكلاء المحددين: ${count}`,
    signedIn: 'تم تسجيل الدخول إلى',
    personal: 'حساب شخصي',
    switchAccount: 'تبديل الحساب',
    signInAnother: 'تسجيل الدخول إلى حساب آخر',
    choosePersonal: 'اختر حسابك الشخصي في المتصفح.',
    emptyHelp: 'افتح بوابة Nous لإعداد وكيل سحابي لهذا الحساب.',
    returnHelp: 'بعد إعداد وكيلك في البوابة، حدّث القائمة هنا.',
    refreshList: 'تحديث قائمة الوكلاء'
  },
  'pt-br': {
    welcome: 'Boas-vindas ao Hermes Agent',
    intro: 'Crie uma conta Nous ou faça login com uma que você já tem.',
    other: 'Outras formas de usar o Hermes',
    selfHosted: 'Conectar a um agente auto-hospedado',
    remoteTitle: 'Conectar a um Hermes existente',
    remoteHelp: 'Informe o endereço da instância do Hermes que você já executa.',
    gateway: 'URL do gateway do Hermes',
    choose: 'Escolha os seus agentes',
    search: 'Buscar agentes',
    noResults: 'Nenhum agente corresponde à sua busca.',
    selected: count => `Selecionados: ${count}`,
    signedIn: 'Com sessão iniciada em',
    personal: 'Conta pessoal',
    switchAccount: 'Trocar de conta',
    signInAnother: 'Fazer login com outra conta',
    choosePersonal: 'Escolha a sua conta pessoal no navegador.',
    emptyHelp: 'Abra o portal da Nous para configurar um agente na nuvem para esta conta.',
    returnHelp: 'Depois de configurar o seu agente no portal, atualize a lista aqui.',
    refreshList: 'Atualizar a lista de agentes'
  }
}

export const lightSetupCopy = redesignCopy('lightSetup', copy)
