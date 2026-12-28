import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface Copy {
  description: string
  cancelled: string
  failed: string
  invalid: string
  unavailable: string
}

const copy: Record<BundledLocale, Copy> = {
  en: {
    description:
      'Download ripgrep from GitHub to search files with rg. All agents with terminal permission on this computer can use it. Installation grants no device access.',
    cancelled: 'Download cancelled.',
    failed: 'Could not download or verify ripgrep.',
    invalid: 'This copy could not be verified. Remove it before reinstalling.',
    unavailable: 'Not available for this computer.'
  },
  de: {
    description:
      'Lade ripgrep von GitHub herunter, um Dateien mit rg zu durchsuchen. Alle Agenten mit Terminalberechtigung auf diesem Computer können es nutzen. Die Installation gewährt keinen Gerätezugriff.',
    cancelled: 'Download abgebrochen.',
    failed: 'ripgrep konnte nicht heruntergeladen oder überprüft werden.',
    invalid: 'Diese Kopie konnte nicht überprüft werden. Entferne sie vor der Neuinstallation.',
    unavailable: 'Für diesen Computer nicht verfügbar.'
  },
  fr: {
    description:
      'Téléchargez ripgrep depuis GitHub pour rechercher des fichiers avec rg. Tous les agents autorisés à utiliser le terminal de cet ordinateur peuvent s’en servir. L’installation n’accorde aucun accès à l’appareil.',
    cancelled: 'Téléchargement annulé.',
    failed: 'Impossible de télécharger ou de vérifier ripgrep.',
    invalid: 'Impossible de vérifier cette copie. Supprimez-la avant de réinstaller ripgrep.',
    unavailable: 'Indisponible sur cet ordinateur.'
  },
  es: {
    description:
      'Descarga ripgrep de GitHub para buscar archivos con rg. Todos los agentes con permiso para usar el terminal de este equipo pueden utilizarlo. La instalación no concede acceso al dispositivo.',
    cancelled: 'Descarga cancelada.',
    failed: 'No se pudo descargar o verificar ripgrep.',
    invalid: 'No se pudo verificar esta copia. Elimínala antes de volver a instalarla.',
    unavailable: 'No disponible para este equipo.'
  },
  'pt-br': {
    description:
      'Faça o download do ripgrep do GitHub para buscar arquivos com rg. Todos os agentes com permissão de terminal neste computador podem usá-lo. A instalação não concede acesso ao dispositivo.',
    cancelled: 'Download cancelado.',
    failed: 'Não foi possível fazer o download ou verificar o ripgrep.',
    invalid: 'Não foi possível verificar esta cópia. Remova-a antes de reinstalar.',
    unavailable: 'Não disponível para este computador.'
  },
  ja: {
    description:
      'GitHub から ripgrep をダウンロードして rg でファイルを検索します。このコンピューターのターミナルの使用を許可されたすべてのエージェントが利用できます。インストールしてもデバイスへのアクセス権は付与されません。',
    cancelled: 'ダウンロードをキャンセルしました。',
    failed: 'ripgrep をダウンロードまたは検証できませんでした。',
    invalid: 'このコピーを検証できません。削除してから再インストールしてください。',
    unavailable: 'このコンピューターでは利用できません。'
  },
  zh: {
    description:
      '从 GitHub 下载 ripgrep，即可使用 rg 搜索文件。所有获准使用此电脑终端的智能体均可使用。安装不会授予设备访问权限。',
    cancelled: '下载已取消。',
    failed: '无法下载或验证 ripgrep。',
    invalid: '无法验证此副本。请先移除再重新安装。',
    unavailable: '此电脑不支持。'
  },
  'zh-hant': {
    description:
      '從 GitHub 下載 ripgrep，即可使用 rg 搜尋檔案。所有獲准使用此電腦終端機的代理程式都能使用。安裝不會授予裝置存取權。',
    cancelled: '下載已取消。',
    failed: '無法下載或驗證 ripgrep。',
    invalid: '無法驗證此副本。請先移除再重新安裝。',
    unavailable: '此電腦不支援。'
  },
  ru: {
    description:
      'Скачайте ripgrep с GitHub для поиска файлов с помощью rg. Использовать его смогут все агенты с разрешением на работу в терминале этого компьютера. Установка не даёт доступа к устройству.',
    cancelled: 'Загрузка отменена.',
    failed: 'Не удалось скачать или проверить ripgrep.',
    invalid: 'Не удалось проверить эту копию. Удалите её перед повторной установкой.',
    unavailable: 'Недоступно на этом компьютере.'
  },
  ar: {
    description:
      'نزّل ripgrep من GitHub للبحث في الملفات باستخدام rg. يمكن لكل وكيل لديه إذن باستخدام الطرفية على هذا الكمبيوتر استخدامه. لا يمنح التثبيت أي إذن للوصول إلى الجهاز.',
    cancelled: 'أُلغي التنزيل.',
    failed: 'تعذّر تنزيل ripgrep أو التحقّق منه.',
    invalid: 'تعذّر التحقّق من هذه النسخة. أزلها قبل إعادة التثبيت.',
    unavailable: 'غير متاح لهذا الكمبيوتر.'
  }
}

export const lightRipgrepCopy = redesignCopy('lightRipgrep', copy)
