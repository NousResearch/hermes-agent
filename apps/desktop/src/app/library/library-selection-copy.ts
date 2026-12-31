import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** What the Library says about several selected items (selection, ZIP, batch attach). */
export interface LibrarySelectionCopy {
  select: (name: string) => string
  toolbar: string
  selected: (count: number) => string
  download: string
  downloadZip: string
  zipping: (done: number, total: number) => string
  ask: string
  continueChat: string
  clear: string
  filesOnly: string
  attached: (count: number) => string
  mixedOwners: string
  zipReady: (count: number) => string
  zipLeftOut: (names: string) => string
  zipEmpty: string
}

const en: LibrarySelectionCopy = {
  select: name => `Select ${name}`,
  toolbar: 'Selected items',
  selected: count => `${count} selected`,
  download: 'Download',
  downloadZip: 'Download ZIP',
  zipping: (done, total) => `Preparing ${done} of ${total}`,
  ask: 'Ask in new chat',
  continueChat: 'Continue in chat',
  clear: 'Clear selection',
  filesOnly: 'Images can be downloaded, but only files can be added to a draft.',
  attached: count => `${count} files are attached to your draft. Nothing is sent until you send it.`,
  mixedOwners: 'These files belong to different machines or profiles. Select files from one of them.',
  zipReady: count => `The ZIP has ${count} files.`,
  zipLeftOut: names => `Not in the ZIP: ${names}. Download them one at a time.`,
  zipEmpty: 'None of the selected items could be read'
}

const fr: LibrarySelectionCopy = {
  select: name => `Sélectionner ${name}`,
  toolbar: 'Éléments sélectionnés',
  selected: count => `${count} sélectionné${count > 1 ? 's' : ''}`,
  download: 'Télécharger',
  downloadZip: 'Télécharger en ZIP',
  zipping: (done, total) => `Préparation ${done} sur ${total}`,
  ask: 'Demander dans une nouvelle discussion',
  continueChat: 'Continuer dans la discussion',
  clear: 'Effacer la sélection',
  filesOnly: 'Les images peuvent être téléchargées, mais seuls les fichiers peuvent être ajoutés à un brouillon.',
  attached: count => `${count} fichiers sont joints à votre brouillon. Rien n’est envoyé avant que vous l’envoyiez.`,
  mixedOwners:
    'Ces fichiers appartiennent à des machines ou profils différents. Sélectionnez des fichiers d’un seul d’entre eux.',
  zipReady: count => `Le ZIP contient ${count} fichiers.`,
  zipLeftOut: names => `Absents du ZIP : ${names}. Téléchargez-les un par un.`,
  zipEmpty: 'Aucun des éléments sélectionnés n’a pu être lu'
}

const de: LibrarySelectionCopy = {
  select: name => `${name} auswählen`,
  toolbar: 'Ausgewählte Elemente',
  selected: count => `${count} ausgewählt`,
  download: 'Herunterladen',
  downloadZip: 'Als ZIP herunterladen',
  zipping: (done, total) => `${done} von ${total} wird vorbereitet`,
  ask: 'In neuem Chat fragen',
  continueChat: 'Im Chat fortfahren',
  clear: 'Auswahl aufheben',
  filesOnly: 'Bilder können heruntergeladen werden, aber nur Dateien lassen sich an einen Entwurf anhängen.',
  attached: count => `${count} Dateien sind an deinen Entwurf angehängt. Nichts wird gesendet, bevor du es sendest.`,
  mixedOwners: 'Diese Dateien gehören zu verschiedenen Geräten oder Profilen. Wähle Dateien von nur einem davon.',
  zipReady: count => `Das ZIP enthält ${count} Dateien.`,
  zipLeftOut: names => `Nicht im ZIP: ${names}. Lade sie einzeln herunter.`,
  zipEmpty: 'Keines der ausgewählten Elemente konnte gelesen werden'
}

const es: LibrarySelectionCopy = {
  select: name => `Seleccionar ${name}`,
  toolbar: 'Elementos seleccionados',
  selected: count => `${count} seleccionado${count === 1 ? '' : 's'}`,
  download: 'Descargar',
  downloadZip: 'Descargar ZIP',
  zipping: (done, total) => `Preparando ${done} de ${total}`,
  ask: 'Preguntar en un chat nuevo',
  continueChat: 'Continuar en el chat',
  clear: 'Borrar selección',
  filesOnly: 'Las imágenes se pueden descargar, pero solo los archivos se pueden añadir a un borrador.',
  attached: count => `${count} archivos están adjuntos a tu borrador. No se envía nada hasta que lo envíes.`,
  mixedOwners: 'Estos archivos pertenecen a equipos o perfiles distintos. Selecciona archivos de uno solo.',
  zipReady: count => `El ZIP contiene ${count} archivos.`,
  zipLeftOut: names => `No están en el ZIP: ${names}. Descárgalos uno a uno.`,
  zipEmpty: 'No se pudo leer ninguno de los elementos seleccionados'
}

const ja: LibrarySelectionCopy = {
  select: name => `${name} を選択`,
  toolbar: '選択した項目',
  selected: count => `${count} 件を選択中`,
  download: 'ダウンロード',
  downloadZip: 'ZIP でダウンロード',
  zipping: (done, total) => `準備中 ${done} / ${total}`,
  ask: '新しいチャットで質問',
  continueChat: 'チャットで続ける',
  clear: '選択を解除',
  filesOnly: '画像はダウンロードできますが、下書きに追加できるのはファイルだけです。',
  attached: count => `${count} 件のファイルを下書きに添付しました。送信するまで何も送られません。`,
  mixedOwners:
    'これらのファイルは別々のマシンまたはプロファイルのものです。どれか 1 つのファイルだけを選択してください。',
  zipReady: count => `ZIP には ${count} 件のファイルが入っています。`,
  zipLeftOut: names => `ZIP に含まれていません: ${names}。1 件ずつダウンロードしてください。`,
  zipEmpty: '選択した項目を読み取れませんでした'
}

const zh: LibrarySelectionCopy = {
  select: name => `选择 ${name}`,
  toolbar: '所选项目',
  selected: count => `已选择 ${count} 项`,
  download: '下载',
  downloadZip: '下载 ZIP',
  zipping: (done, total) => `正在准备 ${done} / ${total}`,
  ask: '在新对话中提问',
  continueChat: '在对话中继续',
  clear: '清除选择',
  filesOnly: '图片可以下载，但只有文件可以添加到草稿。',
  attached: count => `${count} 个文件已附加到草稿。在你发送之前不会发送任何内容。`,
  mixedOwners: '这些文件属于不同的设备或配置文件。请只选择其中一个的文件。',
  zipReady: count => `ZIP 中有 ${count} 个文件。`,
  zipLeftOut: names => `未包含在 ZIP 中：${names}。请逐个下载。`,
  zipEmpty: '无法读取任何所选项目'
}

const zhHant: LibrarySelectionCopy = {
  select: name => `選取 ${name}`,
  toolbar: '選取的項目',
  selected: count => `已選取 ${count} 項`,
  download: '下載',
  downloadZip: '下載 ZIP',
  zipping: (done, total) => `正在準備 ${done} / ${total}`,
  ask: '在新對話中提問',
  continueChat: '在對話中繼續',
  clear: '清除選取',
  filesOnly: '圖片可以下載，但只有檔案可以加入草稿。',
  attached: count => `${count} 個檔案已附加到草稿。在你傳送之前不會傳送任何內容。`,
  mixedOwners: '這些檔案屬於不同的裝置或設定檔。請只選取其中一個的檔案。',
  zipReady: count => `ZIP 中有 ${count} 個檔案。`,
  zipLeftOut: names => `未包含在 ZIP 中：${names}。請逐一下載。`,
  zipEmpty: '無法讀取任何選取的項目'
}

const ru: LibrarySelectionCopy = {
  select: name => `Выбрать ${name}`,
  toolbar: 'Выбранные элементы',
  selected: count => `Выбрано: ${count}`,
  download: 'Скачать',
  downloadZip: 'Скачать ZIP',
  zipping: (done, total) => `Подготовка: ${done} из ${total}`,
  ask: 'Спросить в новом чате',
  continueChat: 'Продолжить в чате',
  clear: 'Снять выделение',
  filesOnly: 'Изображения можно скачать, но к черновику прикрепляются только файлы.',
  attached: count => `Прикреплено файлов к черновику: ${count}. Ничего не отправится, пока вы не отправите сообщение.`,
  mixedOwners: 'Эти файлы принадлежат разным устройствам или профилям. Выберите файлы только одного из них.',
  zipReady: count => `Файлов в ZIP: ${count}.`,
  zipLeftOut: names => `Не вошли в ZIP: ${names}. Скачайте их по одному.`,
  zipEmpty: 'Не удалось прочитать ни один из выбранных элементов'
}

const ar: LibrarySelectionCopy = {
  select: name => `تحديد ${name}`,
  toolbar: 'العناصر المحددة',
  selected: count => `المحدد: ${count}`,
  download: 'تنزيل',
  downloadZip: 'تنزيل ZIP',
  zipping: (done, total) => `جارٍ التحضير ${done} من ${total}`,
  ask: 'السؤال في محادثة جديدة',
  continueChat: 'المتابعة في المحادثة',
  clear: 'مسح التحديد',
  filesOnly: 'يمكن تنزيل الصور، لكن الملفات فقط يمكن إضافتها إلى مسودة.',
  attached: count => `عدد الملفات المرفقة بمسودتك: ${count}. لن يُرسل شيء حتى ترسلها.`,
  mixedOwners: 'تنتمي هذه الملفات إلى أجهزة أو ملفات شخصية مختلفة. حدد ملفات من واحد منها فقط.',
  zipReady: count => `عدد الملفات في ZIP: ${count}.`,
  zipLeftOut: names => `غير موجودة في ZIP: ${names}. نزّلها واحدًا تلو الآخر.`,
  zipEmpty: 'تعذّرت قراءة أي من العناصر المحددة'
}

const cs: LibrarySelectionCopy = {
  select: name => `Vybrat ${name}`,
  toolbar: 'Vybrané položky',
  selected: count => `Vybráno: ${count}`,
  download: 'Stáhnout',
  downloadZip: 'Stáhnout ZIP',
  zipping: (done, total) => `Připravuji ${done} z ${total}`,
  ask: 'Zeptat se v novém chatu',
  continueChat: 'Pokračovat v chatu',
  clear: 'Zrušit výběr',
  filesOnly: 'Obrázky můžete stáhnout, ale ke konceptu lze přiložit jen soubory.',
  attached: count =>
    `Přílohy konceptu: ${count} ${count === 1 ? 'soubor' : count >= 2 && count <= 4 ? 'soubory' : 'souborů'}. Dokud zprávu neodešlete, nic se nepošle.`,
  mixedOwners: 'Soubory patří různým počítačům nebo profilům. Vyberte soubory z jednoho počítače a profilu.',
  zipReady: count =>
    `Archiv ZIP obsahuje ${count} ${count === 1 ? 'soubor' : count >= 2 && count <= 4 ? 'soubory' : 'souborů'}.`,
  zipLeftOut: names => `V archivu ZIP chybí: ${names}. Stáhněte je jednotlivě.`,
  zipEmpty: 'Nepodařilo se přečíst žádnou z vybraných položek'
}

const COPY: Record<BundledLocale, LibrarySelectionCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar, cs }

export const librarySelectionCopy = redesignCopy('librarySelection', COPY)

export function useLibrarySelectionCopy(): LibrarySelectionCopy {
  return librarySelectionCopy(useI18n().locale)
}
