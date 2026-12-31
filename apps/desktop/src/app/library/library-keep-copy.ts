import { useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

interface EmptyCopy {
  title: string
  description: string
}

/** The words of what the user keeps in the Library: favorites, collections, saved searches,
 *  recently opened and hidden items. */
export interface LibraryKeepCopy {
  menu: string
  views: { all: string; favorites: string; recent: string; hidden: string }
  collections: string
  newCollection: string
  savedSearches: string
  saveSearch: string
  removeSearch: string
  organize: string
  favorite: string
  addFavorite: string
  removeFavorite: string
  hide: string
  unhide: string
  rename: string
  renameCollection: string
  collectionName: string
  nameTaken: string
  hiddenNotice: (item: string) => string
  deletedNotice: (collection: string) => string
  undo: string
  saveFailed: string
  missing: (count: number) => string
  empty: { favorites: EmptyCopy; recent: EmptyCopy; hidden: EmptyCopy; collection: EmptyCopy; allHidden: EmptyCopy }
}

const en: LibraryKeepCopy = {
  menu: 'Saved',
  views: { all: 'All items', favorites: 'Favorites', recent: 'Recently opened', hidden: 'Hidden' },
  collections: 'Collections',
  newCollection: 'New collection…',
  savedSearches: 'Saved searches',
  saveSearch: 'Save this search',
  removeSearch: 'Remove this saved search',
  organize: 'Organize',
  favorite: 'Favorite',
  addFavorite: 'Add to favorites',
  removeFavorite: 'Remove from favorites',
  hide: 'Hide from Library',
  unhide: 'Show in Library again',
  rename: 'Rename',
  renameCollection: 'Rename collection',
  collectionName: 'Name',
  nameTaken: 'You already have a collection with this name.',
  hiddenNotice: item => `“${item}” is hidden. The file was not changed.`,
  deletedNotice: collection => `Collection “${collection}” deleted. No files were changed.`,
  undo: 'Undo',
  saveFailed: 'This could not be saved. Your browser storage may be full.',
  missing: count =>
    `${count} ${count === 1 ? 'image is' : 'images are'} not shown: only the chat holds the image, and that chat is no longer among your recent ones.`,
  empty: {
    favorites: { title: 'No favorites yet', description: 'Add an item to your favorites from its menu.' },
    recent: { title: 'Nothing opened yet', description: 'Items you open in the Library show up here.' },
    hidden: { title: 'Nothing is hidden', description: 'Items you hide wait here until you show them again.' },
    collection: { title: 'This collection is empty', description: 'Add an item to it from the item’s menu.' },
    allHidden: { title: 'Everything is hidden', description: 'Open Hidden in the Saved menu to show items again.' }
  }
}

const fr: LibraryKeepCopy = {
  menu: 'Enregistrés',
  views: { all: 'Tous les éléments', favorites: 'Favoris', recent: 'Ouverts récemment', hidden: 'Masqués' },
  collections: 'Collections',
  newCollection: 'Nouvelle collection…',
  savedSearches: 'Recherches enregistrées',
  saveSearch: 'Enregistrer cette recherche',
  removeSearch: 'Supprimer cette recherche enregistrée',
  organize: 'Organiser',
  favorite: 'Favori',
  addFavorite: 'Ajouter aux favoris',
  removeFavorite: 'Retirer des favoris',
  hide: 'Masquer de la bibliothèque',
  unhide: 'Réafficher dans la bibliothèque',
  rename: 'Renommer',
  renameCollection: 'Renommer la collection',
  collectionName: 'Nom',
  nameTaken: 'Vous avez déjà une collection portant ce nom.',
  hiddenNotice: item => `« ${item} » est masqué. Le fichier n’a pas été modifié.`,
  deletedNotice: collection => `Collection « ${collection} » supprimée. Aucun fichier n’a été modifié.`,
  undo: 'Annuler',
  saveFailed: 'Enregistrement impossible. Le stockage du navigateur est peut-être plein.',
  missing: count =>
    count === 1
      ? '1 image n’est pas affichée : seule sa discussion la contient, et celle-ci ne fait plus partie des récentes.'
      : `${count} images ne sont pas affichées : seules leurs discussions les contiennent, et celles-ci ne font plus partie des récentes.`,
  empty: {
    favorites: { title: 'Aucun favori', description: 'Ajoutez un élément à vos favoris depuis son menu.' },
    recent: {
      title: 'Rien d’ouvert pour l’instant',
      description: 'Les éléments ouverts dans la bibliothèque apparaissent ici.'
    },
    hidden: { title: 'Rien n’est masqué', description: 'Les éléments masqués restent ici jusqu’à leur réaffichage.' },
    collection: { title: 'Cette collection est vide', description: 'Ajoutez-y un élément depuis son menu.' },
    allHidden: {
      title: 'Tout est masqué',
      description: 'Ouvrez Masqués dans le menu Enregistrés pour réafficher des éléments.'
    }
  }
}

const de: LibraryKeepCopy = {
  menu: 'Gespeichert',
  views: { all: 'Alle Einträge', favorites: 'Favoriten', recent: 'Zuletzt geöffnet', hidden: 'Ausgeblendet' },
  collections: 'Sammlungen',
  newCollection: 'Neue Sammlung…',
  savedSearches: 'Gespeicherte Suchen',
  saveSearch: 'Diese Suche speichern',
  removeSearch: 'Diese gespeicherte Suche entfernen',
  organize: 'Organisieren',
  favorite: 'Favorit',
  addFavorite: 'Zu Favoriten hinzufügen',
  removeFavorite: 'Aus Favoriten entfernen',
  hide: 'In der Bibliothek ausblenden',
  unhide: 'Wieder in der Bibliothek anzeigen',
  rename: 'Umbenennen',
  renameCollection: 'Sammlung umbenennen',
  collectionName: 'Name',
  nameTaken: 'Du hast bereits eine Sammlung mit diesem Namen.',
  hiddenNotice: item => `„${item}“ ist ausgeblendet. Die Datei wurde nicht verändert.`,
  deletedNotice: collection => `Sammlung „${collection}“ gelöscht. Es wurden keine Dateien verändert.`,
  undo: 'Rückgängig',
  saveFailed: 'Das konnte nicht gespeichert werden. Der Browserspeicher ist möglicherweise voll.',
  missing: count =>
    count === 1
      ? '1 Bild wird nicht angezeigt: Es liegt nur in seinem Chat, und der gehört nicht mehr zu den letzten.'
      : `${count} Bilder werden nicht angezeigt: Sie liegen nur in ihren Chats, und die gehören nicht mehr zu den letzten.`,
  empty: {
    favorites: { title: 'Noch keine Favoriten', description: 'Füge einen Eintrag über sein Menü hinzu.' },
    recent: { title: 'Noch nichts geöffnet', description: 'In der Bibliothek geöffnete Einträge erscheinen hier.' },
    hidden: {
      title: 'Nichts ist ausgeblendet',
      description: 'Ausgeblendete Einträge bleiben hier, bis du sie wieder anzeigst.'
    },
    collection: { title: 'Diese Sammlung ist leer', description: 'Füge einen Eintrag über sein Menü hinzu.' },
    allHidden: {
      title: 'Alles ist ausgeblendet',
      description: 'Öffne „Ausgeblendet“ im Menü „Gespeichert“, um Einträge wieder anzuzeigen.'
    }
  }
}

const es: LibraryKeepCopy = {
  menu: 'Guardado',
  views: { all: 'Todos los elementos', favorites: 'Favoritos', recent: 'Abiertos recientemente', hidden: 'Ocultos' },
  collections: 'Colecciones',
  newCollection: 'Nueva colección…',
  savedSearches: 'Búsquedas guardadas',
  saveSearch: 'Guardar esta búsqueda',
  removeSearch: 'Quitar esta búsqueda guardada',
  organize: 'Organizar',
  favorite: 'Favorito',
  addFavorite: 'Añadir a favoritos',
  removeFavorite: 'Quitar de favoritos',
  hide: 'Ocultar de la biblioteca',
  unhide: 'Volver a mostrar en la biblioteca',
  rename: 'Cambiar nombre',
  renameCollection: 'Cambiar nombre de la colección',
  collectionName: 'Nombre',
  nameTaken: 'Ya tienes una colección con este nombre.',
  hiddenNotice: item => `«${item}» está oculto. El archivo no se ha modificado.`,
  deletedNotice: collection => `Colección «${collection}» eliminada. No se ha modificado ningún archivo.`,
  undo: 'Deshacer',
  saveFailed: 'No se pudo guardar. Puede que el almacenamiento del navegador esté lleno.',
  missing: count =>
    count === 1
      ? '1 imagen no se muestra: solo la contiene su chat, que ya no está entre los recientes.'
      : `${count} imágenes no se muestran: solo las contienen sus chats, que ya no están entre los recientes.`,
  empty: {
    favorites: { title: 'Todavía no hay favoritos', description: 'Añade un elemento a favoritos desde su menú.' },
    recent: {
      title: 'Todavía no has abierto nada',
      description: 'Los elementos que abras en la biblioteca aparecen aquí.'
    },
    hidden: {
      title: 'No hay nada oculto',
      description: 'Los elementos ocultos esperan aquí hasta que los vuelvas a mostrar.'
    },
    collection: { title: 'Esta colección está vacía', description: 'Añade un elemento desde su menú.' },
    allHidden: {
      title: 'Todo está oculto',
      description: 'Abre Ocultos en el menú Guardado para volver a mostrar elementos.'
    }
  }
}

const ja: LibraryKeepCopy = {
  menu: '保存済み',
  views: { all: 'すべての項目', favorites: 'お気に入り', recent: '最近開いた項目', hidden: '非表示' },
  collections: 'コレクション',
  newCollection: '新しいコレクション…',
  savedSearches: '保存した検索',
  saveSearch: 'この検索を保存',
  removeSearch: 'この保存した検索を削除',
  organize: '整理',
  favorite: 'お気に入り',
  addFavorite: 'お気に入りに追加',
  removeFavorite: 'お気に入りから削除',
  hide: 'ライブラリで非表示にする',
  unhide: 'ライブラリに再表示',
  rename: '名前を変更',
  renameCollection: 'コレクション名を変更',
  collectionName: '名前',
  nameTaken: 'この名前のコレクションはすでにあります。',
  hiddenNotice: item => `「${item}」を非表示にしました。ファイルは変更されていません。`,
  deletedNotice: collection => `コレクション「${collection}」を削除しました。ファイルは変更されていません。`,
  undo: '元に戻す',
  saveFailed: '保存できませんでした。ブラウザーのストレージがいっぱいの可能性があります。',
  missing: count =>
    `${count} 件の画像は表示されていません。画像はチャット内にのみあり、そのチャットは最近のチャットに含まれていません。`,
  empty: {
    favorites: { title: 'お気に入りはまだありません', description: '項目のメニューからお気に入りに追加できます。' },
    recent: { title: 'まだ何も開いていません', description: 'ライブラリで開いた項目がここに表示されます。' },
    hidden: { title: '非表示の項目はありません', description: '非表示にした項目は、再表示するまでここに残ります。' },
    collection: { title: 'このコレクションは空です', description: '項目のメニューから追加できます。' },
    allHidden: {
      title: 'すべて非表示です',
      description: '「保存済み」メニューの「非表示」を開くと、項目を再表示できます。'
    }
  }
}

const zh: LibraryKeepCopy = {
  menu: '已保存',
  views: { all: '所有项目', favorites: '收藏', recent: '最近打开', hidden: '已隐藏' },
  collections: '合集',
  newCollection: '新建合集…',
  savedSearches: '已保存的搜索',
  saveSearch: '保存此搜索',
  removeSearch: '移除此已保存的搜索',
  organize: '整理',
  favorite: '收藏',
  addFavorite: '添加到收藏',
  removeFavorite: '从收藏中移除',
  hide: '在资料库中隐藏',
  unhide: '在资料库中重新显示',
  rename: '重命名',
  renameCollection: '重命名合集',
  collectionName: '名称',
  nameTaken: '已有同名合集。',
  hiddenNotice: item => `“${item}”已隐藏。文件未被更改。`,
  deletedNotice: collection => `合集“${collection}”已删除。文件未被更改。`,
  undo: '撤销',
  saveFailed: '无法保存。浏览器存储空间可能已满。',
  missing: count => `有 ${count} 张图片未显示：图片只存在于对话中，而该对话已不在最近的对话之列。`,
  empty: {
    favorites: { title: '还没有收藏', description: '从项目的菜单中将其添加到收藏。' },
    recent: { title: '还没有打开过任何内容', description: '你在资料库中打开的项目会显示在这里。' },
    hidden: { title: '没有隐藏的内容', description: '隐藏的项目会留在这里，直到你重新显示它们。' },
    collection: { title: '此合集为空', description: '从项目的菜单中将其添加到此合集。' },
    allHidden: { title: '所有内容都已隐藏', description: '在“已保存”菜单中打开“已隐藏”，即可重新显示项目。' }
  }
}

const zhHant: LibraryKeepCopy = {
  menu: '已儲存',
  views: { all: '所有項目', favorites: '收藏', recent: '最近開啟', hidden: '已隱藏' },
  collections: '合集',
  newCollection: '新增合集…',
  savedSearches: '已儲存的搜尋',
  saveSearch: '儲存此搜尋',
  removeSearch: '移除此已儲存的搜尋',
  organize: '整理',
  favorite: '收藏',
  addFavorite: '加入收藏',
  removeFavorite: '從收藏中移除',
  hide: '在資料庫中隱藏',
  unhide: '在資料庫中重新顯示',
  rename: '重新命名',
  renameCollection: '重新命名合集',
  collectionName: '名稱',
  nameTaken: '已有同名合集。',
  hiddenNotice: item => `「${item}」已隱藏。檔案未被變更。`,
  deletedNotice: collection => `合集「${collection}」已刪除。檔案未被變更。`,
  undo: '復原',
  saveFailed: '無法儲存。瀏覽器儲存空間可能已滿。',
  missing: count => `有 ${count} 張圖片未顯示：圖片只存在於對話中，而該對話已不在最近的對話之列。`,
  empty: {
    favorites: { title: '還沒有收藏', description: '從項目的選單中將其加入收藏。' },
    recent: { title: '還沒有開啟過任何內容', description: '你在資料庫中開啟的項目會顯示在這裡。' },
    hidden: { title: '沒有隱藏的內容', description: '隱藏的項目會留在這裡，直到你重新顯示它們。' },
    collection: { title: '此合集是空的', description: '從項目的選單中將其加入此合集。' },
    allHidden: { title: '所有內容都已隱藏', description: '在「已儲存」選單中開啟「已隱藏」，即可重新顯示項目。' }
  }
}

const ru: LibraryKeepCopy = {
  menu: 'Сохранённое',
  views: { all: 'Все элементы', favorites: 'Избранное', recent: 'Недавно открытые', hidden: 'Скрытые' },
  collections: 'Коллекции',
  newCollection: 'Новая коллекция…',
  savedSearches: 'Сохранённые поиски',
  saveSearch: 'Сохранить этот поиск',
  removeSearch: 'Удалить этот сохранённый поиск',
  organize: 'Упорядочить',
  favorite: 'В избранном',
  addFavorite: 'Добавить в избранное',
  removeFavorite: 'Убрать из избранного',
  hide: 'Скрыть из библиотеки',
  unhide: 'Снова показать в библиотеке',
  rename: 'Переименовать',
  renameCollection: 'Переименовать коллекцию',
  collectionName: 'Название',
  nameTaken: 'Коллекция с таким названием уже есть.',
  hiddenNotice: item => `«${item}» скрыто. Файл не изменён.`,
  deletedNotice: collection => `Коллекция «${collection}» удалена. Файлы не изменены.`,
  undo: 'Отменить',
  saveFailed: 'Не удалось сохранить. Возможно, хранилище браузера заполнено.',
  missing: count => `Не показано изображений: ${count}. Они есть только в чатах, которых уже нет среди недавних.`,
  empty: {
    favorites: { title: 'В избранном пока пусто', description: 'Добавьте элемент в избранное через его меню.' },
    recent: { title: 'Пока ничего не открыто', description: 'Здесь появятся элементы, открытые в библиотеке.' },
    hidden: {
      title: 'Ничего не скрыто',
      description: 'Скрытые элементы остаются здесь, пока вы не покажете их снова.'
    },
    collection: { title: 'Коллекция пуста', description: 'Добавьте в неё элемент через его меню.' },
    allHidden: {
      title: 'Всё скрыто',
      description: 'Откройте «Скрытые» в меню «Сохранённое», чтобы снова показать элементы.'
    }
  }
}

const ar: LibraryKeepCopy = {
  menu: 'المحفوظات',
  views: { all: 'كل العناصر', favorites: 'المفضلة', recent: 'المفتوحة مؤخرًا', hidden: 'المخفية' },
  collections: 'المجموعات',
  newCollection: 'مجموعة جديدة…',
  savedSearches: 'عمليات البحث المحفوظة',
  saveSearch: 'حفظ هذا البحث',
  removeSearch: 'إزالة هذا البحث المحفوظ',
  organize: 'تنظيم',
  favorite: 'مفضّل',
  addFavorite: 'إضافة إلى المفضلة',
  removeFavorite: 'إزالة من المفضلة',
  hide: 'إخفاء من المكتبة',
  unhide: 'إظهار في المكتبة مجددًا',
  rename: 'إعادة تسمية',
  renameCollection: 'إعادة تسمية المجموعة',
  collectionName: 'الاسم',
  nameTaken: 'لديك مجموعة بهذا الاسم بالفعل.',
  hiddenNotice: item => `أُخفي «${item}». لم يتغيّر الملف.`,
  deletedNotice: collection => `حُذفت المجموعة «${collection}». لم تتغيّر أي ملفات.`,
  undo: 'تراجع',
  saveFailed: 'تعذّر الحفظ. قد تكون مساحة تخزين المتصفح ممتلئة.',
  missing: count =>
    `عدد الصور غير المعروضة: ${count}. توجد هذه الصور في محادثاتها فقط، ولم تعد تلك المحادثات ضمن الأخيرة.`,
  empty: {
    favorites: { title: 'لا توجد مفضلات بعد', description: 'أضف عنصرًا إلى المفضلة من قائمته.' },
    recent: { title: 'لم يُفتح شيء بعد', description: 'تظهر هنا العناصر التي تفتحها في المكتبة.' },
    hidden: { title: 'لا شيء مخفي', description: 'تبقى العناصر المخفية هنا حتى تُظهرها مجددًا.' },
    collection: { title: 'هذه المجموعة فارغة', description: 'أضف إليها عنصرًا من قائمته.' },
    allHidden: { title: 'كل شيء مخفي', description: 'افتح «المخفية» من قائمة «المحفوظات» لإظهار العناصر مجددًا.' }
  }
}

const cs: LibraryKeepCopy = {
  menu: 'Uložené',
  views: { all: 'Všechny položky', favorites: 'Oblíbené', recent: 'Nedávno otevřené', hidden: 'Skryté' },
  collections: 'Kolekce',
  newCollection: 'Nová kolekce…',
  savedSearches: 'Uložená hledání',
  saveSearch: 'Uložit toto hledání',
  removeSearch: 'Odebrat toto uložené hledání',
  organize: 'Uspořádat',
  favorite: 'Oblíbená položka',
  addFavorite: 'Přidat do oblíbených',
  removeFavorite: 'Odebrat z oblíbených',
  hide: 'Skrýt v knihovně',
  unhide: 'Znovu zobrazit v knihovně',
  rename: 'Přejmenovat',
  renameCollection: 'Přejmenovat kolekci',
  collectionName: 'Název',
  nameTaken: 'Kolekci s tímto názvem už máte.',
  hiddenNotice: item => `Položka „${item}“ je skrytá. Soubor se nezměnil.`,
  deletedNotice: collection => `Kolekce „${collection}“ byla smazána. Žádné soubory se nezměnily.`,
  undo: 'Vrátit zpět',
  saveFailed: 'Změnu se nepodařilo uložit. Úložiště prohlížeče je možná plné.',
  missing: count =>
    count === 1
      ? `Nezobrazuje se ${count} obrázek. Je uložený jen v chatu, který už není mezi nedávnými.`
      : `${count >= 2 && count <= 4 ? `Nezobrazují se ${count} obrázky` : `Nezobrazuje se ${count} obrázků`}. Jsou uložené jen v chatech, které už nejsou mezi nedávnými.`,
  empty: {
    favorites: { title: 'Zatím nic v oblíbených', description: 'Položku přidáte do oblíbených z její nabídky.' },
    recent: { title: 'Zatím jste nic neotevřeli', description: 'Zde se zobrazí položky, které otevřete v knihovně.' },
    hidden: { title: 'Nic není skryté', description: 'Skryté položky tu zůstanou, dokud je znovu nezobrazíte.' },
    collection: { title: 'Tato kolekce je prázdná', description: 'Položku do ní přidáte z nabídky dané položky.' },
    allHidden: { title: 'Vše je skryté', description: 'Položky znovu zobrazíte v nabídce Uložené → Skryté.' }
  }
}

const COPY: Record<BundledLocale, LibraryKeepCopy> = { en, fr, de, es, ja, zh, 'zh-hant': zhHant, ru, ar, cs }

export const libraryKeepCopy = redesignCopy('libraryKeep', COPY)

export function useLibraryKeepCopy(): LibraryKeepCopy {
  return libraryKeepCopy(useI18n().locale)
}
