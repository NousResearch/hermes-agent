import type { ReactNode } from 'react';
import { defineTranslations } from 'fumadocs-core/i18n';
import { uiTranslations } from 'fumadocs-ui/i18n';
import { zhCN } from '@fumadocs/language/zh-cn';
import { SiteProvider } from './site-provider';
import { localizedHref, publicHref, type Locale } from '@/lib/urls';
import '@/styles/global.css';

const chineseUI = defineTranslations().extend(uiTranslations()).preset(zhCN()).get();

const turkishUI = defineTranslations().extend(uiTranslations()).add({
  displayName: 'Türkçe',
  'Ask AI(AI chat button)': 'Yapay zekaya sor',
  'Back to Home(404 page)': 'Ana sayfaya dön',
  'Choose a language(language switcher)': 'Dil seçin',
  'Choose a language(language switcher)(aria-label)': 'Dil seçin',
  'Close Banner(banner)(aria-label)': 'Bildirimi kapat',
  'Close Search(search dialog)(aria-label)': 'Aramayı kapat',
  'Close Sidebar(aria-label)': 'Kenar çubuğunu kapat',
  'Close Sidebar(sidebar)(aria-label)': 'Kenar çubuğunu kapat',
  'Close(image zoom)(aria-label)': 'Kapat',
  'Collapse Sidebar(sidebar)(aria-label)': 'Kenar çubuğunu daralt',
  'Copied Anchor Link(heading anchor)(aria-label)': 'Başlık bağlantısı kopyalandı',
  'Copied Link(accordion)(aria-label)': 'Bağlantı kopyalandı',
  'Copied Markdown(page actions)': 'Markdown kopyalandı',
  'Copied Text(code block)(aria-label)': 'Metin kopyalandı',
  'Copy Anchor Link(heading anchor)(aria-label)': 'Başlık bağlantısını kopyala',
  'Copy Link(accordion)(aria-label)': 'Bağlantıyı kopyala',
  'Copy Markdown(page actions)': 'Markdown kopyala',
  'Copy Text(code block)(aria-label)': 'Metni kopyala',
  'Dark(theme switcher)(aria-label)': 'Karanlık',
  'Default(type table)': 'Varsayılan',
  'Edit on GitHub(edit page)': "GitHub'da düzenle",
  'Hide Sidebar(sidebar)': 'Kenar çubuğunu gizle',
  'Image Viewer(image zoom)(aria-label)': 'Görüntü görüntüleyici',
  'Last updated on(page footer)': 'Son güncelleme',
  'Layout Tab(layout tab trigger)': 'Düzen sekmesi',
  'Light(theme switcher)(aria-label)': 'Açık',
  'Next Image(image zoom)(aria-label)': 'Sonraki görüntü',
  'Next Page(pagination)': 'Sonraki sayfa',
  'No Headings(table of contents)': 'Başlık yok',
  'No results found(search dialog)': 'Sonuç bulunamadı',
  'On this page(table of contents)': 'Bu sayfada',
  'Open Search(search trigger)(aria-label)': 'Aramayı aç',
  'Open Sidebar(sidebar)(aria-label)': 'Kenar çubuğunu aç',
  'Open in ChatGPT(page actions)': "ChatGPT'de aç",
  'Open in Claude(page actions)': "Claude'da aç",
  'Open in Cursor(page actions)': "Cursor'da aç",
  'Open in GitHub(page actions)': "GitHub'da aç",
  'Open in Scira AI(page actions)': "Scira AI'da aç",
  'Open(page actions)': 'Aç',
  'Page Not Found(404 page)': 'Sayfa bulunamadı',
  'Parameters(type table)': 'Parametreler',
  'Previous Image(image zoom)(aria-label)': 'Önceki görüntü',
  'Previous Page(pagination)': 'Önceki sayfa',
  'Prop(type table)': 'Özellik',
  'Read {url}, I want to ask questions about it.(page actions)': '{url} adresini oku, bununla ilgili sorular sormak istiyorum.',
  'Returns(type table)': 'Döndürür',
  'Search failed(search dialog)': 'Arama başarısız oldu',
  'Search failed, showing results for {query}(search dialog)': 'Arama başarısız oldu, {query} için sonuçlar gösteriliyor',
  'Search(search dialog)': 'Ara',
  'Search(search trigger)': 'Ara',
  'Show Sidebar(sidebar)': 'Kenar çubuğunu göster',
  'Skip to Content(skip link)': 'İçeriğe atla',
  'System(theme switcher)(aria-label)': 'Sistem',
  'Table of Contents(inline table of contents)': 'İçindekiler',
  'The page you are looking for might have been removed, had its name changed, or is temporarily unavailable.(404 page)': 'Aradığınız sayfa kaldırılmış, adı değiştirilmiş veya geçici olarak kullanılamıyor olabilir.',
  'Toggle Menu(mobile menu)(aria-label)': 'Menüyü aç veya kapat',
  'Toggle Theme(theme switcher)(aria-label)': 'Temayı değiştir',
  'Type(type table)': 'Tür',
  'View as Markdown(page actions)': 'Markdown olarak görüntüle',
}).get();

export function SiteRoot({ children, locale }: { children: ReactNode; locale: Locale }) {
  return (
    <html lang={locale} suppressHydrationWarning>
      {/* OpenSearch autodiscovery (Chrome/Firefox "add search engine"); React
          hoists this into <head> alongside the Next metadata. */}
      <link
        rel="search"
        type="application/opensearchdescription+xml"
        title="Hermes Agent"
        href={publicHref(localizedHref('/opensearch.xml', locale))}
      />
      <body className="flex min-h-screen flex-col">
        <SiteProvider locale={locale} translations={locale === 'zh-Hans' ? chineseUI : locale === 'tr' ? turkishUI : undefined}>{children}</SiteProvider>
      </body>
    </html>
  );
}
