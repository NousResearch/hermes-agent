import { Suspense } from 'react';
import { SearchPage } from '@/components/search-page';
import { CatalogShell } from '@/components/site-shell';
import { catalogAlternates } from '@/lib/catalog-routes';
import { routeLocale } from '@/lib/i18n';

interface Props { params: Promise<{ lang: string }> }

export async function generateMetadata({ params }: Props) {
  const lang = routeLocale((await params).lang);
  const titles = { en: 'Search', 'zh-Hans': '搜索', tr: 'Ara' } as const;
  const descriptions = {
    en: 'Search the Hermes Agent documentation.',
    'zh-Hans': '搜索 Hermes Agent 文档。',
    tr: 'Hermes Agent belgelerinde arama yapın.',
  } as const;
  return {
    alternates: catalogAlternates('/search', lang),
    title: titles[lang],
    description: descriptions[lang],
  };
}

export default async function Page({ params }: Props) {
  const lang = routeLocale((await params).lang);
  const headings = { en: 'Search the documentation', 'zh-Hans': '在文档中搜索', tr: 'Belgelerde arayın' } as const;
  return (
    <CatalogShell locale={lang}>
      <section className="mx-auto w-full max-w-3xl px-4 py-10 sm:px-6">
        <h1 className="text-3xl font-semibold text-fd-foreground">
          {headings[lang]}
        </h1>
        <Suspense fallback={null}>
          <SearchPage locale={lang} />
        </Suspense>
      </section>
    </CatalogShell>
  );
}