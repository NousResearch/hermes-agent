import { Suspense } from 'react';
import { SearchPage } from '@/components/search-page';
import { CatalogShell } from '@/components/site-shell';
import { catalogAlternates } from '@/lib/catalog-routes';
import { routeLocale } from '@/lib/i18n';
import type { Locale } from '@/lib/urls';

const COPY: Record<Locale, { title: string; description: string; heading: string }> = {
  en: { title: 'Search', description: 'Search the Hermes Agent documentation.', heading: 'Search the documentation' },
  'zh-Hans': { title: '搜索', description: '搜索 Hermes Agent 文档。', heading: '在文档中搜索' },
  ja: { title: '検索', description: 'Hermes Agent のドキュメントを検索します。', heading: 'ドキュメントを検索' },
};

interface Props { params: Promise<{ lang: string }> }

export async function generateMetadata({ params }: Props) {
  const lang = routeLocale((await params).lang);
  return {
    alternates: catalogAlternates('/search', lang),
    title: COPY[lang].title,
    description: COPY[lang].description,
  };
}

export default async function Page({ params }: Props) {
  const lang = routeLocale((await params).lang);
  return (
    <CatalogShell locale={lang}>
      <section className="mx-auto w-full max-w-3xl px-4 py-10 sm:px-6">
        <h1 className="text-3xl font-semibold text-fd-foreground">
          {COPY[lang].heading}
        </h1>
        <Suspense fallback={null}>
          <SearchPage locale={lang} />
        </Suspense>
      </section>
    </CatalogShell>
  );
}