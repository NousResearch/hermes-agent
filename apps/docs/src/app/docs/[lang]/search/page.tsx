import { Suspense } from 'react';
import { SearchPage } from '@/components/search-page';
import { CatalogShell } from '@/components/site-shell';
import { catalogAlternates } from '@/lib/catalog-routes';
import { routeLocale } from '@/lib/i18n';

interface Props { params: Promise<{ lang: string }> }

export async function generateMetadata({ params }: Props) {
  const lang = routeLocale((await params).lang);
  return {
    alternates: catalogAlternates('/search', lang),
    title: lang === 'en' ? 'Search' : '搜索',
    description: lang === 'en' ? 'Search the Hermes Agent documentation.' : '搜索 Hermes Agent 文档。',
  };
}

export default async function Page({ params }: Props) {
  const lang = routeLocale((await params).lang);
  return (
    <CatalogShell locale={lang}>
      <section className="mx-auto w-full max-w-3xl px-4 py-10 sm:px-6">
        <h1 className="text-3xl font-semibold text-fd-foreground">
          {lang === 'en' ? 'Search the documentation' : '在文档中搜索'}
        </h1>
        <Suspense fallback={null}>
          <SearchPage locale={lang} />
        </Suspense>
      </section>
    </CatalogShell>
  );
}