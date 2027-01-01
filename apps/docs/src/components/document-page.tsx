import { notFound } from 'next/navigation';
import type { Metadata } from 'next';
import {
  DocsPage, DocsBody, DocsTitle, EditOnGitHub, MarkdownCopyButton, PageLastUpdate, ViewOptionsPopover,
} from 'fumadocs-ui/layouts/docs/page';
import { source } from '@/lib/source';
import { canonicalUrl, LOCALES, type Locale } from '@/lib/urls';
import { documentPageMetadata } from '@/lib/document-metadata';
import { getMDXComponents } from '@/mdx-components';

const OPEN_IN_AI: Record<Locale, string> = { en: 'Open in AI', 'zh-Hans': '在 AI 中打开', ja: 'AI で開く' };

export function documentMetadata(slugs: string[] | undefined, locale: Locale): Metadata {
  const page = source.getPage(slugs, locale);
  if (!page) notFound();
  return documentPageMetadata(page, Object.fromEntries(
    LOCALES.map((language) => [language, source.getPage(page.slugs, language)]),
  ));
}

export async function DocumentPage({ slugs, locale }: { slugs?: string[]; locale: Locale }) {
  const page = source.getPage(slugs, locale);
  if (!page) notFound();
  const content = await page.data.load();
  const Body = content.body;
  const toc = page.data.hide_table_of_contents ? [] : content.toc.filter((item) => item.depth >= 2 && item.depth <= 3);
  const pageUrl = canonicalUrl(page.url);
  const markdownUrl = `${new URL(pageUrl).pathname}${page.slugs.length ? '' : '/index'}.md`;
  const editUrl = `https://github.com/NousResearch/hermes-agent/edit/main/apps/docs/content/${page.path}`;
  return (
    <DocsPage toc={toc} full={page.data.hide_table_of_contents}>
      <div className="flex flex-wrap items-center gap-2">
        <MarkdownCopyButton markdownUrl={markdownUrl} />
        <ViewOptionsPopover markdownUrl={markdownUrl} pageUrl={pageUrl}>
          {OPEN_IN_AI[locale]}
        </ViewOptionsPopover>
      </div>
      {!page.data.hasH1 && !page.data.hide_title && <DocsTitle>{page.data.title}</DocsTitle>}
      {/* The live DocSearch crawler selects `.theme-doc-markdown.markdown` for page content. */}
      <DocsBody className="theme-doc-markdown markdown"><Body components={getMDXComponents()} /></DocsBody>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <EditOnGitHub href={editUrl} />
        {page.data.gitDate && <PageLastUpdate date={new Date(page.data.gitDate)} />}
      </div>
    </DocsPage>
  );
}
