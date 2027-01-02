import { llms } from 'fumadocs-core/source/llms';
import { z } from 'zod';
import { FALLBACK_EXPORTS } from './fallback-markdown';
import { source, type DocPage } from './source';
import { canonicalUrl, toLocale } from './urls';

const fallbackMarkdown = z.string().optional();

export async function renderPage(page: DocPage) {
  const locale = toLocale(page.locale);
  const translated = locale === 'en'
    ? undefined
    : fallbackMarkdown.parse((await page.data.load())._exports[FALLBACK_EXPORTS[locale]]);
  const body = translated ?? await page.data.getText('processed');
  const title = page.data.hasH1 ? '' : `# ${page.data.title}\n\n`;
  return `${title}${body.trimEnd() || page.data.description || ''}\n\nSource: ${canonicalUrl(page.url)}\n`;
}

export const markdown = llms(source, { renderPage });
