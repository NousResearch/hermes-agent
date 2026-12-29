import { remarkLLMs, type LLMsOptions } from 'fumadocs-core/mdx-plugins/remark-llms';
import { replaceSource, type Replacement } from 'fumadocs-core/mdx-plugins/stringifier';
import type { Nodes, Root } from 'mdast';
import type { Plugin } from 'unified';
import { visit } from 'unist-util-visit';
import { documentSlugs } from './content.mjs';
import { documentHref } from './document-href.ts';
import translations from './fragment-translations.json' with { type: 'json' };
import { canonicalUrl, LOCALES, type Locale } from './urls.ts';

// Fumadocs stringifies the authored source, not the URLs resolved for HTML.
export const remarkMarkdownSource: Plugin<[LLMsOptions], Root> = (options) => (tree, file) => {
  const parts = file.path?.split(/[\\/]/) ?? [];
  const language = LOCALES.find((locale) => parts.includes(locale)) ?? 'en';
  const filename = parts.slice(parts.lastIndexOf(language) + 1).join('/');
  const { frontmatter } = file.data;
  const slug = frontmatter instanceof Object && 'slug' in frontmatter ? frontmatter.slug : undefined;
  const pathname = '/' + documentSlugs(filename, slug).join('/');
  const fallbackLinks = new Map<Nodes, Replacement>();

  function published(href: string, locale: Locale) {
    if (!/^(?:#|\/(?!\/))/.test(href)) return href;
    const target = documentHref(href, locale, pathname, translations);
    return target.startsWith('#') ? target : canonicalUrl(target);
  }

  function link(node: Nodes, href: string, render: (url: string) => Replacement) {
    const url = published(href, language);
    if (node.type !== 'link' || url !== href) replaceSource(file, node, render(url));
    if (language === 'en') {
      const zh = published(href, 'zh-Hans');
      if (zh !== url) fallbackLinks.set(node, render(zh));
    }
  }

  visit(tree, (node) => {
    if (node.type === 'link') {
      link(node, node.url, (url) => (s) => `[${s.inner(node)}](${url})`);
    } else if (node.type === 'image' && node.url.startsWith('/')) {
      replaceSource(file, node, `![${node.alt ?? ''}](${canonicalUrl(node.url)})`);
    } else if (node.type === 'mdxJsxFlowElement' || node.type === 'mdxJsxTextElement') {
      if (node.name === 'CalloutContainer') {
        replaceSource(file, node, (s) => s.stringify(node)
          .replace(/^:::(\w+)(?:\[(.*)\])?[^\n]*/, (_, kind, title) => `**${kind[0].toUpperCase() + kind.slice(1)}${title ? ` — ${title}` : ''}**\n`)
          .replace(/\n *:::\s*$/, ''));
      } else if (node.name === 'UserStoriesCollage' || node.name === 'AutomationBlueprintsCatalog') {
        replaceSource(file, node, '');
      } else {
        const attr = (key: string) => {
          const value = node.attributes.find((a) => a.type === 'mdxJsxAttribute' && a.name === key)?.value;
          return value instanceof Object ? '' : value ?? '';
        };
        const href = attr('href');
        const src = attr('src');
        if (!href && !src) return;
        const title = attr('alt') || attr('title') || node.name;
        link(node, src ? canonicalUrl(src) : href, (url) => (s) =>
          `${node.name === 'img' ? '!' : ''}[${s.inner(node).trim() || title}](${url})`);
      }
    }
  });

  remarkLLMs(options)(tree, file, () => {});
  if (fallbackLinks.size) {
    for (const [node, replacement] of fallbackLinks) replaceSource(file, node, replacement);
    remarkLLMs({ ...options, as: '_markdownZh' })(tree, file, () => {});
  }
};
