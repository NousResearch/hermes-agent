import { replaceSource } from 'fumadocs-core/mdx-plugins/stringifier';
import type { Root } from 'mdast';
import type { Plugin } from 'unified';
import { visit } from 'unist-util-visit';
import { documentSlugs } from './content.mjs';
import { documentHref } from './document-href.ts';
import translations from './fragment-translations.json' with { type: 'json' };
import { canonicalUrl } from './urls.ts';

// Fumadocs stringifies the authored source, not the URLs resolved for HTML.
export const remarkMarkdownSource: Plugin<[], Root> = () => (tree, file) => {
  const parts = file.path?.split(/[\\/]/) ?? [];
  const locale = parts.includes('zh-Hans') ? 'zh-Hans' : 'en';
  const filename = parts.slice(parts.lastIndexOf(locale) + 1).join('/');
  const { frontmatter } = file.data;
  const slug = frontmatter instanceof Object && 'slug' in frontmatter ? frontmatter.slug : undefined;
  const pathname = '/' + documentSlugs(filename, slug).join('/');
  function published(href: string) {
    if (!/^(?:#|\/(?!\/))/.test(href)) return href;
    const target = documentHref(href, locale, pathname, translations);
    return target.startsWith('#') ? target : canonicalUrl(target);
  }

  visit(tree, (node) => {
    if (node.type === 'link') {
      const url = published(node.url);
      if (url !== node.url) replaceSource(file, node, (s) => `[${s.inner(node)}](${url})`);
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
        const url = src ? canonicalUrl(src) : published(href);
        const title = attr('alt') || attr('title') || node.name;
        replaceSource(file, node, (s) => `${node.name === 'img' ? '!' : ''}[${s.inner(node).trim() || title}](${url})`);
      }
    }
  });
};
