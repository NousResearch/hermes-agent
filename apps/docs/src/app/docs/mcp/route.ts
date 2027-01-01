import { createMcpHandler, McpServer } from '@modelcontextprotocol/server';
import { registerSearchTool, registerSourceTools } from 'fumadocs-core/mcp';
import type { SearchServer } from 'fumadocs-core/search/server';
import { i18n } from '@/lib/i18n';
import { markdown } from '@/lib/markdown';
import { publicSearchConfig } from '@/lib/search';
import { fumadocsSearch } from '@/lib/search-client';
import { source } from '@/lib/source';
import { canonicalUrl } from '@/lib/urls';

const pages = source.getPages();
const paths = new Map(pages.map((page) => [canonicalUrl(page.url), page.url]));
const docs: typeof source = {
  ...source,
  getPageByUrl(url, language) {
    const [path] = url.split('#');
    return source.getPageByUrl(paths.get(path) ?? path, language);
  },
};
const index = pages.map((page) => markdown.indexNode({ type: 'page', name: page.data.title, url: page.url })).join('\n');
const search: SearchServer = {
  async search(query, { locale = i18n.defaultLanguage } = {}) {
    const language = i18n.languages.find((lang) => lang === locale);
    if (!language || !query.trim()) return [];
    const { hits } = await fumadocsSearch.page(query, language, 0);
    return hits.map(({ id, href, title, breadcrumb, content }) => ({
      id, url: href, type: 'text', content,
      breadcrumbs: breadcrumb ? [breadcrumb, title] : [title],
    }));
  },
  export: async () => publicSearchConfig(),
};

const handler = createMcpHandler(() => {
  const server = new McpServer({ name: 'hermes-agent-docs', version: '1.0.0' });
  registerSourceTools(server, docs, { ...markdown, index: () => index });
  registerSearchTool(server, search);
  return server;
});

// Browsers following old article links use GET; MCP clients send JSON-RPC via POST.
export function GET(request: Request) {
  if (request.headers.get('accept')?.includes('text/html')) {
    return Response.redirect(canonicalUrl('/user-guide/features/mcp'), 301);
  }
  return new Response(null, { status: 405, headers: { Allow: 'POST' } });
}

export function POST(request: Request) {
  return handler.fetch(request);
}
