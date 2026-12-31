import { llms } from 'fumadocs-core/source/llms';
import { markdown, renderPage } from './markdown';
import { source, type DocPage } from './source';
import { canonicalUrl } from './urls';

// Keep the introductory guides first even when a reader truncates the full text.
const sections = [
  {
    title: 'Getting Started', prefix: 'getting-started',
    first: [
      'getting-started/installation', 'getting-started/quickstart', 'getting-started/learning-path',
      'getting-started/updating', 'getting-started/nix-setup',
    ],
  },
  {
    title: 'Using Hermes', prefix: 'user-guide',
    first: [
      'user-guide/cli', 'user-guide/tui', 'user-guide/configuration', 'user-guide/configuring-models',
      'user-guide/sessions', 'user-guide/profiles', 'user-guide/git-worktrees', 'user-guide/docker',
      'user-guide/security', 'user-guide/checkpoints-and-rollback',
    ],
  },
  {
    title: 'Core Features', prefix: 'user-guide/features',
    first: [
      'user-guide/features/overview', 'user-guide/features/tools', 'user-guide/features/skills',
      'user-guide/features/curator', 'user-guide/features/memory', 'user-guide/features/memory-providers',
      'user-guide/features/context-files', 'user-guide/features/context-references',
      'user-guide/features/personality', 'user-guide/features/plugins',
      'user-guide/features/built-in-plugins',
    ],
  },
  {
    title: 'Automation', prefix: '',
    first: [
      'user-guide/features/cron', 'user-guide/features/delegation', 'user-guide/features/kanban',
      'user-guide/features/kanban-tutorial', 'user-guide/features/goals',
      'user-guide/features/code-execution', 'user-guide/features/hooks',
      'user-guide/features/batch-processing',
    ],
  },
  {
    title: 'Media & Web', prefix: '',
    first: [
      'user-guide/features/voice-mode', 'user-guide/features/browser', 'user-guide/features/vision',
      'user-guide/features/image-generation', 'user-guide/features/tts',
    ],
  },
  {
    title: 'Messaging Platforms', prefix: 'user-guide/messaging',
    first: [
      'user-guide/messaging', 'user-guide/messaging/telegram', 'user-guide/messaging/discord',
      'user-guide/messaging/slack', 'user-guide/messaging/whatsapp', 'user-guide/messaging/signal',
      'user-guide/messaging/email', 'user-guide/messaging/sms', 'user-guide/messaging/matrix',
      'user-guide/messaging/mattermost', 'user-guide/messaging/homeassistant',
      'user-guide/messaging/webhooks',
    ],
  },
  {
    title: 'Integrations', prefix: 'integrations',
    first: [
      'integrations', 'integrations/providers', 'user-guide/features/mcp', 'user-guide/features/acp',
      'user-guide/features/api-server', 'user-guide/features/honcho',
      'user-guide/features/provider-routing', 'user-guide/features/fallback-providers',
      'user-guide/features/credential-pools',
    ],
  },
  {
    title: 'Guides & Tutorials', prefix: 'guides',
    first: [
      'guides/tips', 'guides/local-llm-on-mac', 'guides/daily-briefing-bot',
      'guides/team-telegram-assistant', 'guides/python-library', 'guides/use-mcp-with-hermes',
      'guides/use-voice-mode-with-hermes', 'guides/use-soul-with-hermes', 'guides/automate-with-cron',
      'guides/work-with-skills', 'guides/delegation-patterns', 'guides/github-pr-review-agent',
    ],
  },
  {
    title: 'Developer Guide', prefix: 'developer-guide',
    first: [
      'developer-guide/contributing', 'developer-guide/architecture', 'developer-guide/agent-loop',
      'developer-guide/prompt-assembly', 'developer-guide/context-compression-and-caching',
      'developer-guide/gateway-internals', 'developer-guide/session-storage',
      'developer-guide/provider-runtime',
      'developer-guide/plugins/sdk-guide',
      'developer-guide/adding-tools',
      'developer-guide/adding-providers', 'developer-guide/adding-platform-adapters',
      'developer-guide/creating-skills', 'developer-guide/extending-the-cli',
    ],
  },
  {
    title: 'Reference', prefix: 'reference',
    first: [
      'reference/cli-commands', 'reference/slash-commands', 'reference/profile-commands',
      'reference/environment-variables', 'reference/tools-reference', 'reference/toolsets-reference',
      'reference/mcp-config-reference', 'reference/model-catalog', 'reference/skills-catalog',
      'reference/optional-skills-catalog', 'reference/faq',
    ],
  },
  { title: 'More', prefix: '', first: [] },
];

const promoted = new Set(sections.flatMap(({ first }) => first));
const prefixes = sections.filter((section) => section.prefix).sort((a, b) => b.prefix.length - a.prefix.length);
const bySlug = new Map(source.getPages('en').map((page) => [page.slugs.join('/'), page]));
const remaining = [...bySlug.keys()].sort().filter((slug) => slug && !promoted.has(slug)
  && !/^user-guide\/skills\/(bundled|optional)(\/|$)/.test(slug));
const groups = Map.groupBy(remaining, (slug) =>
  prefixes.find(({ prefix }) => slug === prefix || slug.startsWith(`${prefix}/`))?.title ?? 'More');

function pages(slugs: string[]) {
  return slugs.flatMap((slug) => bySlug.get(slug) ?? []);
}

function entry(page: DocPage) {
  return markdown.indexNode({
    type: 'page', name: page.data.title, description: page.data.description, url: canonicalUrl(page.url),
  });
}

export function docsIndex() {
  return [
    '# Hermes Agent',
    `> ${source.getPage([], 'en')?.data.description}`,
    'Install: `curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash` (Linux, macOS, WSL2)',
    'Repo: https://github.com/NousResearch/hermes-agent',
    `Full text: ${canonicalUrl('/llms-full.txt')}. Append .md to an article URL for Markdown.`,
    ...sections.map(({ title, first }) => {
      const items = pages([...first, ...(groups.get(title) ?? [])]);
      return `## ${title}\n\n${items.map(entry).join('\n')}`;
    }),
  ].join('\n\n') + '\n';
}

export async function docsFull() {
  const corpus = llms({ ...source, getPages: () => pages([...promoted, ...remaining]) }, {
    renderPage: async (page) => `<!-- source: apps/docs/content/${page.path} -->\n${await renderPage(page)}\n---`,
  });
  return `# Hermes Agent — Full Documentation\n\nCanonical site: ${canonicalUrl('/')}\nShort index: ${canonicalUrl('/llms.txt')}\n\n---\n\n${await corpus.full('en')}\n`;
}
