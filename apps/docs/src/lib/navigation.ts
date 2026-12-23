import type { loader } from 'fumadocs-core/source';
import type { docs } from '../../.source/dynamic';
import { navigationLabel } from './navigation-data.ts';

type DocsLoader = typeof loader<ReturnType<typeof docs.toFumadocsSource>>;

export const navigation = {
  generateFallback: false,
  transformers: [{
    file(node, path) {
      if (node.external) return { ...node, name: navigationLabel(String(node.name), this.locale) };

      // A document can only belong to one folder. Inline aliases need its localized URL and label too.
      const target = path ?? this.builder.resolveFlattenPath(node.url.slice(1), 'page');
      const file = this.storage.read(target);
      if (file?.format !== 'page') throw new Error(`Missing sidebar document: ${target}`);
      return {
        ...node,
        name: file.data.sidebar_label ?? file.data.title,
        url: this.options.url(file.slugs, this.locale),
      };
    },
    folder(node, _path, metaPath) {
      const meta = metaPath && this.storage.read(metaPath);
      if (meta && meta.format === 'meta') {
        const { pages, pagesIndex } = meta.data;
        if ((pages && pages.length !== node.children.length) || (pagesIndex && !node.index)) {
          throw new Error(`Missing or duplicate sidebar entry in ${metaPath}: ${pagesIndex ?? ''} ${pages?.join(', ')}`);
        }
      }
      return { ...node, name: navigationLabel(String(node.name), this.locale) };
    },
  }],
} satisfies Parameters<DocsLoader>[0]['pageTree'];
