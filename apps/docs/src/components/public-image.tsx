import type { ComponentProps } from 'react';
import { publicHref } from '@/lib/urls';

/** Resolve root-relative public asset paths against DOCS_BASE_PATH in MDX documents. */
export function PublicImage({ src, alt, ...props }: ComponentProps<'img'>) {
  return <img {...props} alt={alt ?? ''} src={typeof src === 'string' && src.startsWith('/') ? publicHref(src) : src} />;
}
