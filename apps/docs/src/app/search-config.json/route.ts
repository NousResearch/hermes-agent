import { publicSearchConfig } from '@/lib/search';

export const dynamic = 'force-static';

export function GET() {
  return Response.json(publicSearchConfig());
}
