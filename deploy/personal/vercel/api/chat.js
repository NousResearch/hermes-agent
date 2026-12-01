export function POST() {
  return Response.json({ error: 'Use the native dashboard via the launcher.' }, { status: 410 });
}

export function GET() {
  return Response.json({ error: 'Use the native dashboard via the launcher.' }, { status: 410 });
}
