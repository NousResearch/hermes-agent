import { fileURLToPath } from 'node:url'

import { createServer } from 'vite'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

/** Serves `src/test/<name>.fixture.tsx` through the app's own Vite config, as a page at
 *  `/<name>-test` on a free loopback port, with the app's browser-host `<html>` attributes. */
export async function serveWebappFixture(name: string): Promise<{ close: () => Promise<void>; url: string }> {
  const route = `/${name}-test`

  const server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/${name}`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: `${name}-fixture`,
        configureServer(vite) {
          vite.middlewares.use(route, async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  route,
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%;overflow:hidden"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/${name}.fixture.tsx"></script></body></html>`
                )
              )
            } catch (error) {
              next(error)
            }
          })
        }
      }
    ]
  })

  await server.listen()

  return { close: () => server.close(), url: `${server.resolvedUrls!.local[0]}${route.slice(1)}` }
}
