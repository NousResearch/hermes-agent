# Winter Mode

Bundled Hermes Desktop plugin: snow in the chat pane, from 1 December to 6 January, every year.

It is **opt-in**. In season a new chat shows one dim snowflake button; nothing is drawn, and no
animation frame is requested, until someone presses it. Running chats stay untouched until snow is
wanted there. Outside the season it renders nothing. **Settings → Plugins → Winter Mode** holds the
two switches and **Snow all year**.

Snow builds up on the composer over about ten minutes. The pointer wipes it away and rolls it into a
ball that can be nudged, dragged, dropped and broken. With reduced motion on, the scene is a still
picture. Colours come from the theme.

## Plugin boundary

`plugin.js` imports only `@hermes/plugin-sdk`, `react` and `react/jsx-runtime`: one `chat.overlay`
contribution and one settings page. It measures the notices in its own pane's composer dock, so they
stay in front of the snow. No network, no files, no access to messages or drafts. The three
switches live in plugin-scoped local storage. The standalone edition is the same file with snow in
new chats on by default.
