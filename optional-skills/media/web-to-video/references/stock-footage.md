# Free stock video — direct URLs (Pexels)

- Pexels blocks curl/scrapers with 403 (Cloudflare). Read the page in a real
  browser and pull the mp4 paths from the page's inline JSON state —
  `videos.pexels.com/video-files/…` appears many times in the DOM, not in
  `<video>` tags (those hold only thumbnails).
- Real download files live at
  `https://videos.pexels.com/video-files/{id}/{id}-{size}_{w}_{h}_{fps}fps.mp4`.
  Sizes include `sd_960_540`, `hd_1280_720`, `hd_1920_1080`, `uhd_2732_1440`,
  `uhd_4096_2160`.
- For a montage, pick the ~960-wide file (`sd_960_540` or `hd_1280_720`); avoid
  `uhd_*` (multi-MB per clip).
- `content.pexels.com/aigc-bundle/videos/*.mp4` links are just short
  hover-preview clips, not the real downloads — ignore them.
- Pexels is free/royalty-free; fine for a mock/fun ad, attribute for real
  production use.
- `<video>` tags must be muted + `playsinline` + `loop`, and only `.play()`
  when their scene is live (lazy playback) so several clips don't autoplay
  invisibly at page load.
