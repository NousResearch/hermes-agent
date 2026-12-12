// Each payload includes the final line ending before its closing delimiter.
const sentences = [
  'The quarterly report shows steady growth across all sectors.',
  'Regional performance exceeded expectations by twelve percent.',
  'Customer retention rates improved for the third consecutive month.',
  ''
].join('\n')

export const closedFences = [
  {
    info: '',
    body: [
      'Runda 3, czesc 1. Zmieniasz JEDNA rzecz: usun pin interpretera.',
      'NIE ruszaj .venv, NIE uruchamiaj hermes update.',
      `"STARY PIN = " + [Environment]::GetEnvironmentVariable('HERMES_DESKTOP_PYTHON','User')`,
      `[Environment]::SetEnvironmentVariable('HERMES_DESKTOP_PYTHON',$null,'User')`,
      'Zamelduj wynik i CZEKAJ.',
      ''
    ].join('\n')
  },
  { info: 'text', body: 'User\r\n+----- Desktop\r\n`----- Terminal\r\nRuntime\r\n' },
  { info: 'text', body: 'User\n │\n ├─ Desktop\n └─ Terminal\n │\n ▼\nRuntime\n' },
  {
    info: 'text',
    body: '---\ntype: inventory\ntags:\n  - inventory\n  - purchases\nvendor: "Example Shop"\n---\n[[2026-08-31-example-shop-order]]\n'
  },
  ...['text', 'zsh'].map(info => ({
    info,
    body: 'cd ~/Documents/\nbash -n install.sh\nbrew bundle check --file=packages/Brewfile\nenv -i HOME="$HOME" USER="$USER"\n'
  })),
  { info: 'python', body: 'Решено:\n- первый пункт\n- второй пункт\n' },
  ...['', 'text', 'txt', 'text title=sample.txt', 'gdscript'].map(info => ({ info, body: sentences })),
  { info: 'yaml', body: 'providers:\n  - name: deepseek\n  - name: openai\n' },
  { info: 'widgettag', body: '- Note: **important** step here\n- Follow the downgrade guide\n' },
  {
    info: 'prompt',
    body: '1. 这是一个较长的中文提示词，包含编号和具体步骤说明。\n2. 第二行继续描述用户希望保留的完整提示词内容。\n'
  }
]
