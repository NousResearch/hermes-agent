import type { ScriptLanguage } from './model'

/** Load only the selected language's formatter. Source stays in the editor process. */
export async function formatScript(language: ScriptLanguage, source: string): Promise<string> {
  if (language === 'python') {
    const ruff = await import('@wasm-fmt/ruff_fmt/vite')
    await ruff.default()
    try {
      return ruff.format(source, 'workflow.py')
    } catch (error) {
      // The WASM binding throws a string for parser errors.
      throw new Error(String(error))
    }
  }

  const [prettier, babel, estree] = await Promise.all([
    import('prettier/standalone'),
    import('prettier/plugins/babel'),
    import('prettier/plugins/estree')
  ])
  return prettier.format(source, { parser: 'babel', plugins: [babel, estree] })
}
