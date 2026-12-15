import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { createUiTestProjects, discoverJsdomTsFiles } from '../../vitest.config'

const VITEST_JSDOM_DIRECTIVE = `@${'vitest-environment'} jsdom`
const JEST_JSDOM_DIRECTIVE = `@${'jest-environment'} jsdom`
const VITEST_NODE_DIRECTIVE = `@${'vitest-environment'} node`

const tempRoots: string[] = []

function makeTempDesktopRoot(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'vitest-config-discovery-'))
  tempRoots.push(root)
  fs.mkdirSync(path.join(root, 'src'), { recursive: true })
  return root
}

function writeTestFile(root: string, relPath: string, content: string): void {
  const abs = path.join(root, relPath)
  fs.mkdirSync(path.dirname(abs), { recursive: true })
  fs.writeFileSync(abs, content, 'utf8')
}

afterEach(() => {
  while (tempRoots.length > 0) {
    const dir = tempRoots.pop()
    if (dir) {
      fs.rmSync(dir, { force: true, recursive: true })
    }
  }
})

describe('discoverJsdomTsFiles', () => {
  it('classifies .test.ts files with a >2.8 KiB header before a jsdom directive into ui, not ui-node', () => {
    const root = makeTempDesktopRoot()
    const longLicenseHeader = `/*\n${' * Licensed under the MIT License. '.repeat(90)}\n */\n`
    expect(Buffer.byteLength(longLicenseHeader, 'utf8')).toBeGreaterThan(2800)

    const vitestJsdomFile = 'src/long-header-vitest.test.ts'
    const jestJsdomFile = 'src/nested/long-header-jest.test.ts'
    const plainNodeFile = 'src/pure-node.test.ts'
    const explicitNodeFile = 'src/explicit-node.test.ts'
    const tsxFile = 'src/component.test.tsx'

    writeTestFile(root, vitestJsdomFile, `${longLicenseHeader}// ${VITEST_JSDOM_DIRECTIVE}\nexport {}\n`)
    writeTestFile(root, jestJsdomFile, `${longLicenseHeader}/**\n * ${JEST_JSDOM_DIRECTIVE}\n */\nexport {}\n`)
    writeTestFile(root, plainNodeFile, 'export const pure = true\n')
    writeTestFile(root, explicitNodeFile, `// ${VITEST_NODE_DIRECTIVE}\nexport const explicit = true\n`)
    writeTestFile(root, tsxFile, `// ${VITEST_JSDOM_DIRECTIVE}\nexport {}\n`)

    const discovered = discoverJsdomTsFiles(root)
    expect(discovered).toEqual([vitestJsdomFile, jestJsdomFile])

    const [uiProject, uiNodeProject] = createUiTestProjects(root)
    const uiInclude = uiProject.test?.include ?? []
    const uiNodeExclude = uiNodeProject.test?.exclude ?? []

    expect(uiInclude).toContain(vitestJsdomFile)
    expect(uiInclude).toContain(jestJsdomFile)
    expect(uiInclude).not.toContain(plainNodeFile)
    expect(uiInclude).not.toContain(explicitNodeFile)

    expect(uiNodeExclude).toContain(vitestJsdomFile)
    expect(uiNodeExclude).toContain(jestJsdomFile)
    expect(uiNodeExclude).not.toContain(plainNodeFile)
    expect(uiNodeExclude).not.toContain(explicitNodeFile)
  })
})
