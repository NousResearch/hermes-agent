import * as fs from 'node:fs'

/**
 * Stage a PowerShell helper shipped in the package by writing its bytes, never with `fs.copyFile`.
 *
 * `copyFile` is CopyFileW, which carries the source's file attributes onto the destination. An
 * installed MSIX can hand `resources\` the NTFS EFS `Encrypted` attribute (#168070), and Windows 11
 * Home cannot create an encrypted file: there the copy fails with ERROR_ENCRYPTION_FAILED, which
 * libuv reports as `UNKNOWN: unknown error, copyfile`. Reading and writing the bytes leaves the
 * staged copy unencrypted, which is all PowerShell needs from it.
 */
export async function copyScriptBytes(source: string, destination: string): Promise<void> {
  await fs.promises.writeFile(destination, await fs.promises.readFile(source))
}
