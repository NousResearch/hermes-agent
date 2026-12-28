import { fetchJSON } from "./api";

const serverPath = (name: string) => `/api/mcp/servers/${encodeURIComponent(name)}`;

/** After a failed new sign-in, whether the previous one is still stored. */
export async function hasStoredMcpSignIn(name: string): Promise<boolean> {
  try {
    const result = await fetchJSON<{ stored?: boolean }>(`${serverPath(name)}/auth`);
    return result.stored === true;
  } catch {
    return false;
  }
}

export const signOutMcpServer = (name: string) =>
  fetchJSON<{ ok: boolean }>(`${serverPath(name)}/sign-out`, { method: "POST" });
