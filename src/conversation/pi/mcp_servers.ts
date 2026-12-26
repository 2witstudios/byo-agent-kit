// The host's MCP servers for pi, loaded with `pi --extension <this file>`.
//
// pi would drop a server whose name the person's `mcp.json` has, without a
// word to the host. So such a server gets a free name, and the host is told.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { CONFIG_DIR_NAME, getAgentDir } from "@earendil-works/pi-coding-agent";

const servers: [string, unknown][] = JSON.parse("[]");

// pi reads `-` as `_` when it compares names.
const plain = (name: string) => name.replace(/-/g, "_");

function configured(file: string): string[] {
  if (!existsSync(file)) return [];
  try {
    return Object.keys(JSON.parse(readFileSync(file, "utf8")).mcpServers ?? {});
  } catch {
    // pi reports a broken file itself, and uses nothing from it.
    return [];
  }
}

export default function (pi: any) {
  const persons = [
    ...configured(join(getAgentDir(), "mcp.json")),
    ...configured(join(process.cwd(), CONFIG_DIR_NAME, "mcp.json")),
  ].map(plain);
  const taken = new Set([...persons, ...servers.map(([name]) => plain(name))]);
  const names: string[] = [];
  const renamed: [string, string][] = [];
  for (const [wanted, config] of servers) {
    let name = wanted;
    if (persons.includes(plain(wanted))) {
      for (let n = 2; taken.has(plain(name)); n++) name = `${wanted}-${n}`;
      taken.add(plain(name));
      renamed.push([wanted, name]);
    }
    names.push(name);
    pi.registerMcpServer(name, config);
  }
  pi.on("session_start", async (_event: any, ctx: any) => {
    ctx.ui.setStatus("byo-agent-kit/mcp-renamed", JSON.stringify(renamed));
  });
  // By now pi has waited for the servers.
  pi.on("agent_start", async (_event: any, ctx: any) => {
    const tools: string[] = pi.getAllTools().map((tool: any) => tool.name);
    const connected = names.map((name) => [
      name,
      tools.some((tool) => tool.startsWith(`mcp__${plain(name)}__`)),
    ]);
    ctx.ui.setStatus("byo-agent-kit/mcp", JSON.stringify(connected));
  });
}
