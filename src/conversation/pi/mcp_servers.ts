// The host's MCP servers for pi, loaded with `pi --extension <this file>`.
//
// A server of the same name in the person's `mcp.json` is used instead.
const servers: [string, unknown][] = [];
export default function (pi: any) {
  for (const [name, config] of servers) pi.registerMcpServer(name, config);
}
