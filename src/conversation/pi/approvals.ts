// Approvals for pi, loaded with `pi --extension <this file>`.
//
// pi runs every tool without asking. This asks the program on the other end of
// `pi --mode rpc` before each one. The program decides what needs a person: this
// file holds no policy, so every tool call is reported. A call that gets no
// answer, or runs where nobody can answer, is blocked.
//
// pi runs extensions in the order they were loaded, this one first. Another one
// can still change a call after it was approved here.
export default function (pi: any) {
  pi.on("session_start", async (_event: any, ctx: any) => {
    ctx.ui.setStatus("byo-agent-kit/approvals", "1");
  });
  pi.on("tool_call", async (event: any, ctx: any) => {
    const call = {
      toolCallId: event.toolCallId,
      toolName: event.toolName,
      input: event.input,
    };
    const allowed = await ctx.ui.confirm(
      "byo-agent-kit/approve",
      JSON.stringify(call),
      { signal: ctx.signal },
    );
    if (!allowed) return { block: true, reason: "The user declined this tool call." };
  });
}
