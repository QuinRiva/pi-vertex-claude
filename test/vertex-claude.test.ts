import { beforeAll, describe, expect, it, vi } from "vitest";

vi.mock(
	"@mariozechner/pi-ai",
	() => ({
		calculateCost: () => undefined,
		createAssistantMessageEventStream: () => ({
			push: () => undefined,
			end: () => undefined,
			[Symbol.asyncIterator]: () => ({
				next: async () => ({ done: true, value: undefined }),
			}),
		}),
	}),
	{ virtual: true },
);

let convertMessages: typeof import("../index.js").convertMessages;
let mapStopReason: typeof import("../index.js").mapStopReason;
let parseStreamingJson: typeof import("../index.js").parseStreamingJson;

beforeAll(async () => {
	const helpers = await import("../index.js");
	convertMessages = helpers.convertMessages;
	mapStopReason = helpers.mapStopReason;
	parseStreamingJson = helpers.parseStreamingJson;
});

describe("vertex-claude helpers", () => {
	it("parses partial JSON", () => {
		const result = parseStreamingJson("{\"a\": 1");
		expect(result).toMatchObject({ a: 1 });
	});

	it("returns empty object for empty input", () => {
		expect(parseStreamingJson("")).toEqual({});
	});

	it("maps known stop reasons and throws on unknown", () => {
		expect(mapStopReason("end_turn")).toBe("stop");
		expect(mapStopReason("tool_use")).toBe("toolUse");
		expect(() => mapStopReason("unknown")).toThrow(/Unhandled stop reason/);
	});

	it("adds cache_control to last tool_result block", () => {
		const model = {
			id: "test-model",
			name: "Test Model",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: false,
			input: ["text", "image"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000,
			maxTokens: 100,
		} as const;

		const messages = [
			{ role: "user", content: "hi" },
			{
				role: "toolResult",
				toolCallId: "tool-1",
				content: [{ type: "text", text: "ok" }],
				isError: false,
			},
		];

		const params = convertMessages(messages as any, model as any);
		const lastMessage = params[params.length - 1];
		const lastBlock = lastMessage.content[lastMessage.content.length - 1];

		expect(lastBlock.type).toBe("tool_result");
		expect(lastBlock.cache_control).toEqual({ type: "ephemeral" });
	});

	it("injects synthetic tool_result for orphaned tool_use (e.g. forked subagent session)", () => {
		// Reproduces the failure mode: an assistant tool_use is followed by a
		// user message instead of a toolResult (typical of a forked subagent
		// session, where the parent's last call IS this fork). Without the
		// transformMessages preprocessing, this would be sent as-is to Anthropic
		// and rejected with `tool_use ids were found without tool_result blocks`.
		const model = {
			id: "claude-opus-4-7",
			name: "Test",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: true,
			input: ["text", "image"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000,
			maxTokens: 100,
		} as const;

		const messages = [
			{ role: "user", content: "start" },
			{
				role: "assistant",
				provider: "google-vertex-claude",
				api: "vertex-claude-api",
				model: "claude-opus-4-7",
				content: [{ type: "toolCall", id: "toolu_orphan_1", name: "subagent", arguments: {} }],
			},
			{ role: "user", content: "task injected into the fork" },
		];

		const params = convertMessages(messages as any, model as any);

		// Expect: user, assistant(tool_use), user(tool_result), user(text)
		expect(params).toHaveLength(4);
		expect(params[1]).toMatchObject({ role: "assistant" });
		expect(params[1].content[0]).toMatchObject({ type: "tool_use", id: "toolu_orphan_1" });
		expect(params[2]).toMatchObject({ role: "user" });
		expect(params[2].content[0]).toMatchObject({
			type: "tool_result",
			tool_use_id: "toolu_orphan_1",
			is_error: true,
		});
		expect(params[3]).toMatchObject({ role: "user" });
	});

	it("skips errored/aborted assistant turns", () => {
		// An aborted/errored assistant turn (Ctrl-C mid-stream, vertex 5xx, etc.)
		// often contains an incomplete tool_use without a result. Replaying it
		// trips the same `tool_use without tool_result` API rejection.
		const model = {
			id: "claude-opus-4-7",
			name: "Test",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: true,
			input: ["text", "image"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000,
			maxTokens: 100,
		} as const;

		const messages = [
			{ role: "user", content: "start" },
			{
				role: "assistant",
				provider: "google-vertex-claude",
				api: "vertex-claude-api",
				model: "claude-opus-4-7",
				stopReason: "aborted",
				content: [{ type: "toolCall", id: "toolu_aborted", name: "bash", arguments: {} }],
			},
			{ role: "user", content: "retry" },
		];

		const params = convertMessages(messages as any, model as any);

		// The aborted assistant turn must be dropped entirely — no tool_use, no
		// synthetic tool_result. Just the surrounding user messages.
		expect(params).toHaveLength(2);
		expect(params[0]).toMatchObject({ role: "user" });
		expect(params[1]).toMatchObject({ role: "user" });
		const flat = JSON.stringify(params);
		expect(flat).not.toContain("tool_use");
		expect(flat).not.toContain("tool_result");
		expect(flat).not.toContain("toolu_aborted");
	});

	it("sanitises a cross-provider tool_use id (codex→vertex) and remaps its tool_result", () => {
		// A tool-call id minted by a non-Anthropic provider (e.g. codex) can
		// contain characters outside Anthropic's `^[a-zA-Z0-9_-]+$`. Replaying that
		// history to Vertex is rejected with
		// `messages.N.content.M.tool_use.id: String should match pattern ...`.
		// The id must be sanitised on the tool_use AND the matching tool_result.
		const model = {
			id: "claude-opus-4-8",
			name: "Test",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: true,
			input: ["text", "image"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000,
			maxTokens: 100,
		} as const;

		const badId = "call_abc|123:xyz"; // codex-shaped id with illegal chars
		const messages = [
			{ role: "user", content: "start" },
			{
				role: "assistant",
				// Minted by a DIFFERENT provider than the vertex call being made.
				provider: "openai-codex",
				api: "openai-responses",
				model: "gpt-5.4",
				content: [{ type: "toolCall", id: badId, name: "bash", arguments: {} }],
			},
			{ role: "toolResult", toolCallId: badId, toolName: "bash", content: [{ type: "text", text: "ok" }] },
			{ role: "user", content: "next" },
		];

		const params = convertMessages(messages as any, model as any);
		const flat = JSON.stringify(params);
		// The illegal id must not survive anywhere in the outgoing payload.
		expect(flat).not.toContain(badId);
		const toolUse = params.find((p) => p.role === "assistant").content.find((b: any) => b.type === "tool_use");
		const toolResult = params.find(
			(p) => p.role === "user" && Array.isArray(p.content) && p.content.some((b: any) => b.type === "tool_result"),
		).content.find((b: any) => b.type === "tool_result");
		// Sanitised id matches Anthropic's pattern and is identical on both sides.
		expect(toolUse.id).toMatch(/^[a-zA-Z0-9_-]+$/);
		expect(toolResult.tool_use_id).toBe(toolUse.id);
	});

	it("downgrades a cross-provider thinking block to plain text and drops the signature", () => {
		// The reported crash: a thread runs on first-party Anthropic (minting
		// thinking blocks whose signatures validate only against that backend),
		// then switches mid-thread to Vertex. Replaying the Anthropic-minted
		// signature to Vertex is rejected before any content is emitted. The fix:
		// transformMessages sees provider mismatch (isSameModel === false) and
		// downgrades the thinking block to plain text, discarding the signature.
		const model = {
			id: "claude-opus-4-8",
			name: "Claude Opus 4.8 (Vertex)",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: true,
			input: ["text", "image"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000,
			maxTokens: 100,
		} as const;

		const messages = [
			{ role: "user", content: "hi" },
			{
				role: "assistant",
				// Minted by first-party Anthropic — a DIFFERENT backend than the
				// google-vertex-claude call now being made.
				provider: "anthropic",
				api: "anthropic-messages",
				model: "claude-opus-4-8",
				content: [
					{ type: "thinking", thinking: "pondering", thinkingSignature: "anthropic-minted-sig-not-valid-for-vertex" },
					{ type: "text", text: "The answer is 4." },
				],
			},
			{ role: "user", content: "thanks" },
		];

		const params = convertMessages(messages as any, model as any);
		const assistant = params.find((p) => p.role === "assistant");
		expect(assistant).toBeDefined();
		// No thinking block and no signature must survive to the Vertex payload.
		const flat = JSON.stringify(params);
		expect(flat).not.toContain("anthropic-minted-sig-not-valid-for-vertex");
		expect(assistant.content.some((b: any) => b.type === "thinking")).toBe(false);
		// The reasoning text is preserved, downgraded to a plain text block.
		expect(assistant.content.some((b: any) => b.type === "text" && b.text === "pondering")).toBe(true);
	});

	it("keeps the thinking block + signature when provider matches (same-backend replay)", () => {
		// Same backend: the signature is valid and must be replayed verbatim so
		// extended-thinking continuity / prompt caching are preserved.
		const model = {
			id: "claude-opus-4-8",
			name: "Claude Opus 4.8 (Vertex)",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: true,
			input: ["text", "image"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000,
			maxTokens: 100,
		} as const;

		const messages = [
			{ role: "user", content: "hi" },
			{
				role: "assistant",
				provider: "google-vertex-claude",
				api: "vertex-claude-api",
				model: "claude-opus-4-8",
				content: [
					{ type: "thinking", thinking: "pondering", thinkingSignature: "vertex-minted-sig" },
					{ type: "text", text: "The answer is 4." },
				],
			},
			{ role: "user", content: "thanks" },
		];

		const params = convertMessages(messages as any, model as any);
		const assistant = params.find((p) => p.role === "assistant");
		const thinking = assistant.content.find((b: any) => b.type === "thinking");
		expect(thinking).toBeDefined();
		expect(thinking.signature).toBe("vertex-minted-sig");
	});

	it("adds cache_control to last text block in user content arrays", () => {
		const model = {
			id: "test-model",
			name: "Test Model",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: false,
			input: ["text", "image"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000,
			maxTokens: 100,
		} as const;

		const messages = [
			{
				role: "user",
				content: [
					{ type: "text", text: "hello" },
					{ type: "image", data: "base64", mimeType: "image/png" },
				],
			},
		];

		const params = convertMessages(messages as any, model as any);
		const lastMessage = params[params.length - 1];
		const lastBlock = lastMessage.content[lastMessage.content.length - 1];

		expect(lastBlock.type).toBe("image");
		expect(lastBlock.cache_control).toEqual({ type: "ephemeral" });
	});
});
