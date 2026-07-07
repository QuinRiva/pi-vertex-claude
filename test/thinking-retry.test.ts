// Verify the narrow thinking-mutation retry: the stream consumer should retry
// once (or twice) when Vertex returns the specific 400, then succeed; should
// NOT retry on any other 400/error.

import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

let attemptCount = 0;
let scriptedAttempts: Array<() => any> = [];

vi.mock("@anthropic-ai/vertex-sdk", () => {
	class FakeAnthropicVertex {
		messages = {
			stream: (_params: any, _opts: any) => {
				// Real Anthropic SDK returns a stream object SYNCHRONOUSLY and any
				// HTTP error surfaces during async iteration. Mirror that here.
				const i = attemptCount++;
				const handler = scriptedAttempts[i];
				if (!handler) throw new Error(`unexpected attempt #${i}`);
				return handler();
			},
		};
		constructor(_opts: any) {}
	}
	return { AnthropicVertex: FakeAnthropicVertex };
});

// Helper: produce a stream object that throws `err` on first .next() call.
function streamThatThrows(err: any) {
	return {
		[Symbol.asyncIterator]: () => ({
			async next() { throw err; },
		}),
	};
}

// Track every event the streamer pushes, across all calls in a test.
let pushedEvents: any[] = [];

vi.mock(
	"@mariozechner/pi-ai",
	() => ({
		calculateCost: () => undefined,
		createAssistantMessageEventStream: () => {
			return {
				push: (e: any) => pushedEvents.push(e),
				end: () => undefined,
				[Symbol.asyncIterator]: () => ({ next: async () => ({ done: true, value: undefined }) }),
			};
		},
	}),
	{ virtual: true },
);

let streamVertexClaude: typeof import("../index.js").streamVertexClaude;

beforeAll(async () => {
	process.env.GOOGLE_CLOUD_PROJECT ||= "dummy";
	process.env.GOOGLE_CLOUD_LOCATION ||= "us-east5";
	process.env.GOOGLE_APPLICATION_CREDENTIALS ||= "/etc/hostname";
	process.env.VERTEX_CLAUDE_THINKING_RETRY_MAX = "2";
	const m = await import("../index.js");
	streamVertexClaude = m.streamVertexClaude;
});

beforeEach(() => {
	attemptCount = 0;
	scriptedAttempts = [];
	pushedEvents = [];
});

function makeThinkingMutationError(): any {
	const err: any = new Error(
		"messages.3.content.52: `thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified. These blocks must remain as they were in the original response.",
	);
	err.status = 400;
	err.error = { error: { message: err.message } };
	return err;
}

function makeOtherError(): any {
	const err: any = new Error("Some other 400: invalid_request_error: tool_use without tool_result");
	err.status = 400;
	err.error = { error: { message: err.message } };
	return err;
}

async function* successStream(): AsyncGenerator<any> {
	yield {
		type: "message_start",
		message: {
			usage: {
				input_tokens: 10,
				output_tokens: 0,
				cache_read_input_tokens: 0,
				cache_creation_input_tokens: 0,
			},
		},
	};
	yield { type: "content_block_start", index: 0, content_block: { type: "text" } };
	yield { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "OK" } };
	yield { type: "content_block_stop", index: 0 };
	yield {
		type: "message_delta",
		delta: { stop_reason: "end_turn" },
		usage: { input_tokens: 10, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 },
	};
}

function makeStreamObject(gen: () => AsyncGenerator<any>) {
	return { [Symbol.asyncIterator]: () => gen() };
}

// A stream that completes normally but ends with stop_reason "refusal" and no
// content blocks — the real Anthropic safety-refusal shape (a few tokens, then
// a refusal message_delta). This is NOT a transport error: the stream succeeds.
async function* refusalStream(): AsyncGenerator<any> {
	yield {
		type: "message_start",
		message: {
			usage: {
				input_tokens: 2,
				output_tokens: 0,
				cache_read_input_tokens: 0,
				cache_creation_input_tokens: 99260,
			},
		},
	};
	yield {
		type: "message_delta",
		delta: { stop_reason: "refusal" },
		usage: { input_tokens: 2, output_tokens: 4, cache_read_input_tokens: 0, cache_creation_input_tokens: 99260 },
	};
}

const MODEL = {
	id: "claude-opus-4-7",
	name: "x",
	api: "vertex-claude-api",
	provider: "google-vertex-claude",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 200000,
	maxTokens: 8192,
};

async function runStream(): Promise<any[]> {
	const ctx = {
		messages: [{ role: "user", content: "hi" }],
		systemPrompt: "sys",
		tools: [],
	};
	streamVertexClaude(MODEL as any, ctx as any, { reasoning: "high" } as any);
	// Streamer runs an unawaited IIFE; wait long enough for retries + backoff.
	// Retry backoff is 250ms * attemptN, so worst-case 250 + 500 = 750ms.
	for (let i = 0; i < 300 && !pushedEvents.some((e) => e.type === "done" || e.type === "error"); i++) {
		await new Promise((r) => setTimeout(r, 10));
	}
	return pushedEvents;
}

describe("thinking-mutation retry", () => {
	it("retries once on the specific 400 and then succeeds", async () => {
		scriptedAttempts = [
			() => streamThatThrows(makeThinkingMutationError()),
			() => makeStreamObject(successStream),
		];
		const events = await runStream();
		expect(attemptCount).toBe(2);
		// Should emit exactly one 'start' event despite the retry.
		expect(events.filter((e) => e.type === "start")).toHaveLength(1);
		// Should reach 'done' on the successful retry.
		expect(events.some((e) => e.type === "done")).toBe(true);
		expect(events.some((e) => e.type === "error")).toBe(false);
	});

	it("retries up to max (1 original + 2 retries = 3 total) then gives up", async () => {
		scriptedAttempts = [
			() => streamThatThrows(makeThinkingMutationError()),
			() => streamThatThrows(makeThinkingMutationError()),
			() => streamThatThrows(makeThinkingMutationError()),
		];
		const events = await runStream();
		expect(attemptCount).toBe(3);
		expect(events.some((e) => e.type === "error")).toBe(true);
	});

	it("does NOT retry on other 400 errors (e.g. orphaned tool_use)", async () => {
		scriptedAttempts = [
			() => streamThatThrows(makeOtherError()),
			() => makeStreamObject(successStream),
		];
		const events = await runStream();
		expect(attemptCount).toBe(1); // no retry attempted
		expect(events.some((e) => e.type === "error")).toBe(true);
	});
});

describe("refusal stop-reason reporting", () => {
	it("surfaces the raw refusal reason and a plain-language explanation, without retrying", async () => {
		scriptedAttempts = [() => makeStreamObject(refusalStream)];
		const events = await runStream();
		// A refusal is deterministic model behaviour, not transport failure: one
		// attempt only, surfaced as an error event (mapped StopReason "error").
		expect(attemptCount).toBe(1);
		const errorEvent = events.find((e) => e.type === "error");
		expect(errorEvent).toBeDefined();
		const message: string = errorEvent.error.errorMessage;
		// Raw reason preserved for diagnosability.
		expect(message).toContain("raw=refusal");
		// Plain-language explanation so a UI reader knows retrying is pointless.
		expect(message.toLowerCase()).toContain("refused");
		// Mapped StopReason stays within pi's contract.
		expect(errorEvent.error.stopReason).toBe("error");
	});
});
