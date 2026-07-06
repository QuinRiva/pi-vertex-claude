import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { beforeAll, describe, expect, it, vi } from "vitest";

let streamVertexClaude: typeof import("../index.js").streamVertexClaude;

function hasAdcCredentials(): boolean {
	const adcPath =
		process.env.GOOGLE_APPLICATION_CREDENTIALS ??
		join(homedir(), ".config", "gcloud", "application_default_credentials.json");
	return existsSync(adcPath);
}

const project = process.env.GOOGLE_CLOUD_PROJECT || process.env.GCLOUD_PROJECT;
const location = process.env.GOOGLE_CLOUD_LOCATION || process.env.CLOUD_ML_REGION;
const shouldRun = !!project && !!location && hasAdcCredentials();

describe.skipIf(!shouldRun)("Vertex Claude integration (ADC)", () => {
	beforeAll(async () => {
		vi.resetModules();
		vi.doUnmock("@mariozechner/pi-ai");
		const module = await import("../index.js");
		streamVertexClaude = module.streamVertexClaude;
	});

	it("streams a response", async () => {
		const model = {
			id: "claude-opus-4-8",
			name: "Claude Opus 4.8 (Vertex)",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: true,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000000,
			maxTokens: 128000,
		} as const;

		const context = {
			messages: [{ role: "user", content: "Say hello in one sentence." }],
		};

		const stream = streamVertexClaude(model as any, context as any, { maxTokens: 64 });
		let sawDone = false;

		for await (const event of stream) {
			if (event.type === "done") {
				sawDone = true;
				break;
			}
			if (event.type === "error") {
				const message = event.error.errorMessage || "Vertex Claude stream error";
				throw new Error(message);
			}
		}

		expect(sawDone).toBe(true);
	});

	it("replays a history with an Anthropic-minted thinking signature without a 400", async () => {
		// Regression for the cross-provider crash: history built on first-party
		// Anthropic (thinking block + backend-specific signature), then replayed to
		// Vertex. Before the transformMessages fix, Vertex rejected the request
		// before emitting any content (stopReason=error, blocks=0). The foreign
		// thinking block must be downgraded to plain text so this now completes.
		const model = {
			id: "claude-opus-4-8",
			name: "Claude Opus 4.8 (Vertex)",
			api: "vertex-claude-api",
			provider: "google-vertex-claude",
			reasoning: true,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: 1000000,
			maxTokens: 128000,
		} as const;

		const context = {
			messages: [
				{ role: "user", content: "What is 2 + 2? Think briefly." },
				{
					role: "assistant",
					provider: "anthropic",
					api: "anthropic-messages",
					model: "claude-opus-4-8",
					content: [
						{
							type: "thinking",
							thinking: "2 + 2 is basic arithmetic; the sum is 4.",
							thinkingSignature: "anthropic-minted-signature-invalid-for-vertex",
						},
						{ type: "text", text: "4." },
					],
				},
				{ role: "user", content: "Now what is 3 + 3?" },
			],
		};

		const stream = streamVertexClaude(model as any, context as any, { reasoning: "low", maxTokens: 512 });
		let sawDone = false;
		for await (const event of stream) {
			if (event.type === "done") {
				sawDone = true;
				break;
			}
			if (event.type === "error") {
				throw new Error(event.error.errorMessage || "Vertex Claude stream error");
			}
		}
		expect(sawDone).toBe(true);
	});
});
