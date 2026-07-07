/**
 * Google Vertex AI Claude Provider Extension
 *
 * Provides access to Anthropic Claude models via Google Vertex AI.
 * Uses Google Cloud Application Default Credentials (ADC) for authentication.
 *
 * Prerequisites:
 *   1. Install dependencies: cd ~/.pi/agent/extensions/vertex-claude && npm install
 *   2. Authenticate with Google Cloud: gcloud auth application-default login
 *   3. Set environment variables:
 *      - GOOGLE_CLOUD_PROJECT or GCLOUD_PROJECT: Your GCP project ID
 *      - GOOGLE_CLOUD_LOCATION: Region (optional, defaults to us-east5)
 *
 * Usage:
 *   pi --provider google-vertex-claude --model claude-sonnet-4@20250514
 *
 * Or add to your shell config:
 *   function piv
 *     set -x GOOGLE_CLOUD_PROJECT your-project-id
 *     set -x GOOGLE_CLOUD_LOCATION us-east5
 *     pi --provider google-vertex-claude --model claude-opus-4-8 $argv
 *   end
 */

import { AnthropicVertex } from "@anthropic-ai/vertex-sdk";
import type { ContentBlockParam, MessageCreateParamsStreaming } from "@anthropic-ai/sdk/resources/messages.js";
import {
	type Api,
	type AssistantMessage,
	type AssistantMessageEventStream,
	calculateCost,
	type Context,
	createAssistantMessageEventStream,
	type ImageContent,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type StopReason,
	type TextContent,
	type ThinkingContent,
	type Tool,
	type ToolCall,
	type ToolResultMessage,
} from "@mariozechner/pi-ai";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { parse as partialParse } from "partial-json";

// =============================================================================
// Models from models.dev google-vertex-anthropic
// Pricing from: https://cloud.google.com/vertex-ai/generative-ai/pricing#partner-models
// =============================================================================

const VERTEX_CLAUDE_MODELS = [
	{
		id: "claude-fable-5",
		name: "Claude Fable 5 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 10, output: 50, cacheRead: 1, cacheWrite: 12.5 },
		contextWindow: 1000000,
		maxTokens: 128000,
	},
	{
		id: "claude-opus-4-8",
		name: "Claude Opus 4.8 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 5, output: 25, cacheRead: 0.5, cacheWrite: 6.25 },
		contextWindow: 1000000,
		maxTokens: 128000,
	},
	{
		id: "claude-opus-4-7",
		name: "Claude Opus 4.7 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 5, output: 25, cacheRead: 0.5, cacheWrite: 6.25 },
		contextWindow: 1000000,
		maxTokens: 128000,
	},
	{
		id: "claude-opus-4-6",
		name: "Claude Opus 4.6 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 5, output: 25, cacheRead: 0.5, cacheWrite: 6.25 },
		contextWindow: 1000000,
		maxTokens: 128000,
	},
	{
		id: "claude-opus-4-5@20251101",
		name: "Claude Opus 4.5 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
		contextWindow: 200000,
		maxTokens: 32000,
	},
	{
		id: "claude-opus-4-1@20250805",
		name: "Claude Opus 4.1 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
		contextWindow: 200000,
		maxTokens: 32000,
	},
	{
		id: "claude-opus-4@20250514",
		name: "Claude Opus 4 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
		contextWindow: 200000,
		maxTokens: 32000,
	},
	{
		id: "claude-sonnet-4-5@20250929",
		name: "Claude Sonnet 4.5 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
		contextWindow: 200000,
		maxTokens: 64000,
	},
	{
		id: "claude-sonnet-4@20250514",
		name: "Claude Sonnet 4 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
		contextWindow: 200000,
		maxTokens: 64000,
	},
	{
		id: "claude-3-7-sonnet@20250219",
		name: "Claude 3.7 Sonnet (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
		contextWindow: 200000,
		maxTokens: 64000,
	},
	{
		id: "claude-haiku-4-5@20251001",
		name: "Claude Haiku 4.5 (Vertex)",
		reasoning: true,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 1, output: 5, cacheRead: 0.1, cacheWrite: 1.25 },
		contextWindow: 200000,
		maxTokens: 64000,
	},
	{
		id: "claude-3-5-sonnet-v2@20241022",
		name: "Claude 3.5 Sonnet v2 (Vertex)",
		reasoning: false,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
		contextWindow: 200000,
		maxTokens: 8192,
	},
	{
		id: "claude-3-5-haiku@20241022",
		name: "Claude 3.5 Haiku (Vertex)",
		reasoning: false,
		input: ["text", "image"] as ("text" | "image")[],
		cost: { input: 0.8, output: 4, cacheRead: 0.08, cacheWrite: 1 },
		contextWindow: 200000,
		maxTokens: 8192,
	},
];

// =============================================================================
// Helper Functions
// =============================================================================

type ProjectEnvVar = "GOOGLE_CLOUD_PROJECT" | "GCLOUD_PROJECT";

const DEFAULT_ADC_PATH = join(homedir(), ".config", "gcloud", "application_default_credentials.json");
let cachedAdcExists: boolean | null = null;

function hasAdcCredentials(): boolean {
	if (cachedAdcExists !== null) return cachedAdcExists;
	const adcPath = process.env.GOOGLE_APPLICATION_CREDENTIALS || DEFAULT_ADC_PATH;
	cachedAdcExists = existsSync(adcPath);
	return cachedAdcExists;
}

function resolveProjectId(): { id: string; envVar: ProjectEnvVar } | undefined {
	if (process.env.GOOGLE_CLOUD_PROJECT) {
		return { id: process.env.GOOGLE_CLOUD_PROJECT, envVar: "GOOGLE_CLOUD_PROJECT" };
	}
	if (process.env.GCLOUD_PROJECT) {
		return { id: process.env.GCLOUD_PROJECT, envVar: "GCLOUD_PROJECT" };
	}
	return undefined;
}

function sanitizeSurrogates(text: string): string {
	return text.replace(/[\uD800-\uDFFF]/g, "\uFFFD");
}

function convertContentBlocks(
	content: (TextContent | ImageContent)[],
): string | Array<{ type: "text"; text: string } | { type: "image"; source: { type: "base64"; media_type: string; data: string } }> {
	const hasImages = content.some((c) => c.type === "image");
	if (!hasImages) {
		return sanitizeSurrogates(content.map((c) => (c as TextContent).text).join("\n"));
	}

	const blocks = content.map((block) => {
		if (block.type === "text") {
			return { type: "text" as const, text: sanitizeSurrogates(block.text) };
		}
		return {
			type: "image" as const,
			source: {
				type: "base64" as const,
				media_type: block.mimeType,
				data: block.data,
			},
		};
	});

	if (!blocks.some((b) => b.type === "text")) {
		blocks.unshift({ type: "text" as const, text: "(see attached image)" });
	}

	return blocks;
}

// =============================================================================
// transformMessages: ported verbatim from pi-ai's internal
// dist/providers/transform-messages.js (v0.70.6). pi-ai does not expose this
// helper in its public `exports` map, so we inline it here. Critical because:
//   - Orphaned tool_use blocks (e.g. from a forked subagent session, where the
//     parent's transcript ends with a tool_use that has no matching
//     tool_result, or from an aborted/Ctrl-C'd stream) cause Anthropic to
//     reject the request with "`tool_use` ids were found without `tool_result`
//     blocks immediately after". This helper inserts synthetic
//     {role:"toolResult", content:"No result provided", isError:true} stubs.
//   - Errored/aborted assistant turns (stopReason === "error" | "aborted") are
//     skipped entirely — replaying them produces malformed requests.
//   - Cross-model thinking blocks (replaying Opus 4.6 thinking back to 4.7,
//     etc.) are dropped, since redacted thinking is opaque/encrypted and
//     model-locked.
//   - Non-vision models get image blocks replaced with a placeholder text
//     instead of dropped entirely (avoids empty user content).
//   - Cross-provider tool call IDs get normalized via the optional callback.
//
// Keep this in sync with upstream pi-ai if behavior changes. Once Vertex Opus
// 4.7 lands in pi-ai's official google-vertex provider, this whole extension
// (and this inlined helper) can be retired.
// =============================================================================

const NON_VISION_USER_IMAGE_PLACEHOLDER = "(image omitted: model does not support images)";
const NON_VISION_TOOL_IMAGE_PLACEHOLDER = "(tool image omitted: model does not support images)";

function replaceImagesWithPlaceholder(content: any[], placeholder: string): any[] {
	const result: any[] = [];
	let previousWasPlaceholder = false;
	for (const block of content) {
		if (block.type === "image") {
			if (!previousWasPlaceholder) {
				result.push({ type: "text", text: placeholder });
			}
			previousWasPlaceholder = true;
			continue;
		}
		result.push(block);
		previousWasPlaceholder = block.text === placeholder;
	}
	return result;
}

function downgradeUnsupportedImages(messages: Message[], model: Model<Api>): Message[] {
	if (model.input.includes("image")) {
		return messages;
	}
	return messages.map((msg) => {
		if (msg.role === "user" && Array.isArray(msg.content)) {
			return {
				...msg,
				content: replaceImagesWithPlaceholder(msg.content as any[], NON_VISION_USER_IMAGE_PLACEHOLDER),
			} as Message;
		}
		if (msg.role === "toolResult") {
			return {
				...msg,
				content: replaceImagesWithPlaceholder(msg.content as any[], NON_VISION_TOOL_IMAGE_PLACEHOLDER),
			} as Message;
		}
		return msg;
	});
}

export function transformMessages(
	messages: Message[],
	model: Model<Api>,
	normalizeToolCallId?: (id: string, model: Model<Api>, source: AssistantMessage) => string,
): Message[] {
	const toolCallIdMap = new Map<string, string>();
	const imageAwareMessages = downgradeUnsupportedImages(messages, model);

	// First pass: image downgrade, thinking blocks, tool call ID normalization
	const transformed: Message[] = imageAwareMessages.map((msg) => {
		if (msg.role === "user") return msg;

		if (msg.role === "toolResult") {
			const normalizedId = toolCallIdMap.get(msg.toolCallId);
			if (normalizedId && normalizedId !== msg.toolCallId) {
				return { ...msg, toolCallId: normalizedId };
			}
			return msg;
		}

		if (msg.role === "assistant") {
			const assistantMsg = msg as AssistantMessage;
			const isSameModel =
				assistantMsg.provider === model.provider &&
				assistantMsg.api === model.api &&
				assistantMsg.model === model.id;

			const transformedContent = assistantMsg.content.flatMap((block: any) => {
				if (block.type === "thinking") {
					// Redacted thinking is opaque encrypted content; only valid for the same model.
					if (block.redacted) return isSameModel ? block : [];
					// Same model: keep thinking blocks with signatures (needed for replay)
					if (isSameModel && block.thinkingSignature) return block;
					// Skip empty thinking blocks; convert others to plain text for cross-model.
					if (!block.thinking || block.thinking.trim() === "") return [];
					if (isSameModel) return block;
					return { type: "text", text: block.thinking };
				}
				if (block.type === "text") {
					if (isSameModel) return block;
					return { type: "text", text: block.text };
				}
				if (block.type === "toolCall") {
					const toolCall = block as ToolCall;
					let normalizedToolCall: any = toolCall;
					if (!isSameModel && (toolCall as any).thoughtSignature) {
						normalizedToolCall = { ...toolCall };
						delete normalizedToolCall.thoughtSignature;
					}
					if (!isSameModel && normalizeToolCallId) {
						const normalizedId = normalizeToolCallId(toolCall.id, model, assistantMsg);
						if (normalizedId !== toolCall.id) {
							toolCallIdMap.set(toolCall.id, normalizedId);
							normalizedToolCall = { ...normalizedToolCall, id: normalizedId };
						}
					}
					return normalizedToolCall;
				}
				return block;
			});

			return { ...assistantMsg, content: transformedContent } as Message;
		}

		return msg;
	});

	// Second pass: insert synthetic empty tool_results for orphaned tool calls.
	const result: Message[] = [];
	let pendingToolCalls: ToolCall[] = [];
	let existingToolResultIds = new Set<string>();

	const insertSyntheticToolResults = () => {
		if (pendingToolCalls.length > 0) {
			for (const tc of pendingToolCalls) {
				if (!existingToolResultIds.has(tc.id)) {
					result.push({
						role: "toolResult",
						toolCallId: tc.id,
						toolName: tc.name,
						content: [{ type: "text", text: "No result provided" }],
						isError: true,
						timestamp: Date.now(),
					} as unknown as Message);
				}
			}
			pendingToolCalls = [];
			existingToolResultIds = new Set();
		}
	};

	for (let i = 0; i < transformed.length; i++) {
		const msg = transformed[i];
		if (msg.role === "assistant") {
			insertSyntheticToolResults();
			const assistantMsg = msg as AssistantMessage;
			if (assistantMsg.stopReason === "error" || assistantMsg.stopReason === "aborted") {
				continue;
			}
			const toolCalls = assistantMsg.content.filter((b: any) => b.type === "toolCall") as ToolCall[];
			if (toolCalls.length > 0) {
				pendingToolCalls = toolCalls;
				existingToolResultIds = new Set();
			}
			result.push(msg);
		} else if (msg.role === "toolResult") {
			existingToolResultIds.add(msg.toolCallId);
			result.push(msg);
		} else if (msg.role === "user") {
			insertSyntheticToolResults();
			result.push(msg);
		} else {
			result.push(msg);
		}
	}

	insertSyntheticToolResults();
	return result;
}

export function convertMessages(messages: Message[], model: Model<Api>): any[] {
	// Normalize before serialization: inject synthetic tool_results for orphaned
	// tool_use blocks, skip aborted/errored assistant turns, etc. Mirrors the
	// first line of pi-ai's official anthropic.js convertMessages.
	//
	// Cross-provider tool_use ids: a tool-call id minted by a non-Anthropic
	// provider (e.g. codex/OpenAI) can contain characters outside Anthropic's
	// `^[a-zA-Z0-9_-]+$`, so replaying that history to Vertex is rejected with
	// `tool_use.id: String should match pattern ...`. transformMessages applies
	// this only to cross-provider (`!isSameModel`) turns and remaps the matching
	// tool_result ids to keep call/result pairing intact.
	const sanitizeToolCallId = (id: string) =>
		/^[a-zA-Z0-9_-]+$/.test(id) ? id : id.replace(/[^a-zA-Z0-9_-]/g, "_");
	messages = transformMessages(messages, model, sanitizeToolCallId);

	const params: any[] = [];

	for (let i = 0; i < messages.length; i++) {
		const msg = messages[i];

		if (msg.role === "user") {
			if (typeof msg.content === "string") {
				if (msg.content.trim()) {
					params.push({ role: "user", content: sanitizeSurrogates(msg.content) });
				}
			} else {
				const blocks: ContentBlockParam[] = msg.content.map((item) =>
					item.type === "text"
						? { type: "text" as const, text: sanitizeSurrogates(item.text) }
						: {
								type: "image" as const,
								source: { type: "base64" as const, media_type: item.mimeType, data: item.data },
							},
				);
				// Filter out images if model doesn't support them
				let filteredBlocks = !model?.input.includes("image") ? blocks.filter((b) => b.type !== "image") : blocks;
				filteredBlocks = filteredBlocks.filter((b) => {
					if (b.type === "text") {
						return b.text.trim().length > 0;
					}
					return true;
				});
				if (filteredBlocks.length > 0) {
					params.push({ role: "user", content: filteredBlocks });
				}
			}
		} else if (msg.role === "assistant") {
			const blocks: ContentBlockParam[] = [];
			for (const block of msg.content) {
				if (block.type === "text" && block.text.trim()) {
					blocks.push({ type: "text", text: sanitizeSurrogates(block.text) });
				} else if (block.type === "thinking" && block.thinking.trim()) {
					// If thinking signature is missing/empty, convert to plain text
					if ((block as ThinkingContent).thinkingSignature?.trim()) {
						blocks.push({
							type: "thinking" as any,
							thinking: sanitizeSurrogates(block.thinking),
							signature: (block as ThinkingContent).thinkingSignature!,
						});
					} else {
						blocks.push({ type: "text", text: sanitizeSurrogates(block.thinking) });
					}
				} else if (block.type === "toolCall") {
					blocks.push({
						type: "tool_use",
						id: block.id,
						name: block.name,
						input: block.arguments,
					});
				}
			}
			if (blocks.length > 0) {
				params.push({ role: "assistant", content: blocks });
			}
		} else if (msg.role === "toolResult") {
			const toolResults: any[] = [];
			toolResults.push({
				type: "tool_result",
				tool_use_id: msg.toolCallId,
				content: convertContentBlocks(msg.content),
				is_error: msg.isError,
			});

			// Collect consecutive tool results
			let j = i + 1;
			while (j < messages.length && messages[j].role === "toolResult") {
				const nextMsg = messages[j] as ToolResultMessage;
				toolResults.push({
					type: "tool_result",
					tool_use_id: nextMsg.toolCallId,
					content: convertContentBlocks(nextMsg.content),
					is_error: nextMsg.isError,
				});
				j++;
			}
			i = j - 1;
			params.push({ role: "user", content: toolResults });
		}
	}

	// Add cache control to last user message
	if (params.length > 0) {
		const last = params[params.length - 1];
		if (last.role === "user" && Array.isArray(last.content)) {
			const lastBlock = last.content[last.content.length - 1];
			if (lastBlock && (lastBlock.type === "text" || lastBlock.type === "image" || lastBlock.type === "tool_result")) {
				lastBlock.cache_control = { type: "ephemeral" };
			}
		}
	}

	return params;
}

function convertTools(tools: Tool[]): any[] {
	return tools.map((tool) => ({
		name: tool.name,
		description: tool.description,
		input_schema: {
			type: "object",
			properties: (tool.parameters as any).properties || {},
			required: (tool.parameters as any).required || [],
		},
	}));
}

export function mapStopReason(reason: string): StopReason {
	switch (reason) {
		case "end_turn":
		case "pause_turn":
		case "stop_sequence":
			return "stop";
		case "max_tokens":
			return "length";
		case "tool_use":
			return "toolUse";
		case "refusal":
			return "error";
		default: {
			throw new Error(`Unhandled stop reason: ${reason}`);
		}
	}
}

// Streaming JSON parser for tool arguments
export function parseStreamingJson(partialJson: string): Record<string, any> {
	if (!partialJson || partialJson.trim() === "") {
		return {};
	}
	try {
		return JSON.parse(partialJson);
	} catch {
		try {
			return partialParse(partialJson) ?? {};
		} catch {
			return {};
		}
	}
}

// =============================================================================
// Streaming Implementation
// =============================================================================

export function streamVertexClaude(
	model: Model<Api>,
	context: Context,
	options?: SimpleStreamOptions,
): AssistantMessageEventStream {
	const stream = createAssistantMessageEventStream();

	(async () => {
		const output: AssistantMessage = {
			role: "assistant",
			content: [],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: Date.now(),
		};

		// Hoisted so the catch block below can reference them when reporting errors.
		let idleAborted = false;
		// Raw API stop_reason (e.g. "refusal") preserved for diagnostics. The mapped
		// StopReason collapses several distinct reasons to "error", losing the cause.
		let rawStopReason: string | undefined;
		let idleTimeoutMs = Number(process.env.VERTEX_CLAUDE_IDLE_TIMEOUT_MS ?? 120_000);

		// Narrow retry for an intermittent Vertex-side 400 that surfaces as
		// `messages.N.content.M: \`thinking\` or \`redacted_thinking\` blocks in
		// the latest assistant message cannot be modified`. The position cited
		// in the error does not correspond to any structural mismatch in the
		// outgoing payload — we verified by replaying the exact captured body
		// via curl, which succeeds. It is a transient server-side validation
		// hiccup specific to Opus 4.7 extended thinking + tool/agent replays.
		// See e.g. anthropics/claude-code#52676, #25510, #23317. maxRetries: 0
		// on the SDK client remains correct for genuine mid-stream failures;
		// this retry is narrowly scoped to the one error string above, and only
		// retries before any stream content has been emitted.
		const thinkingReplayRetryRe = /(`thinking`|`redacted_thinking`)[^]*cannot be modified/;
		const maxThinkingRetries = Number(process.env.VERTEX_CLAUDE_THINKING_RETRY_MAX ?? 2);
		let thinkingRetryAttempt = 0;

		try {
			// Get project and region from environment
			const projectInfo = resolveProjectId();
			const region = process.env.GOOGLE_CLOUD_LOCATION || process.env.CLOUD_ML_REGION || "us-east5";

			if (!projectInfo) {
				throw new Error(
					"Vertex AI requires a project ID. Set GOOGLE_CLOUD_PROJECT or GCLOUD_PROJECT.\n" +
						"Also ensure you've run: gcloud auth application-default login",
				);
			}

			if (!hasAdcCredentials()) {
				throw new Error(
					"Vertex AI requires Application Default Credentials. Run: gcloud auth application-default login\n" +
						"or set GOOGLE_APPLICATION_CREDENTIALS to a service account key file.",
				);
			}

			// Configure beta features for thinking and fine-grained streaming
			const betaFeatures = ["fine-grained-tool-streaming-2025-05-14", "interleaved-thinking-2025-05-14"];

			// Create AnthropicVertex client - uses Google ADC automatically.
			//
			// `timeout` is the per-request deadline (default 10 min). It applies
			// to the whole streaming request, not per-event — for per-event idle
			// detection see the watchdog below.
			//
			// `maxRetries: 0` disables the SDK's automatic retry-on-transient
			// for streamed requests: when a 300k+ token prompt fails mid-stream
			// we want to surface the error immediately, not silently re-pay the
			// cache-write cost on a retry that will hit the same wall.
			const requestTimeoutMs = Number(process.env.VERTEX_CLAUDE_REQUEST_TIMEOUT_MS ?? 600_000);
			const client = new AnthropicVertex({
				projectId: projectInfo.id,
				region: region,
				timeout: requestTimeoutMs,
				maxRetries: 0,
				defaultHeaders: {
					"anthropic-beta": betaFeatures.join(","),
				},
			});

			// Build request params
			const params: MessageCreateParamsStreaming = {
				model: model.id,
				messages: convertMessages(context.messages, model),
				max_tokens: options?.maxTokens || Math.floor(model.maxTokens / 3),
				stream: true,
			};

			// Add system prompt with cache control
			if (context.systemPrompt) {
				params.system = [
					{
						type: "text",
						text: sanitizeSurrogates(context.systemPrompt),
						cache_control: { type: "ephemeral" },
					},
				];
			}

			// Add temperature if specified
			if (options?.temperature !== undefined) {
				params.temperature = options.temperature;
			}

			// Add tools if provided
			if (context.tools && context.tools.length > 0) {
				params.tools = convertTools(context.tools);
			}

			// Handle thinking/reasoning
			if (options?.reasoning && model.reasoning) {
				// Opus 4.7 and 4.8 use adaptive thinking with output_config.effort.
				//
				// Opus 4.7+ silently changed the default of `thinking.display` from
				// "summarized" (Opus 4.6) to "omitted". With "omitted":
				//   - the API still emits `signature_delta` events (encrypted),
				//   - but no `thinking_delta` events are streamed,
				//   - and the final ThinkingBlock.thinking is always "".
				// We force "summarized" so visible thinking text is restored
				// (matching 4.6 behaviour), and so that streamed thinking deltas
				// act as inline keep-alives that reduce upstream stream-idle
				// timeouts on long generations. See:
				//   https://github.com/anthropics/claude-agent-sdk-python/issues/831
				//   https://github.com/anthropics/claude-code/issues/49619
				// Override via VERTEX_CLAUDE_THINKING_DISPLAY ("summarized" | "omitted").
				// Opus 4.7+ and Claude Fable 5 share always-on adaptive thinking
				// (output_config.effort); older models use budget_tokens.
				const usesAdaptiveThinking = /^claude-(opus-4-[78]|fable-5)\b/.test(model.id);
				if (usesAdaptiveThinking) {
					const display = process.env.VERTEX_CLAUDE_THINKING_DISPLAY ?? "summarized";
					(params as any).thinking = { type: "adaptive", display };
					(params as any).output_config = { effort: options.reasoning };
				} else {
					const defaultBudgets: Record<string, number> = {
						minimal: 1024,
						low: 4096,
						medium: 10240,
						high: 20480,
						xhigh: 32768,
					};
					const budgetKey = options.reasoning === "xhigh" ? "high" : options.reasoning;
					const customBudget = options.thinkingBudgets?.[budgetKey as keyof typeof options.thinkingBudgets];
					const thinkingBudget = customBudget ?? defaultBudgets[options.reasoning] ?? 10240;

					const minOutputTokens = 1024;
					if (params.max_tokens <= thinkingBudget) {
						params.max_tokens = thinkingBudget + minOutputTokens;
					}

					params.thinking = {
						type: "enabled",
						budget_tokens: thinkingBudget,
					};
				}
			}

			// Start streaming.
			//
			// Idle-timeout watchdog: combine the caller's abort signal with our own,
			// so we can fail fast and informatively if Vertex's SSE connection goes
			// quiet for longer than VERTEX_CLAUDE_IDLE_TIMEOUT_MS (default 120s).
			// This converts otherwise-indefinite hangs into a clean, actionable error
			// (see anthropics/claude-code#49619 for the upstream stream-idle bug).
			idleTimeoutMs = Number(process.env.VERTEX_CLAUDE_IDLE_TIMEOUT_MS ?? 120_000);
			const userSignal = options?.signal;

			type Block = (ThinkingContent | TextContent | (ToolCall & { partialJson: string })) & { index: number };

			// Emit `start` once per call — retries below replay the stream against
			// Vertex but the downstream consumer should see a single coherent
			// {start, ...events..., done|error} sequence.
			stream.push({ type: "start", partial: output });

			// Wrap the stream consume in a narrow retry loop (see comment near
			// thinkingReplayRetryRe above). Each attempt rebuilds the watchdog and
			// resets output state so a retry is indistinguishable from a first try.
			retry: while (true) {
			if (thinkingRetryAttempt > 0) {
				// Reset output state so the retry is a clean attempt.
				output.content.length = 0;
				output.usage = {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				};
				output.stopReason = "stop";
				rawStopReason = undefined;
				idleAborted = false;
			}
			const idleController = new AbortController();
			if (userSignal) {
				if (userSignal.aborted) idleController.abort();
				else userSignal.addEventListener("abort", () => idleController.abort(), { once: true });
			}
			let lastEventAt = Date.now();
			const idleTimer = setInterval(() => {
				if (Date.now() - lastEventAt > idleTimeoutMs) {
					idleAborted = true;
					clearInterval(idleTimer);
					idleController.abort();
				}
			}, 5_000);

			const blocks = output.content as Block[];

			try {
				const anthropicStream = client.messages.stream({ ...params }, { signal: idleController.signal });

				for await (const event of anthropicStream) {
					lastEventAt = Date.now();
					if (event.type === "message_start") {
						output.usage.input = event.message.usage.input_tokens || 0;
						output.usage.output = event.message.usage.output_tokens || 0;
						output.usage.cacheRead = (event.message.usage as any).cache_read_input_tokens || 0;
						output.usage.cacheWrite = (event.message.usage as any).cache_creation_input_tokens || 0;
						output.usage.totalTokens =
							output.usage.input + output.usage.output + output.usage.cacheRead + output.usage.cacheWrite;
						calculateCost(model, output.usage);
					} else if (event.type === "content_block_start") {
						if (event.content_block.type === "text") {
							const block: Block = { type: "text", text: "", index: event.index };
							output.content.push(block);
							stream.push({ type: "text_start", contentIndex: output.content.length - 1, partial: output });
						} else if (event.content_block.type === "thinking") {
							const block: Block = {
								type: "thinking",
								thinking: "",
								thinkingSignature: "",
								index: event.index,
							};
							output.content.push(block);
							stream.push({ type: "thinking_start", contentIndex: output.content.length - 1, partial: output });
						} else if (event.content_block.type === "tool_use") {
							const block: Block = {
								type: "toolCall",
								id: event.content_block.id,
								name: event.content_block.name,
								arguments: event.content_block.input as Record<string, any>,
								partialJson: "",
								index: event.index,
							};
							output.content.push(block);
							stream.push({ type: "toolcall_start", contentIndex: output.content.length - 1, partial: output });
						}
					} else if (event.type === "content_block_delta") {
						const index = blocks.findIndex((b) => b.index === event.index);
						const block = blocks[index];
						if (!block) continue;

						if (event.delta.type === "text_delta" && block.type === "text") {
							block.text += event.delta.text;
							stream.push({ type: "text_delta", contentIndex: index, delta: event.delta.text, partial: output });
						} else if (event.delta.type === "thinking_delta" && block.type === "thinking") {
							block.thinking += event.delta.thinking;
							stream.push({
								type: "thinking_delta",
								contentIndex: index,
								delta: event.delta.thinking,
								partial: output,
							});
						} else if (event.delta.type === "input_json_delta" && block.type === "toolCall") {
							(block as any).partialJson += event.delta.partial_json;
							block.arguments = parseStreamingJson((block as any).partialJson);
							stream.push({
								type: "toolcall_delta",
								contentIndex: index,
								delta: event.delta.partial_json,
								partial: output,
							});
						} else if (event.delta.type === "signature_delta" && block.type === "thinking") {
							block.thinkingSignature = (block.thinkingSignature || "") + (event.delta as any).signature;
						}
					} else if (event.type === "content_block_stop") {
						const index = blocks.findIndex((b) => b.index === event.index);
						const block = blocks[index];
						if (!block) continue;

						delete (block as any).index;
						if (block.type === "text") {
							stream.push({ type: "text_end", contentIndex: index, content: block.text, partial: output });
						} else if (block.type === "thinking") {
							stream.push({ type: "thinking_end", contentIndex: index, content: block.thinking, partial: output });
						} else if (block.type === "toolCall") {
							block.arguments = parseStreamingJson((block as any).partialJson);
							delete (block as any).partialJson;
							stream.push({ type: "toolcall_end", contentIndex: index, toolCall: block, partial: output });
						}
					} else if (event.type === "message_delta") {
						if ((event.delta as any).stop_reason) {
							rawStopReason = (event.delta as any).stop_reason;
							output.stopReason = mapStopReason(rawStopReason!);
						}
						// Update usage from message_delta
						if ((event.usage as any).input_tokens != null) {
							output.usage.input = (event.usage as any).input_tokens;
						}
						if ((event.usage as any).output_tokens != null) {
							output.usage.output = (event.usage as any).output_tokens;
						}
						if ((event.usage as any).cache_read_input_tokens != null) {
							output.usage.cacheRead = (event.usage as any).cache_read_input_tokens;
						}
						if ((event.usage as any).cache_creation_input_tokens != null) {
							output.usage.cacheWrite = (event.usage as any).cache_creation_input_tokens;
						}
						output.usage.totalTokens =
							output.usage.input + output.usage.output + output.usage.cacheRead + output.usage.cacheWrite;
						calculateCost(model, output.usage);
					}
				}
			} catch (innerErr) {
				// Decide whether this is the narrow retryable case BEFORE the
				// outer catch sees it. Only retry when:
				//   - status 400 with the thinking-mutation message,
				//   - we haven't exceeded VERTEX_CLAUDE_THINKING_RETRY_MAX,
				//   - the caller hasn't aborted and we didn't idle-abort,
				//   - no output tokens were emitted (cheap retry).
				const e = innerErr as any;
				const innerMsg = innerErr instanceof Error ? innerErr.message : String(innerErr);
				const innerApiMsg = e?.error?.error?.message ?? e?.error?.message ?? "";
				const innerStatus = e?.status;
				const combined = `${innerMsg} ${innerApiMsg}`;
				if (
					innerStatus === 400
					&& thinkingReplayRetryRe.test(combined)
					&& thinkingRetryAttempt < maxThinkingRetries
					&& !userSignal?.aborted
					&& !idleAborted
					&& output.usage.output === 0
				) {
					thinkingRetryAttempt++;
					await new Promise((r) => setTimeout(r, 250 * thinkingRetryAttempt));
					continue retry;
				}
				throw innerErr;
			} finally {
				clearInterval(idleTimer);
			}

			break; // success — leave the retry loop
			} // end retry: while

			if (userSignal?.aborted) {
				throw new Error("Request was aborted");
			}

			if (output.stopReason === "aborted" || output.stopReason === "error") {
				const u = output.usage;
				const last = output.content[output.content.length - 1] as any;
				const lastInfo = last
					? `lastBlock=${last.type}` +
						(last.type === "text" ? `(${(last.text ?? "").length} chars)` : "") +
						(last.type === "thinking" ? `(${(last.thinking ?? "").length} chars)` : "") +
						(last.type === "toolCall" ? `(${last.name})` : "")
					: "no content emitted";
				// A `refusal` raw reason is a deterministic Anthropic safety refusal —
				// the stream completed normally, the model just declined. Say so plainly
				// so a user seeing this in the UI knows retrying the same context is
				// pointless (vs. a transport error, which is worth a retry).
				const rawInfo = rawStopReason ? ` (raw=${rawStopReason})` : "";
				const refusalInfo =
					rawStopReason === "refusal"
						? "the model refused to respond (Anthropic safety refusal); retrying the same context will not help. "
						: "";
				throw new Error(
					`Vertex stream ended with stopReason=${output.stopReason}${rawInfo}; ${refusalInfo}` +
						`tokens=${u.totalTokens} (in=${u.input}, out=${u.output}, cacheRead=${u.cacheRead}, cacheWrite=${u.cacheWrite}); ` +
						`${lastInfo}`,
				);
			}

			stream.push({ type: "done", reason: output.stopReason as "stop" | "length" | "toolUse", message: output });
			stream.end();
		} catch (error) {
			// Clean up any index properties
			for (const block of output.content) delete (block as any).index;
			output.stopReason = options?.signal?.aborted ? "aborted" : "error";

			let msg: string;
			if (error instanceof Error) {
				msg = error.message;
				const anyErr = error as any;
				if (anyErr.status) msg = `[HTTP ${anyErr.status}] ${msg}`;
				const apiMsg = anyErr.error?.error?.message ?? anyErr.error?.message;
				if (apiMsg && !msg.includes(String(apiMsg))) msg += ` :: ${apiMsg}`;
				const reqId =
					anyErr.headers?.["x-request-id"] ?? anyErr.headers?.["request-id"] ?? anyErr.request_id;
				if (reqId) msg += ` (request-id=${reqId})`;
			} else {
				msg = JSON.stringify(error);
			}
			if (idleAborted && !options?.signal?.aborted) {
				msg =
					`Vertex stream idle for >${idleTimeoutMs}ms (likely upstream stream-idle-timeout; ` +
					`see anthropics/claude-code#49619). Underlying error: ${msg}`;
			}
			msg += ` | usage: total=${output.usage.totalTokens}, blocks=${output.content.length}`;
			output.errorMessage = msg;
			stream.push({ type: "error", reason: output.stopReason, error: output });
			stream.end();
		}
	})();

	return stream;
}

// =============================================================================
// Extension Entry Point
// =============================================================================

export default function (pi: ExtensionAPI) {
	const projectInfo = resolveProjectId();
	if (!projectInfo || !hasAdcCredentials()) {
		return;
	}

	// Get region from environment for baseUrl (used for display, SDK handles actual endpoint)
	const region = process.env.GOOGLE_CLOUD_LOCATION || process.env.CLOUD_ML_REGION || "us-east5";

	pi.registerProvider("google-vertex-claude", {
		baseUrl: `https://${region}-aiplatform.googleapis.com`, // Display URL, SDK handles actual endpoint
		apiKey: projectInfo.envVar, // Env var for detection
		api: "vertex-claude-api", // Custom API identifier

		models: VERTEX_CLAUDE_MODELS,

		streamSimple: streamVertexClaude,
	});
}
