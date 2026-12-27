import { afterEach, describe, expect, it, vi } from 'vitest';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  FastJevCompaction,
  createAsker,
  resolveConfig,
  resolveFallback,
  serializeCompaction,
  toCompactionMessages,
  type NativeMessage,
} from '../src/plugin.js';
import type { Logger } from '../src/log.js';

const temporaryDirectories: string[] = [];

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  for (const directory of temporaryDirectories.splice(0)) {
    rmSync(directory, { recursive: true, force: true });
  }
});

describe('resolveConfig', () => {
  it('selects the local backend', () => {
    const config = resolveConfig({ backend: 'local', localConcurrency: 4, logFile: '/tmp/jev.log' });
    expect(config.backend).toBe('local');
    expect(config.localConcurrency).toBe(4);
    expect(config.logFile).toBe('/tmp/jev.log');
  });

  it('selects System One and applies conservative local request defaults', () => {
    const config = resolveConfig({ backend: 'systemone', localModel: 'tev1:0.8b' });
    expect(config.backend).toBe('systemone');
    expect(config.maxStateTokens).toBe(8_000);
    expect(config.maxRequestTokens).toBe(12_500);
    expect(config.maxCallsPerBatch).toBe(32);
    expect(resolveConfig({
      backend: 'systemone', maxStateTokens: 4000, maxRequestTokens: 5000, maxCallsPerBatch: 8,
    })).toMatchObject({ maxStateTokens: 4000, maxRequestTokens: 5000, maxCallsPerBatch: 8 });
  });

  it('passes System One request caps through when set', () => {
    const config = resolveConfig({
      backend: 'systemone', localModel: 'tev1:0.8b',
      maxRequestBytes: 131_072, maxQuestions: 96,
    });
    expect(config.maxRequestBytes).toBe(131_072);
    expect(config.maxQuestions).toBe(96);
  });

  it('leaves System One request caps to client defaults when unset', () => {
    const config = resolveConfig({ backend: 'systemone', localModel: 'tev1:0.8b' });
    expect(config.maxRequestBytes).toBeUndefined();
    expect(config.maxQuestions).toBeUndefined();
  });

  it('passes fallback context and timeout through when set', () => {
    const config = resolveConfig({
      backend: 'systemone',
      localModel: 'decision_text',
      fallbackContextTokens: 256_000,
      fallbackTimeoutMs: 450_000,
      fallbackReasoningEffort: 'none',
    });
    expect(config.fallbackContextTokens).toBe(256_000);
    expect(config.fallbackTimeoutMs).toBe(450_000);
    expect(config.fallbackReasoningEffort).toBe('none');
  });

  it('carries a local bearer token without conflating it with the TypeSafe key', () => {
    const config = resolveConfig({ backend: 'local', localApiKey: 'sk-proxy', apiKey: 'sk-typesafe' });
    expect(config.localApiKey).toBe('sk-proxy');
    expect(config.apiKey).toBe('sk-typesafe');
  });
});

describe('resolveFallback', () => {
  const eventModel = { id: 'orchestrator', providerID: 'berrion-garden' };

  it("resolves 'self' to the event model at its looked-up context", () => {
    const config = resolveConfig({
      fallbackModel: 'self',
      fallbackContextTokens: 256_000,
    });
    const lookup = vi.fn((providerID: string, modelID: string) =>
      providerID === 'berrion-garden' && modelID === 'orchestrator' ? 384_000 : undefined,
    );

    expect(resolveFallback(config, eventModel, lookup)).toEqual({
      model: 'orchestrator',
      contextTokens: 384_000,
    });
    expect(lookup).toHaveBeenCalledWith('berrion-garden', 'orchestrator');
  });

  it("falls back to fallbackContextTokens for 'self' when the lookup misses", () => {
    const config = resolveConfig({
      fallbackModel: 'self',
      fallbackContextTokens: 384_000,
    });

    expect(resolveFallback(config, eventModel, () => undefined)).toEqual({
      model: 'orchestrator',
      contextTokens: 384_000,
    });
  });

  it("returns no fallback for 'self' when there is no event model", () => {
    const config = resolveConfig({ fallbackModel: 'self', fallbackContextTokens: 384_000 });
    const lookup = vi.fn(() => 384_000);

    expect(resolveFallback(config, undefined, lookup)).toBeUndefined();
    expect(lookup).not.toHaveBeenCalled();
  });

  it('keeps an explicit fallback model and its configured context unchanged', () => {
    const config = resolveConfig({
      fallbackModel: 'summarizer',
      fallbackContextTokens: 256_000,
    });

    expect(resolveFallback(config, eventModel, () => 384_000)).toEqual({
      model: 'summarizer',
      contextTokens: 256_000,
    });
  });

  it('returns no fallback when fallbackModel is unset', () => {
    expect(resolveFallback(resolveConfig({}), eventModel, () => 384_000)).toBeUndefined();
  });
});

describe('OpenCode V2 adapter', () => {
  const messages: NativeMessage[] = [
    {
      id: 'm1',
      role: 'user',
      content: [{ type: 'text', text: 'Fix the test' }],
    },
    {
      id: 'm2',
      role: 'assistant',
      content: [
        { type: 'text', text: 'Checking.' },
        {
          type: 'tool-call',
          id: 'call-1',
          name: 'read',
          input: { filePath: 'a.ts' },
        },
      ],
    },
    {
      id: 'm3',
      role: 'tool',
      content: [
        {
          type: 'tool-result',
          id: 'call-1',
          result: { type: 'text', value: 'long output' },
        },
      ],
    },
  ];

  it('maps V2 tool calls and results into the compaction core', () => {
    const transcript = toCompactionMessages(messages);
    expect(transcript[1]?.toolUses[0]).toMatchObject({
      tool_use_id: 'call-1',
      tool: 'read',
      input: { filePath: 'a.ts' },
    });
    expect(transcript[2]?.toolResults?.[0]).toMatchObject({
      tool_use_id: 'call-1',
      text: 'long output',
    });
  });

  it('serializes retained messages without model rewriting', () => {
    const summary = serializeCompaction(toCompactionMessages(messages));
    expect(summary).toContain('Fix the test');
    expect(summary).toContain('Checking.');
    expect(summary).toContain('[tool-call id=call-1 name=read]');
    expect(summary).toContain('long output');
  });

  it('calls the local backend from the V2 compaction hook when a completed tool call is eligible', async () => {
    vi.spyOn(console, 'info').mockImplementation(() => undefined);
    const logDirectory = mkdtempSync(join(tmpdir(), 'fast-jev-plugin-test-'));
    temporaryDirectories.push(logDirectory);
    const logFile = join(logDirectory, 'plugin.log');
    const fetchMock = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) =>
      new Response(
        JSON.stringify({
          choices: [
            {
              logprobs: {
                content: [
                  {
                    top_logprobs: [
                      { token: 'A', logprob: -2 },
                      { token: 'B', logprob: -0.1 },
                    ],
                  },
                ],
              },
            },
          ],
          usage: { prompt_tokens: 20 },
        }),
        { status: 200 },
      ),
    );
    vi.stubGlobal('fetch', fetchMock);

    let compactionHook: ((event: Record<string, unknown>) => Promise<void>) | undefined;
    await FastJevCompaction.setup({
      options: {
        backend: 'local',
        preserveRecentMessages: 0,
        minReductionRatio: 0,
        localApiKey: 'sk-test-key',
        logFile,
      },
      session: {
        async hook(name: string, callback: (event: Record<string, unknown>) => Promise<void>) {
          if (name === 'compaction') compactionHook = callback;
          return { dispose: async () => undefined };
        },
      },
    } as never);

    expect(compactionHook).toBeTypeOf('function');

    const event: Record<string, unknown> = {
      sessionID: 'ses_test',
      messages,
    };
    await compactionHook!(event);

    expect(fetchMock).toHaveBeenCalledTimes(2);
    for (const call of fetchMock.mock.calls) {
      expect((call[1]?.headers as Record<string, string>).authorization).toBe('Bearer sk-test-key');
    }
    expect(event.result).toMatchObject({
      metadata: {
        plugin: 'fast-jev-compaction-opencode',
        backend: 'local',
        calls: 1,
        candidateCalls: 1,
        pinned: 0,
        jevBatches: 1,
      },
    });

    const log = readFileSync(logFile, 'utf8');
    expect(log).toContain('"backend":"local"');
    expect(log).toContain('"apiKey":"set"');
    expect(log).not.toContain('sk-test-key');
    expect(log).toContain('"parts":{"text":2,"tool-call":1,"tool-result":1}');
    expect(log).toContain('"candidates":1');
    expect(log).toContain('"question":"call_t1"');
    expect(log).toContain('"outcome":"override"');
    expect(log).not.toContain('Fix the test');
    expect(log).not.toContain('long output');
  });

  it('uses one System One request for both compaction questions', async () => {
    vi.spyOn(console, 'info').mockImplementation(() => undefined);
    const logDirectory = mkdtempSync(join(tmpdir(), 'fast-jev-systemone-test-'));
    temporaryDirectories.push(logDirectory);
    const logFile = join(logDirectory, 'plugin.log');
    const fetchMock = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) =>
      new Response(JSON.stringify({
        answers: {
          call_t1: { type: 'noul', noul: 0.1 },
          result_t1: { type: 'noul', noul: 0.1 },
        },
      })),
    );
    vi.stubGlobal('fetch', fetchMock);
    let hook: ((event: Record<string, unknown>) => Promise<void>) | undefined;
    await FastJevCompaction.setup({
      options: {
        backend: 'systemone',
        localBaseUrl: 'http://127.0.0.1:11434/v1',
        localModel: 'tev1:0.8b',
        localApiKey: 'sk-proxy-only',
        preserveRecentMessages: 0,
        minReductionRatio: 0,
        logFile,
      },
      session: {
        async hook(name: string, callback: (event: Record<string, unknown>) => Promise<void>) {
          if (name === 'compaction') hook = callback;
          return { dispose: async () => undefined };
        },
      },
    } as never);

    const event: Record<string, unknown> = { sessionID: 'ses_systemone', messages };
    await hook!(event);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe('http://127.0.0.1:11434/v1/systemone');
    expect((init?.headers as Record<string, string>).authorization).toBe('Bearer sk-proxy-only');
    const body = JSON.parse(String(init?.body));
    expect(body.model).toBe('tev1:0.8b');
    expect(Object.keys(body.questions)).toEqual(['call_t1', 'result_t1']);
    expect(body.state.history).toBeInstanceOf(Array);
    expect(event.result).toMatchObject({
      metadata: {
        backend: 'systemone',
        candidateCalls: 1,
        callsDropped: 1,
        jevBatches: 1,
      },
    });
    const log = readFileSync(logFile, 'utf8');
    expect(log).toContain('"backend":"systemone"');
    expect(log).toContain('"model":"tev1:0.8b"');
    expect(log).not.toContain('sk-proxy-only');
    expect(log).not.toContain('Fix the test');
    expect(log).toContain('"outcome":"override"');
  });

  it('falls back without contacting the server when System One has no model ID', async () => {
    vi.spyOn(console, 'info').mockImplementation(() => undefined);
    const logDirectory = mkdtempSync(join(tmpdir(), 'fast-jev-systemone-test-'));
    temporaryDirectories.push(logDirectory);
    const logFile = join(logDirectory, 'plugin.log');
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    let hook: ((event: Record<string, unknown>) => Promise<void>) | undefined;
    await FastJevCompaction.setup({
      options: { backend: 'systemone', preserveRecentMessages: 0, logFile },
      session: {
        async hook(name: string, callback: (event: Record<string, unknown>) => Promise<void>) {
          if (name === 'compaction') hook = callback;
          return { dispose: async () => undefined };
        },
      },
    } as never);

    const event: Record<string, unknown> = { sessionID: 'ses_missing_model', messages };
    await hook!(event);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(event.result).toBeUndefined();
    expect(readFileSync(logFile, 'utf8')).toContain('"reason":"missing-local-model"');
  });

  it('logs when no completed tool call is eligible without contacting the local backend', async () => {
    vi.spyOn(console, 'info').mockImplementation(() => undefined);
    const logDirectory = mkdtempSync(join(tmpdir(), 'fast-jev-plugin-test-'));
    temporaryDirectories.push(logDirectory);
    const logFile = join(logDirectory, 'plugin.log');
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    let compactionHook: ((event: Record<string, unknown>) => Promise<void>) | undefined;
    await FastJevCompaction.setup({
      options: { backend: 'local', logFile },
      session: {
        async hook(name: string, callback: (event: Record<string, unknown>) => Promise<void>) {
          if (name === 'compaction') compactionHook = callback;
          return { dispose: async () => undefined };
        },
      },
    } as never);

    await compactionHook!({ sessionID: 'ses_no_candidates', messages });

    expect(fetchMock).not.toHaveBeenCalled();
    expect(readFileSync(logFile, 'utf8')).toContain(
      '"reason":"no-eligible-completed-tool-calls"',
    );
  });

  it("summarizes with the session model when fallbackModel is 'self'", async () => {
    vi.spyOn(console, 'info').mockImplementation(() => undefined);
    const logDirectory = mkdtempSync(join(tmpdir(), 'fast-jev-self-fallback-test-'));
    temporaryDirectories.push(logDirectory);
    const logFile = join(logDirectory, 'plugin.log');
    const fetchMock = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) =>
      new Response(
        JSON.stringify({ choices: [{ message: { content: 'checkpoint summary' } }] }),
        { status: 200 },
      ),
    );
    vi.stubGlobal('fetch', fetchMock);
    let hook: ((event: Record<string, unknown>) => Promise<void>) | undefined;
    await FastJevCompaction.setup({
      options: {
        backend: 'systemone',
        preserveRecentMessages: 0,
        fallbackModel: 'self',
        fallbackBaseUrl: 'http://127.0.0.1:1234/v1',
        fallbackContextTokens: 256_000,
        logFile,
      },
      model: {
        async list() {
          return {
            data: [
              {
                providerID: 'berrion-garden',
                id: 'orchestrator',
                modelID: 'orchestrator',
                limit: { context: 384_000, output: 32_000 },
              },
            ],
          };
        },
      },
      session: {
        async hook(name: string, callback: (event: Record<string, unknown>) => Promise<void>) {
          if (name === 'compaction') hook = callback;
          return { dispose: async () => undefined };
        },
      },
    } as never);

    const event: Record<string, unknown> = {
      sessionID: 'ses_self_fallback',
      model: { id: 'orchestrator', providerID: 'berrion-garden' },
      messages,
    };
    await hook!(event);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const body = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body));
    expect(body.model).toBe('orchestrator');
    expect(event.result).toMatchObject({
      summary: 'checkpoint summary',
      metadata: { fallback: 'chunked-summary', model: 'orchestrator' },
    });
    expect(readFileSync(logFile, 'utf8')).toContain('"fallbackModel":"self"');
  });
});

describe('createAsker', () => {
  it('caps concurrent System One requests at localConcurrency', async () => {
    let inFlight = 0;
    let peak = 0;
    const fetchMock = vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      inFlight += 1;
      peak = Math.max(peak, inFlight);
      await new Promise((resolve) => setTimeout(resolve, 20));
      inFlight -= 1;
      const body = JSON.parse(String(init?.body)) as { questions: Record<string, unknown> };
      const answers = Object.fromEntries(
        Object.keys(body.questions).map((name) => [name, { noul: 0.4 }]),
      );
      return new Response(JSON.stringify({ answers }), { status: 200 });
    });
    vi.stubGlobal('fetch', fetchMock);

    const config = resolveConfig({
      backend: 'systemone',
      localModel: 'decision_text',
      localConcurrency: 2,
    });
    const asker = createAsker(config, { info() {}, warn() {}, error() {} } as Logger);

    const state = { context: 'Fix tests', goal: 'Keep evidence', history: [] };
    const questions = { call_t1: { type: 'noul' as const, instructions: 'Keep the call?' } };
    await Promise.all([1, 2, 3, 4].map(() => asker.ask(state, questions)));

    expect(peak).toBe(2);
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it('splits System One questions by the configured maxQuestions', async () => {
    const fetchMock = vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body)) as { questions: Record<string, unknown> };
      const answers = Object.fromEntries(
        Object.keys(body.questions).map((name) => [name, { noul: 0.4 }]),
      );
      return new Response(JSON.stringify({ answers }), { status: 200 });
    });
    vi.stubGlobal('fetch', fetchMock);

    const config = resolveConfig({
      backend: 'systemone',
      localModel: 'decision_text',
      maxQuestions: 2,
    });
    const asker = createAsker(config, { info() {}, warn() {}, error() {} } as Logger);

    const state = { context: 'Fix tests', goal: 'Keep evidence', history: [] };
    const questions = {
      call_a: { type: 'noul' as const, instructions: 'Keep a?' },
      call_b: { type: 'noul' as const, instructions: 'Keep b?' },
      call_c: { type: 'noul' as const, instructions: 'Keep c?' },
    };
    const result = await asker.ask(state, questions);

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(Object.keys(result.answers)).toHaveLength(3);
  });
});
