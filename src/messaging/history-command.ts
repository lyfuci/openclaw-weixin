/**
 * Weixin `/history` 指令处理模块
 *
 * 让当前微信私聊用户检索「自己与当前 OpenClaw Bot 的对话历史」。仅读取当前
 * peer 已解析出的 session transcript，按 accountId + channel + peer 隔离：
 *
 * - `/history <关键词>`     跨消息精确关键词检索，最多 5 条，按时间倒序
 * - `/history --last <N>`   返回当前对话最近 N 条可见消息（N ∈ [1, 20]）
 * - 无参数                   返回简短中文帮助
 *
 * 安全约束：
 * - session/transcript 路径完全由 OpenClaw plugin-sdk 依据 (storePath, sessionKey)
 *   解析，调用方（process-message）在鉴权通过后才会调用本模块，且 sessionKey 由
 *   请求者自己的 peer id 推导，因此天然无法跨 peer/account/channel。
 * - 只返回 user/assistant 的可见文本；system / tool / 内部结构块（tool_use、
 *   tool_result、thinking、media 等）一律过滤，避免泄露工具参数、凭证、路径等。
 * - transcript 读取有字节上界，避免读完超长会话或整个 `~/.openclaw`。
 */
import fs from "node:fs";
import path from "node:path";

import {
  loadSessionStore,
  resolveSessionStoreEntry,
  resolveSessionTranscriptPathInDir,
} from "openclaw/plugin-sdk/session-store-runtime";

import { logger } from "../util/logger.js";

import { sendMessageWeixin } from "./send.js";

/** 关键词检索返回的最大条数。 */
export const MAX_KEYWORD_RESULTS = 5;
/** `--last N` 的下界与上界。 */
export const MIN_LAST = 1;
export const MAX_LAST = 20;
/** transcript 尾部最多读取的字节数（有界扫描）。 */
export const MAX_SCAN_BYTES = 1024 * 1024;
/** 单条消息片段的最大展示长度。 */
export const SNIPPET_MAX = 80;

/** 一条对当前用户可见的历史消息。 */
export interface HistoryMessage {
  role: "user" | "assistant";
  text: string;
  timestamp?: number;
}

/** 解析后的指令意图。 */
export type HistoryArgs =
  | { mode: "help" }
  | { mode: "search"; keyword: string }
  | { mode: "last"; n: number }
  | { mode: "error"; message: string };

// ---------------------------------------------------------------------------
// 纯函数：transcript 行解析与可见文本抽取
// ---------------------------------------------------------------------------

/**
 * 从一条 transcript message 中抽取「用户可见文本」。
 * 只接受纯文本内容（字符串 content / message.text / content 数组中的 text 块），
 * 主动忽略 tool_use / tool_result / thinking / image 等结构块。
 */
export function extractVisibleText(message: unknown): string | null {
  if (!message || typeof message !== "object") return null;
  const record = message as { content?: unknown; text?: unknown };

  if (typeof record.content === "string") {
    const trimmed = record.content.trim();
    return trimmed || null;
  }
  if (typeof record.text === "string") {
    const trimmed = record.text.trim();
    if (trimmed) return trimmed;
  }
  if (!Array.isArray(record.content)) return null;

  const parts: string[] = [];
  for (const block of record.content) {
    if (!block || typeof block !== "object") continue;
    const b = block as { type?: unknown; text?: unknown };
    if (b.type !== "text") continue;
    if (typeof b.text === "string" && b.text.trim()) parts.push(b.text.trim());
  }
  const joined = parts.join("\n").trim();
  return joined || null;
}

/**
 * 解析一行 transcript JSONL。返回 null 表示该行应被跳过
 * （无法解析、非 user/assistant、或无可见文本）。
 */
export function parseTranscriptLine(line: string): HistoryMessage | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;
  const message = (parsed as { message?: unknown }).message;
  if (!message || typeof message !== "object") return null;
  const role = (message as { role?: unknown }).role;
  if (role !== "user" && role !== "assistant") return null;

  const text = extractVisibleText(message);
  if (!text) return null;

  const rawTs = (message as { timestamp?: unknown }).timestamp;
  const timestamp =
    typeof rawTs === "number" && Number.isFinite(rawTs) ? rawTs : undefined;

  return { role, text, ...(timestamp !== undefined ? { timestamp } : {}) };
}

// ---------------------------------------------------------------------------
// transcript 文件定位与有界读取
// ---------------------------------------------------------------------------

/** 依据 (storePath, sessionKey) 解析当前会话 transcript 文件路径。 */
function resolveTranscriptFilePath(params: {
  sessionKey?: string;
  storePath?: string;
}): string | null {
  const sessionKey = params.sessionKey?.trim();
  const storePath = params.storePath?.trim();
  if (!sessionKey || !storePath) return null;

  let entry: { sessionId?: string; sessionFile?: string } | undefined;
  try {
    const store = loadSessionStore(storePath, { skipCache: true });
    entry = resolveSessionStoreEntry({ store, sessionKey }).existing;
  } catch {
    return null;
  }
  if (!entry?.sessionId) return null;

  const sessionsDir = path.dirname(storePath);

  // 优先使用登记的 sessionFile，但必须落在 sessionsDir 内（防目录穿越）。
  const candidate = typeof entry.sessionFile === "string" ? entry.sessionFile.trim() : "";
  if (candidate) {
    const resolved = path.resolve(sessionsDir, candidate);
    if (resolved === sessionsDir || resolved.startsWith(sessionsDir + path.sep)) {
      return resolved;
    }
  }
  try {
    return resolveSessionTranscriptPathInDir(entry.sessionId, sessionsDir);
  } catch {
    return null;
  }
}

/** 读取 transcript 文件尾部（至多 maxBytes 字节），返回完整的文本行。 */
function readTranscriptTail(filePath: string, maxBytes: number): string[] {
  let stat: fs.Stats;
  try {
    stat = fs.statSync(filePath);
  } catch {
    return [];
  }
  if (!stat.isFile() || stat.size === 0) return [];

  const start = Math.max(0, stat.size - maxBytes);
  const length = stat.size - start;
  const fd = fs.openSync(filePath, "r");
  try {
    const buf = Buffer.alloc(length);
    fs.readSync(fd, buf, 0, length, start);
    let text = buf.toString("utf-8");
    // 若从中间截断，丢弃可能不完整的首行。
    if (start > 0) {
      const nl = text.indexOf("\n");
      text = nl >= 0 ? text.slice(nl + 1) : "";
    }
    return text.split("\n").map((l) => l.trim()).filter(Boolean);
  } finally {
    fs.closeSync(fd);
  }
}

/**
 * 读取当前 peer 会话的可见 user/assistant 消息（按时间正序）。
 * 定位失败或文件缺失时返回空数组，不抛异常。
 */
export function readSessionMessages(params: {
  agentId?: string;
  sessionKey?: string;
  storePath?: string;
  maxBytes?: number;
}): HistoryMessage[] {
  const filePath = resolveTranscriptFilePath(params);
  if (!filePath) return [];
  const lines = readTranscriptTail(filePath, params.maxBytes ?? MAX_SCAN_BYTES);
  const out: HistoryMessage[] = [];
  for (const line of lines) {
    const msg = parseTranscriptLine(line);
    if (msg) out.push(msg);
  }
  return out;
}

// ---------------------------------------------------------------------------
// 纯函数：参数解析、检索、格式化
// ---------------------------------------------------------------------------

/** 解析 `/history` 后面的参数串。 */
export function parseHistoryArgs(rawArgs: string): HistoryArgs {
  const args = rawArgs.trim();
  if (!args) return { mode: "help" };

  if (args === "--last" || args.startsWith("--last ") || args.startsWith("--last\t")) {
    const rest = args.slice("--last".length).trim();
    const n = Number.parseInt(rest, 10);
    if (!rest || !Number.isInteger(n) || n < MIN_LAST) {
      return {
        mode: "error",
        message: `⚠️ 用法：/history --last <N>，N 为 ${MIN_LAST}-${MAX_LAST} 的整数。`,
      };
    }
    return { mode: "last", n: Math.min(n, MAX_LAST) };
  }

  return { mode: "search", keyword: args };
}

/** 关键词检索：不区分大小写的子串匹配，返回最多 limit 条、按时间倒序。 */
export function searchMessages(
  messages: HistoryMessage[],
  keyword: string,
  limit = MAX_KEYWORD_RESULTS,
): HistoryMessage[] {
  const needle = keyword.toLowerCase();
  const matches = messages.filter((m) => m.text.toLowerCase().includes(needle));
  return matches.reverse().slice(0, limit);
}

/** 取最近 n 条（按时间正序返回）。 */
export function takeRecent(messages: HistoryMessage[], n: number): HistoryMessage[] {
  if (n <= 0) return [];
  return messages.slice(-n);
}

/** 将时间戳格式化为本地 `YYYY-MM-DD HH:MM`。 */
export function formatTimestamp(ts?: number): string {
  if (ts === undefined) return "未知时间";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return "未知时间";
  const pad = (x: number) => String(x).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function directionLabel(role: HistoryMessage["role"]): string {
  return role === "user" ? "👤 你" : "🤖 助手";
}

function snippet(text: string, max = SNIPPET_MAX): string {
  const collapsed = text.replace(/\s+/g, " ").trim();
  return collapsed.length > max ? `${collapsed.slice(0, max)}…` : collapsed;
}

/** 无参数时的帮助文案。 */
export function formatHelp(): string {
  return [
    "📖 历史消息检索",
    "",
    "用法：",
    "• /history <关键词>      搜索历史消息（最多 5 条，按时间倒序）",
    `• /history --last <N>    显示最近 N 条消息（N 为 ${MIN_LAST}-${MAX_LAST}）`,
  ].join("\n");
}

/** 关键词检索结果文案。 */
export function formatSearchResults(keyword: string, hits: HistoryMessage[]): string {
  if (hits.length === 0) return `🔍 未找到包含 “${keyword}” 的历史消息。`;
  const lines = [`🔍 “${keyword}” 的历史记录（${hits.length} 条，按时间倒序）：`, ""];
  hits.forEach((m, i) => {
    lines.push(`${i + 1}. [${formatTimestamp(m.timestamp)}] ${directionLabel(m.role)}：${snippet(m.text)}`);
  });
  return lines.join("\n");
}

/** 最近消息文案（时间正序）。 */
export function formatRecent(messages: HistoryMessage[]): string {
  if (messages.length === 0) return "🕐 当前对话暂无可显示的历史消息。";
  const lines = [`🕐 最近 ${messages.length} 条消息：`, ""];
  for (const m of messages) {
    lines.push(`[${formatTimestamp(m.timestamp)}] ${directionLabel(m.role)}：${snippet(m.text)}`);
  }
  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// 指令识别 + 编排
// ---------------------------------------------------------------------------

function splitCommand(body: string): { command: string; args: string } {
  const trimmed = body.trim();
  const sp = trimmed.indexOf(" ");
  return sp === -1
    ? { command: trimmed, args: "" }
    : { command: trimmed.slice(0, sp), args: trimmed.slice(sp + 1) };
}

/** 判断消息体是否为 `/history` 指令。 */
export function isHistoryCommandBody(body: string): boolean {
  return splitCommand(body).command.toLowerCase() === "/history";
}

/** 取出 `/history` 后面的参数串。 */
export function extractHistoryArgs(body: string): string {
  return splitCommand(body).args;
}

/** 编排上下文，由 process-message 在鉴权通过后注入。 */
export interface HistoryCommandContext {
  /** `/history` 后面的原始参数串。 */
  args: string;
  to: string;
  contextToken?: string;
  baseUrl: string;
  token?: string;
  /** 当前 peer 解析出的路由/存储信息。 */
  agentId?: string;
  sessionKey?: string;
  storePath?: string;
  errLog?: (msg: string) => void;
  /** 测试注入点：覆盖真实 transcript 读取。 */
  readMessages?: (params: {
    agentId?: string;
    sessionKey?: string;
    storePath?: string;
  }) => HistoryMessage[];
}

/**
 * 处理一条 `/history` 指令：解析参数 → 读取当前会话可见消息 → 检索/裁剪 → 回复。
 * 任何读取/解析错误都会被吞掉并回以中文错误提示，绝不抛给上层管道。
 */
export async function handleHistoryCommand(ctx: HistoryCommandContext): Promise<void> {
  const parsed = parseHistoryArgs(ctx.args);
  let reply: string;

  try {
    if (parsed.mode === "help") {
      reply = formatHelp();
    } else if (parsed.mode === "error") {
      reply = parsed.message;
    } else {
      const read = ctx.readMessages ?? readSessionMessages;
      const messages = read({
        agentId: ctx.agentId,
        sessionKey: ctx.sessionKey,
        storePath: ctx.storePath,
      });
      reply =
        parsed.mode === "search"
          ? formatSearchResults(parsed.keyword, searchMessages(messages, parsed.keyword))
          : formatRecent(takeRecent(messages, parsed.n));
    }
  } catch (err) {
    logger.error(`[weixin] /history failed: ${String(err)}`);
    ctx.errLog?.(`history command error: ${String(err)}`);
    reply = "❌ 历史检索失败，请稍后重试。";
  }

  await sendMessageWeixin({
    to: ctx.to,
    text: reply,
    opts: { baseUrl: ctx.baseUrl, token: ctx.token, contextToken: ctx.contextToken },
  });
}
