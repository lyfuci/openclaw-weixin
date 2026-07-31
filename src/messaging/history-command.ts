/**
 * Weixin `/history` 指令处理模块
 *
 * 让当前微信私聊用户检索「自己与当前 OpenClaw Bot 的对话历史」。检索范围覆盖同一
 * 直接对话 lineage：当前 session 以及 `/new`、`/reset` 之前归档下来的历史 session，
 * 严格按 accountId + channel + peer 隔离：
 *
 * - `/history <关键词>`     跨 lineage 全部消息精确关键词检索，最多 5 条，按时间倒序
 * - `/history --last <N>`   返回同一 lineage 最近 N 条可见消息（N ∈ [1, 20]）
 * - 无参数                   返回简短中文帮助
 *
 * 安全约束：
 * - lineage 只来自当前 peer session entry 的官方字段 `usageFamilySessionIds`
 *   （含 `sessionId` 自身），绝不扫描整个 sessions 目录去「猜」归属；目录列举仅用来
 *   为 lineage 内的 session id 找回带时间戳的归档 transcript，命中条件是解析出的
 *   base sessionId 必须落在该 lineage 集合内。
 * - session/transcript 路径由 (storePath, sessionKey) 解析，调用方（process-message）
 *   在鉴权通过后才会调用本模块，sessionKey 由请求者自己的 peer id 推导，因此天然
 *   无法跨 peer/account/channel；其它 peer/account 的 session id 不在 lineage 集合内，
 *   自然被排除。
 * - 只读取 primary `<id>.jsonl` 与 `/new`、`/reset` 归档 `<id>.jsonl.reset.<iso>`；
 *   主动排除 `.deleted.*`、`.trajectory.*`、compaction checkpoint、`.bak.*` 等工件。
 * - 只返回 user/assistant 的可见文本；system / tool / 内部结构块（tool_use、
 *   tool_result、thinking、media 等）一律过滤，避免泄露工具参数、凭证、路径等。
 * - transcript 读取有单文件字节上界、总字节预算与文件数量上界，避免读完超长会话
 *   或整个 sessions 目录；所有落地路径都必须限制在同一 sessions 目录内。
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
/** 单个 transcript 文件尾部最多读取的字节数（有界扫描）。 */
export const MAX_SCAN_BYTES = 1024 * 1024;
/** 单次 `/history` 跨整个 lineage 读取的总字节预算。 */
export const MAX_TOTAL_SCAN_BYTES = 4 * 1024 * 1024;
/** 单次 `/history` 最多打开的 transcript 文件数（含当前 + 归档）。 */
export const MAX_LINEAGE_FILES = 20;
/** 单条消息片段的最大展示长度。 */
export const SNIPPET_MAX = 80;

/** 合法 session id：与 plugin-sdk `SAFE_SESSION_ID_RE` 保持一致。 */
const SAFE_SESSION_ID_RE = /^[a-z0-9][a-z0-9._-]{0,127}$/i;
/** 归档时间戳后缀，如 `2026-07-31T10-20-30Z` / `...30.123Z`。 */
const ARCHIVE_TIMESTAMP_RE = /^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d{3})?Z$/;
/** compaction checkpoint transcript：`<id>.checkpoint.<uuid>.jsonl`。 */
const COMPACTION_CHECKPOINT_RE =
  /^(.+)\.checkpoint\.[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\.jsonl$/i;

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
// lineage 归属与归档命名（本地实现，与 plugin-sdk artifacts 约定保持一致）
// ---------------------------------------------------------------------------

/**
 * 判断一个 sessions 目录内的文件名是否属于「允许纳入历史检索」的 transcript，
 * 并返回其 base sessionId；否则返回 null。
 *
 * 允许：
 * - primary transcript：`<id>.jsonl`
 * - `/new`、`/reset` 归档：`<id>.jsonl.reset.<iso>`
 *
 * 排除（返回 null）：
 * - `sessions.json` 及其 `.bak.*` 备份
 * - `.deleted.<iso>` 归档（用户已删除，尊重其意图）
 * - `.trajectory.jsonl` / `.trajectory-path.json` 运行时工件
 * - `<id>.checkpoint.<uuid>.jsonl` compaction checkpoint
 * - 其它非 `.jsonl` / 非 reset 归档文件
 */
export function lineageTranscriptSessionId(fileName: string): string | null {
  if (!fileName || fileName === "sessions.json") return null;
  if (fileName.endsWith(".trajectory.jsonl") || fileName.endsWith(".trajectory-path.json")) {
    return null;
  }

  // primary transcript：`<id>.jsonl`（排除 checkpoint）。
  if (fileName.endsWith(".jsonl")) {
    if (COMPACTION_CHECKPOINT_RE.test(fileName)) return null;
    const base = fileName.slice(0, -".jsonl".length);
    return base || null;
  }

  // reset 归档：`<id>.jsonl.reset.<iso>`。deleted / bak 归档不在此列，直接排除。
  const marker = ".jsonl.reset.";
  const idx = fileName.lastIndexOf(marker);
  if (idx > 0) {
    const raw = fileName.slice(idx + marker.length);
    if (ARCHIVE_TIMESTAMP_RE.test(raw)) return fileName.slice(0, idx);
  }
  return null;
}

/** 从 session entry 里解析 lineage 内全部合法 session id（含当前 sessionId）。 */
function resolveLineageSessionIds(entry: {
  sessionId?: unknown;
  usageFamilySessionIds?: unknown;
}): Set<string> {
  const ids = new Set<string>();
  const add = (raw: unknown) => {
    if (typeof raw !== "string") return;
    const trimmed = raw.trim();
    if (trimmed && SAFE_SESSION_ID_RE.test(trimmed)) ids.add(trimmed);
  };
  add(entry.sessionId);
  if (Array.isArray(entry.usageFamilySessionIds)) {
    for (const id of entry.usageFamilySessionIds) add(id);
  }
  return ids;
}

// ---------------------------------------------------------------------------
// transcript 文件定位与有界读取
// ---------------------------------------------------------------------------

/** 一个待读取的 transcript 文件及其排序用的 mtime。 */
interface LineageFile {
  filePath: string;
  mtimeMs: number;
}

/** 确认解析后的路径确实落在 sessionsDir 内（防目录穿越）。 */
function isWithinDir(resolved: string, dir: string): boolean {
  return resolved === dir || resolved.startsWith(dir + path.sep);
}

/**
 * 解析当前 session 登记的 transcript 文件（尊重 sessionFile 覆盖，但必须落在
 * sessionsDir 内），主要用于兼容自定义 sessionFile 命名。
 */
function resolveCurrentSessionFile(
  entry: { sessionId?: string; sessionFile?: string },
  sessionsDir: string,
): string | null {
  const candidate = typeof entry.sessionFile === "string" ? entry.sessionFile.trim() : "";
  if (candidate) {
    const resolved = path.resolve(sessionsDir, candidate);
    if (isWithinDir(resolved, sessionsDir)) return resolved;
  }
  if (typeof entry.sessionId === "string" && entry.sessionId.trim()) {
    try {
      return resolveSessionTranscriptPathInDir(entry.sessionId.trim(), sessionsDir);
    } catch {
      return null;
    }
  }
  return null;
}

/**
 * 收集同一 lineage 的全部 transcript 文件：当前 session 的 primary 文件，加上
 * sessions 目录内 base sessionId 命中 lineage 集合的 primary / reset 归档文件。
 * 目录列举只用于给已授权的 lineage id 找回带时间戳的归档，不做任何归属猜测。
 */
function collectLineageFiles(params: {
  sessionsDir: string;
  lineage: Set<string>;
  currentFile: string | null;
  maxFiles: number;
}): LineageFile[] {
  const { sessionsDir, lineage, currentFile, maxFiles } = params;
  const seen = new Set<string>();
  const files: LineageFile[] = [];

  const push = (resolved: string) => {
    if (seen.has(resolved)) return;
    if (!isWithinDir(resolved, sessionsDir)) return;
    let stat: fs.Stats;
    try {
      stat = fs.statSync(resolved);
    } catch {
      return;
    }
    if (!stat.isFile() || stat.size === 0) return;
    seen.add(resolved);
    files.push({ filePath: resolved, mtimeMs: stat.mtimeMs });
  };

  if (currentFile) push(currentFile);

  let names: string[];
  try {
    names = fs.readdirSync(sessionsDir);
  } catch {
    names = [];
  }
  for (const name of names) {
    // readdir 返回的是纯 basename；再校验一次不含路径分隔符以防万一。
    if (name.includes("/") || name.includes("\\")) continue;
    const base = lineageTranscriptSessionId(name);
    if (!base || !lineage.has(base)) continue;
    push(path.resolve(sessionsDir, name));
  }

  // 以 mtime 倒序（最新优先）读取，配合总预算时优先保留近期会话。
  files.sort((a, b) => b.mtimeMs - a.mtimeMs);
  return files.slice(0, maxFiles);
}

/** 读取 transcript 文件尾部（至多 maxBytes 字节），返回完整的文本行。 */
function readTranscriptTail(filePath: string, maxBytes: number): string[] {
  let stat: fs.Stats;
  try {
    stat = fs.statSync(filePath);
  } catch {
    return [];
  }
  if (!stat.isFile() || stat.size === 0 || maxBytes <= 0) return [];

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

/** 解析单个 transcript 文件的可见消息（文件内保持行序 = 时间正序）。 */
function readTranscriptMessages(filePath: string, maxBytes: number): HistoryMessage[] {
  const out: HistoryMessage[] = [];
  for (const line of readTranscriptTail(filePath, maxBytes)) {
    const msg = parseTranscriptLine(line);
    if (msg) out.push(msg);
  }
  return out;
}

/**
 * 将多份 transcript 的消息合并成一条时间正序、已去重的时间线。
 *
 * - 文件按 mtime 正序（旧→新）拼接，文件内保持行序，天然近似时间正序；
 * - 缺失 timestamp 的消息用「上一条有效时间」向前填充（同文件/跨文件），保证稳定排序；
 * - 稳定排序键为有效时间戳，相同则回退到拼接顺序；
 * - 以 (role + 原始 timestamp + text) 去重，保留最早出现的一条。
 */
function mergeLineageMessages(
  perFile: Array<{ mtimeMs: number; messages: HistoryMessage[] }>,
): HistoryMessage[] {
  const ordered = perFile.slice().sort((a, b) => a.mtimeMs - b.mtimeMs);

  const entries: Array<{ msg: HistoryMessage; eff: number; seq: number }> = [];
  let seq = 0;
  let lastEff = 0;
  for (const file of ordered) {
    for (const msg of file.messages) {
      const eff =
        typeof msg.timestamp === "number"
          ? msg.timestamp
          : entries.length === 0
            ? file.mtimeMs
            : lastEff;
      lastEff = eff;
      entries.push({ msg, eff, seq: seq++ });
    }
  }

  entries.sort((a, b) => a.eff - b.eff || a.seq - b.seq);

  const seen = new Set<string>();
  const out: HistoryMessage[] = [];
  for (const { msg } of entries) {
    const key = `${msg.role}\u0000${msg.timestamp ?? ""}\u0000${msg.text}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(msg);
  }
  return out;
}

/**
 * 读取当前 peer 对话 lineage 的可见 user/assistant 消息（按时间正序、去重）。
 * 覆盖当前 session 与 `/new`、`/reset` 前归档的历史 session。
 * 定位失败或文件缺失时返回空数组，不抛异常。
 */
export function readSessionMessages(params: {
  agentId?: string;
  sessionKey?: string;
  storePath?: string;
  maxBytes?: number;
  maxTotalBytes?: number;
  maxFiles?: number;
}): HistoryMessage[] {
  const sessionKey = params.sessionKey?.trim();
  const storePath = params.storePath?.trim();
  if (!sessionKey || !storePath) return [];

  let entry: { sessionId?: string; sessionFile?: string; usageFamilySessionIds?: unknown } | undefined;
  try {
    const store = loadSessionStore(storePath, { skipCache: true });
    entry = resolveSessionStoreEntry({ store, sessionKey }).existing;
  } catch {
    return [];
  }
  if (!entry?.sessionId) return [];

  const sessionsDir = path.dirname(path.resolve(storePath));
  const lineage = resolveLineageSessionIds(entry);
  if (lineage.size === 0) return [];

  const currentFile = resolveCurrentSessionFile(entry, sessionsDir);
  const files = collectLineageFiles({
    sessionsDir,
    lineage,
    currentFile,
    maxFiles: params.maxFiles ?? MAX_LINEAGE_FILES,
  });
  if (files.length === 0) return [];

  const perFileCap = params.maxBytes ?? MAX_SCAN_BYTES;
  let remaining = params.maxTotalBytes ?? MAX_TOTAL_SCAN_BYTES;

  // files 已按 mtime 倒序（最新优先）；在总预算内逐个读取。
  const perFile: Array<{ mtimeMs: number; messages: HistoryMessage[] }> = [];
  for (const file of files) {
    if (remaining <= 0) break;
    const cap = Math.min(perFileCap, remaining);
    const messages = readTranscriptMessages(file.filePath, cap);
    remaining -= cap;
    if (messages.length > 0) perFile.push({ mtimeMs: file.mtimeMs, messages });
  }

  return mergeLineageMessages(perFile);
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
