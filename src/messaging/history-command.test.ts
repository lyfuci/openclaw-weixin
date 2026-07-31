import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  extractVisibleText,
  parseTranscriptLine,
  parseHistoryArgs,
  searchMessages,
  takeRecent,
  formatTimestamp,
  formatHelp,
  formatSearchResults,
  formatRecent,
  isHistoryCommandBody,
  extractHistoryArgs,
  readSessionMessages,
  handleHistoryCommand,
  lineageTranscriptSessionId,
  MAX_KEYWORD_RESULTS,
  MAX_LAST,
  SNIPPET_MAX,
  type HistoryMessage,
} from "./history-command.js";

const mockSendMessageWeixin = vi.hoisted(() =>
  vi.fn().mockResolvedValue({ messageId: "test-id" }),
);

vi.mock("./send.js", () => ({
  sendMessageWeixin: mockSendMessageWeixin,
}));

vi.mock("../util/logger.js", () => ({
  logger: { info: vi.fn(), error: vi.fn(), debug: vi.fn(), warn: vi.fn() },
}));

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

/** Build a transcript JSONL line for a message object. */
function line(message: unknown): string {
  return JSON.stringify({ id: "x", message });
}

function userMsg(text: string, timestamp?: number): string {
  return line({ role: "user", content: [{ type: "text", text }], timestamp });
}

function assistantMsg(text: string, timestamp?: number): string {
  return line({ role: "assistant", content: [{ type: "text", text }], timestamp });
}

const msgs = (items: Array<[HistoryMessage["role"], string, number?]>): HistoryMessage[] =>
  items.map(([role, text, timestamp]) => ({
    role,
    text,
    ...(timestamp !== undefined ? { timestamp } : {}),
  }));

// ---------------------------------------------------------------------------
// extractVisibleText
// ---------------------------------------------------------------------------

describe("extractVisibleText", () => {
  it("returns null for non-object input", () => {
    expect(extractVisibleText(null)).toBeNull();
    expect(extractVisibleText("str")).toBeNull();
  });

  it("reads string content", () => {
    expect(extractVisibleText({ content: "  hi  " })).toBe("hi");
    expect(extractVisibleText({ content: "   " })).toBeNull();
  });

  it("reads message.text fallback", () => {
    expect(extractVisibleText({ text: " hello " })).toBe("hello");
  });

  it("joins text blocks from a content array", () => {
    expect(
      extractVisibleText({
        content: [
          { type: "text", text: "line1" },
          { type: "text", text: "line2" },
        ],
      }),
    ).toBe("line1\nline2");
  });

  it("ignores tool_use / tool_result / thinking / non-object blocks", () => {
    expect(
      extractVisibleText({
        content: [
          { type: "tool_use", name: "bash", input: { cmd: "rm -rf /" } },
          { type: "tool_result", content: "secret output" },
          { type: "thinking", text: "internal" },
          null,
          "raw",
        ],
      }),
    ).toBeNull();
  });

  it("returns null when content is neither string nor array", () => {
    expect(extractVisibleText({ content: 42 })).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// parseTranscriptLine
// ---------------------------------------------------------------------------

describe("parseTranscriptLine", () => {
  it("returns null for invalid JSON", () => {
    expect(parseTranscriptLine("{not json")).toBeNull();
  });

  it("returns null when there is no message object", () => {
    expect(parseTranscriptLine(JSON.stringify({ id: "x" }))).toBeNull();
    expect(parseTranscriptLine(JSON.stringify({ message: 5 }))).toBeNull();
    expect(parseTranscriptLine("123")).toBeNull();
  });

  it("filters non user/assistant roles", () => {
    expect(parseTranscriptLine(line({ role: "system", content: "sys" }))).toBeNull();
    expect(parseTranscriptLine(line({ role: "tool", content: "toolout" }))).toBeNull();
  });

  it("filters user messages carrying only a tool_result block", () => {
    expect(
      parseTranscriptLine(
        line({ role: "user", content: [{ type: "tool_result", content: "creds" }] }),
      ),
    ).toBeNull();
  });

  it("parses a user message with timestamp", () => {
    expect(parseTranscriptLine(userMsg("hi", 1000))).toEqual({
      role: "user",
      text: "hi",
      timestamp: 1000,
    });
  });

  it("parses an assistant message without timestamp", () => {
    expect(parseTranscriptLine(assistantMsg("yo"))).toEqual({
      role: "assistant",
      text: "yo",
    });
    // non-finite timestamps are dropped
    expect(parseTranscriptLine(assistantMsg("yo", Number.NaN))).toEqual({
      role: "assistant",
      text: "yo",
    });
  });
});

// ---------------------------------------------------------------------------
// parseHistoryArgs
// ---------------------------------------------------------------------------

describe("parseHistoryArgs", () => {
  it("empty -> help", () => {
    expect(parseHistoryArgs("")).toEqual({ mode: "help" });
    expect(parseHistoryArgs("   ")).toEqual({ mode: "help" });
  });

  it("keyword search", () => {
    expect(parseHistoryArgs("腾讯插件")).toEqual({ mode: "search", keyword: "腾讯插件" });
  });

  it("--last valid", () => {
    expect(parseHistoryArgs("--last 5")).toEqual({ mode: "last", n: 5 });
  });

  it("--last clamps above the max", () => {
    expect(parseHistoryArgs("--last 999")).toEqual({ mode: "last", n: MAX_LAST });
  });

  it("--last with missing / invalid / out-of-range N -> error", () => {
    expect(parseHistoryArgs("--last")).toMatchObject({ mode: "error" });
    expect(parseHistoryArgs("--last abc")).toMatchObject({ mode: "error" });
    expect(parseHistoryArgs("--last 0")).toMatchObject({ mode: "error" });
    expect(parseHistoryArgs("--last -3")).toMatchObject({ mode: "error" });
  });

  it("treats '--lastfoo' as a keyword, not the flag", () => {
    expect(parseHistoryArgs("--lastfoo")).toEqual({ mode: "search", keyword: "--lastfoo" });
  });
});

// ---------------------------------------------------------------------------
// searchMessages / takeRecent
// ---------------------------------------------------------------------------

describe("searchMessages", () => {
  const base = msgs([
    ["user", "腾讯插件很好用", 1],
    ["assistant", "关于腾讯插件的说明", 2],
    ["user", "hello world", 3],
    ["assistant", "unrelated", 4],
  ]);

  it("returns matches newest-first", () => {
    const hits = searchMessages(base, "腾讯插件");
    expect(hits.map((m) => m.text)).toEqual(["关于腾讯插件的说明", "腾讯插件很好用"]);
  });

  it("is case-insensitive", () => {
    expect(searchMessages(base, "HELLO").map((m) => m.text)).toEqual(["hello world"]);
  });

  it("returns empty when nothing matches", () => {
    expect(searchMessages(base, "nope")).toEqual([]);
  });

  it("caps at MAX_KEYWORD_RESULTS", () => {
    const many = msgs(
      Array.from({ length: 10 }, (_, i) => ["user", `match ${i}`, i]) as Array<
        [HistoryMessage["role"], string, number]
      >,
    );
    expect(searchMessages(many, "match")).toHaveLength(MAX_KEYWORD_RESULTS);
  });
});

describe("takeRecent", () => {
  const base = msgs([
    ["user", "a", 1],
    ["assistant", "b", 2],
    ["user", "c", 3],
  ]);

  it("takes the last n in chronological order", () => {
    expect(takeRecent(base, 2).map((m) => m.text)).toEqual(["b", "c"]);
  });

  it("returns all when n exceeds length", () => {
    expect(takeRecent(base, 99)).toHaveLength(3);
  });

  it("returns empty for n <= 0", () => {
    expect(takeRecent(base, 0)).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// formatting
// ---------------------------------------------------------------------------

describe("formatTimestamp", () => {
  it("undefined / NaN -> 未知时间", () => {
    expect(formatTimestamp(undefined)).toBe("未知时间");
    expect(formatTimestamp(Number.NaN)).toBe("未知时间");
  });

  it("formats a real timestamp as YYYY-MM-DD HH:MM", () => {
    expect(formatTimestamp(1_700_000_000_000)).toMatch(/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$/);
  });
});

describe("formatters", () => {
  it("help mentions both usages", () => {
    const help = formatHelp();
    expect(help).toContain("/history <关键词>");
    expect(help).toContain("/history --last <N>");
  });

  it("search: empty vs hits", () => {
    expect(formatSearchResults("x", [])).toContain("未找到");
    const out = formatSearchResults("腾讯插件", msgs([["user", "腾讯插件很好", 1]]));
    expect(out).toContain("按时间倒序");
    expect(out).toContain("👤 你");
    expect(out).toContain("腾讯插件很好");
  });

  it("recent: empty vs hits", () => {
    expect(formatRecent([])).toContain("暂无");
    const out = formatRecent(msgs([["assistant", "回复内容", 1]]));
    expect(out).toContain("最近 1 条");
    expect(out).toContain("🤖 助手");
  });

  it("truncates long snippets and collapses whitespace", () => {
    const long = "词".repeat(SNIPPET_MAX + 20);
    const out = formatRecent(msgs([["user", `多\n\t行  ${long}`]]));
    expect(out).toContain("…");
    expect(out).not.toContain("\t");
  });
});

// ---------------------------------------------------------------------------
// command detection
// ---------------------------------------------------------------------------

describe("isHistoryCommandBody / extractHistoryArgs", () => {
  it("detects /history case-insensitively", () => {
    expect(isHistoryCommandBody("/history foo")).toBe(true);
    expect(isHistoryCommandBody("  /HISTORY")).toBe(true);
    expect(isHistoryCommandBody("/historian")).toBe(false);
    expect(isHistoryCommandBody("hello")).toBe(false);
  });

  it("extracts args after the command", () => {
    expect(extractHistoryArgs("/history --last 5")).toBe("--last 5");
    expect(extractHistoryArgs("/history")).toBe("");
  });
});

// ---------------------------------------------------------------------------
// readSessionMessages + privacy isolation (real SDK path resolution + fs)
// ---------------------------------------------------------------------------

describe("readSessionMessages (privacy isolation)", () => {
  let root: string;
  // Account 1 store with two peers; account 2 is a separate store.
  let acct1Store: string;
  let acct2Store: string;

  const keyPeerA = "agent:main:openclaw-weixin:acct1:peera";
  const keyPeerB = "agent:main:openclaw-weixin:acct1:peerb";
  const keyAcct2 = "agent:main:openclaw-weixin:acct2:peera";

  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), "wx-history-"));

    const acct1Dir = path.join(root, "acct1");
    const acct2Dir = path.join(root, "acct2");
    fs.mkdirSync(acct1Dir, { recursive: true });
    fs.mkdirSync(acct2Dir, { recursive: true });

    acct1Store = path.join(acct1Dir, "sessions.json");
    acct2Store = path.join(acct2Dir, "sessions.json");

    fs.writeFileSync(
      acct1Store,
      JSON.stringify({
        [keyPeerA]: { sessionId: "sid-peera" },
        [keyPeerB]: { sessionId: "sid-peerb" },
      }),
    );
    fs.writeFileSync(
      acct2Store,
      JSON.stringify({ [keyAcct2]: { sessionId: "sid-acct2" } }),
    );

    // Peer A transcript: visible user/assistant text interleaved with a system
    // message, a role=tool result, an assistant tool_use, and a user-carried
    // tool_result — all of which must be filtered out.
    fs.writeFileSync(
      path.join(acct1Dir, "sid-peera.jsonl"),
      [
        userMsg("腾讯插件很好用", 1000),
        line({ role: "system", content: "你是一个助手，密钥 sk-SECRET" }),
        assistantMsg("好的，关于腾讯插件我可以帮你", 2000),
        line({ role: "assistant", content: [{ type: "tool_use", name: "bash", input: { cmd: "cat /home/sean/.ssh/id_rsa" } }] }),
        line({ role: "tool", content: [{ type: "tool_result", content: "PRIVATE KEY MATERIAL" }] }),
        line({ role: "user", content: [{ type: "tool_result", content: "another secret" }] }),
        userMsg("hello world", 3000),
        "",
        "{not-json}",
      ].join("\n") + "\n",
    );

    // Peer B (same account) transcript — must never surface for a peer-A query.
    fs.writeFileSync(
      path.join(acct1Dir, "sid-peerb.jsonl"),
      [userMsg("peerB 的秘密腾讯插件数据", 1500), assistantMsg("peerB reply", 1600)].join("\n") + "\n",
    );

    // Account 2 transcript — must never surface for an account-1 query.
    fs.writeFileSync(
      path.join(acct2Dir, "sid-acct2.jsonl"),
      [userMsg("account2 的腾讯插件机密", 1700)].join("\n") + "\n",
    );
  });

  afterEach(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });

  it("returns only visible user/assistant text for the queried peer", () => {
    const out = readSessionMessages({ sessionKey: keyPeerA, storePath: acct1Store });
    expect(out).toEqual([
      { role: "user", text: "腾讯插件很好用", timestamp: 1000 },
      { role: "assistant", text: "好的，关于腾讯插件我可以帮你", timestamp: 2000 },
      { role: "user", text: "hello world", timestamp: 3000 },
    ]);
  });

  it("never leaks system / tool / tool_use / tool_result content", () => {
    const dump = JSON.stringify(readSessionMessages({ sessionKey: keyPeerA, storePath: acct1Store }));
    expect(dump).not.toContain("sk-SECRET");
    expect(dump).not.toContain("PRIVATE KEY");
    expect(dump).not.toContain("id_rsa");
    expect(dump).not.toContain("another secret");
  });

  it("isolates other peers within the same account", () => {
    const a = readSessionMessages({ sessionKey: keyPeerA, storePath: acct1Store });
    expect(JSON.stringify(a)).not.toContain("peerB");
    const b = readSessionMessages({ sessionKey: keyPeerB, storePath: acct1Store });
    expect(b.map((m) => m.text)).toEqual(["peerB 的秘密腾讯插件数据", "peerB reply"]);
  });

  it("isolates other accounts (different store path)", () => {
    const a = readSessionMessages({ sessionKey: keyPeerA, storePath: acct1Store });
    expect(JSON.stringify(a)).not.toContain("account2");
    // Peer A's key does not exist in account 2's store -> empty, not cross-read.
    expect(readSessionMessages({ sessionKey: keyPeerA, storePath: acct2Store })).toEqual([]);
    expect(readSessionMessages({ sessionKey: keyAcct2, storePath: acct2Store }).map((m) => m.text)).toEqual([
      "account2 的腾讯插件机密",
    ]);
  });

  it("keyword search over a peer session only hits that peer", () => {
    const hits = searchMessages(
      readSessionMessages({ sessionKey: keyPeerA, storePath: acct1Store }),
      "腾讯插件",
    );
    expect(hits.map((m) => m.text)).toEqual(["好的，关于腾讯插件我可以帮你", "腾讯插件很好用"]);
  });

  it("returns [] when sessionKey/storePath missing or unknown", () => {
    expect(readSessionMessages({})).toEqual([]);
    expect(readSessionMessages({ sessionKey: keyPeerA })).toEqual([]);
    expect(readSessionMessages({ sessionKey: "no-such-key", storePath: acct1Store })).toEqual([]);
    expect(readSessionMessages({ sessionKey: keyPeerA, storePath: path.join(root, "nope.json") })).toEqual([]);
  });

  it("returns [] when the transcript file is missing (store entry but no file)", () => {
    fs.writeFileSync(
      path.join(root, "ghost.json"),
      JSON.stringify({ [keyPeerA]: { sessionId: "does-not-exist" } }),
    );
    expect(readSessionMessages({ sessionKey: keyPeerA, storePath: path.join(root, "ghost.json") })).toEqual([]);
  });

  it("bounded tail read drops a truncated leading line", () => {
    const dir = path.join(root, "big");
    fs.mkdirSync(dir);
    const store = path.join(dir, "sessions.json");
    fs.writeFileSync(store, JSON.stringify({ [keyPeerA]: { sessionId: "big" } }));
    const older = userMsg("OLD_TRUNCATED_MESSAGE", 1);
    const newer = userMsg("kept newest", 2);
    fs.writeFileSync(path.join(dir, "big.jsonl"), older + "\n" + newer + "\n");
    // maxBytes small enough to slice mid-way through the first line.
    const out = readSessionMessages({
      sessionKey: keyPeerA,
      storePath: store,
      maxBytes: Buffer.byteLength(newer, "utf-8") + 5,
    });
    expect(out.map((m) => m.text)).toEqual(["kept newest"]);
  });

  it("honours an in-dir sessionFile override and rejects traversal", () => {
    const dir = path.join(root, "sf");
    fs.mkdirSync(dir);
    const store = path.join(dir, "sessions.json");
    // In-dir override: should be used.
    fs.writeFileSync(store, JSON.stringify({ [keyPeerA]: { sessionId: "sid", sessionFile: "custom.jsonl" } }));
    fs.writeFileSync(path.join(dir, "custom.jsonl"), userMsg("from custom file", 1) + "\n");
    expect(readSessionMessages({ sessionKey: keyPeerA, storePath: store }).map((m) => m.text)).toEqual([
      "from custom file",
    ]);

    // Traversal override: rejected -> falls back to <sessionId>.jsonl (absent) -> [].
    const evil = path.join(root, "evil");
    fs.mkdirSync(evil);
    fs.writeFileSync(path.join(root, "outside.jsonl"), userMsg("SHOULD NOT READ", 1) + "\n");
    const evilStore = path.join(evil, "sessions.json");
    fs.writeFileSync(
      evilStore,
      JSON.stringify({ [keyPeerA]: { sessionId: "sid", sessionFile: "../outside.jsonl" } }),
    );
    expect(readSessionMessages({ sessionKey: keyPeerA, storePath: evilStore })).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// lineageTranscriptSessionId (archive naming classification)
// ---------------------------------------------------------------------------

describe("lineageTranscriptSessionId", () => {
  it("accepts a primary transcript", () => {
    expect(lineageTranscriptSessionId("sid-abc.jsonl")).toBe("sid-abc");
  });

  it("accepts a /reset (or /new) archive", () => {
    expect(lineageTranscriptSessionId("sid-abc.jsonl.reset.2026-07-30T10-00-00Z")).toBe("sid-abc");
    expect(lineageTranscriptSessionId("sid-abc.jsonl.reset.2026-07-30T10-00-00.123Z")).toBe("sid-abc");
  });

  it("rejects deleted archives", () => {
    expect(lineageTranscriptSessionId("sid-abc.jsonl.deleted.2026-07-30T10-00-00Z")).toBeNull();
  });

  it("rejects trajectory runtime + pointer artifacts", () => {
    expect(lineageTranscriptSessionId("sid-abc.trajectory.jsonl")).toBeNull();
    expect(lineageTranscriptSessionId("sid-abc.trajectory-path.json")).toBeNull();
  });

  it("rejects compaction checkpoints", () => {
    expect(
      lineageTranscriptSessionId("sid-abc.checkpoint.12345678-1234-1234-89ab-1234567890ab.jsonl"),
    ).toBeNull();
  });

  it("rejects the store file, backups and reset suffixes without a valid timestamp", () => {
    expect(lineageTranscriptSessionId("sessions.json")).toBeNull();
    expect(lineageTranscriptSessionId("sessions.json.bak.1730000000")).toBeNull();
    expect(lineageTranscriptSessionId("sid-abc.jsonl.reset.not-a-timestamp")).toBeNull();
    expect(lineageTranscriptSessionId("sid-abc.jsonl.bak.2026-07-30T10-00-00Z")).toBeNull();
    expect(lineageTranscriptSessionId("")).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// readSessionMessages — cross-session lineage (usageFamilySessionIds)
// ---------------------------------------------------------------------------

describe("readSessionMessages (cross-session lineage)", () => {
  let root: string;
  let store: string;

  const keyLineage = "agent:main:openclaw-weixin:acct1:peera";
  const keyPeerB = "agent:main:openclaw-weixin:acct1:peerb";

  // A UUID-shaped checkpoint suffix so validateSessionId-style naming is realistic.
  const CKPT = "sid-cur.checkpoint.12345678-1234-1234-89ab-1234567890ab.jsonl";

  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), "wx-lineage-"));
    store = path.join(root, "sessions.json");

    fs.writeFileSync(
      store,
      JSON.stringify({
        // Peer A: current session sid-cur, preceded by sid-old (archived on /reset).
        [keyLineage]: {
          sessionId: "sid-cur",
          usageFamilySessionIds: ["sid-old", "sid-cur"],
        },
        // Peer B: a separate lineage in the same account/store/dir.
        [keyPeerB]: { sessionId: "sid-peerb", usageFamilySessionIds: ["sid-peerb"] },
      }),
    );

    // Archived predecessor (renamed by /reset): must be included.
    fs.writeFileSync(
      path.join(root, "sid-old.jsonl.reset.2026-07-30T10-00-00Z"),
      [userMsg("老会话的腾讯插件问题", 1000), assistantMsg("老会话的回答", 2000)].join("\n") + "\n",
    );

    // Current live session: must be included.
    fs.writeFileSync(
      path.join(root, "sid-cur.jsonl"),
      [userMsg("新会话的腾讯插件问题", 3000), assistantMsg("新会话的回答", 4000)].join("\n") + "\n",
    );

    // Peer B live + archived — different lineage, must never surface.
    fs.writeFileSync(
      path.join(root, "sid-peerb.jsonl"),
      [userMsg("peerB 的腾讯插件机密", 1200)].join("\n") + "\n",
    );
    fs.writeFileSync(
      path.join(root, "sid-peerb.jsonl.reset.2026-07-29T10-00-00Z"),
      [userMsg("peerB 归档的腾讯插件机密", 900)].join("\n") + "\n",
    );

    // Excluded artifacts, all sharing the in-lineage base sid-cur / sid-old:
    // deleted archive (user deleted), trajectory, compaction checkpoint.
    fs.writeFileSync(
      path.join(root, "sid-cur.jsonl.deleted.2026-07-30T09-00-00Z"),
      [userMsg("已删除会话的腾讯插件秘密", 500)].join("\n") + "\n",
    );
    fs.writeFileSync(
      path.join(root, "sid-cur.trajectory.jsonl"),
      [userMsg("trajectory 内部的腾讯插件轨迹", 600)].join("\n") + "\n",
    );
    fs.writeFileSync(
      path.join(root, CKPT),
      [userMsg("checkpoint 内部的腾讯插件快照", 700)].join("\n") + "\n",
    );
  });

  afterEach(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });

  it("merges current + reset-archived transcripts in chronological order", () => {
    const out = readSessionMessages({ sessionKey: keyLineage, storePath: store });
    expect(out).toEqual([
      { role: "user", text: "老会话的腾讯插件问题", timestamp: 1000 },
      { role: "assistant", text: "老会话的回答", timestamp: 2000 },
      { role: "user", text: "新会话的腾讯插件问题", timestamp: 3000 },
      { role: "assistant", text: "新会话的回答", timestamp: 4000 },
    ]);
  });

  it("does not leak another peer's lineage in the same directory", () => {
    const dump = JSON.stringify(readSessionMessages({ sessionKey: keyLineage, storePath: store }));
    expect(dump).not.toContain("peerB");
  });

  it("excludes deleted / trajectory / checkpoint artifacts even for in-lineage session ids", () => {
    const dump = JSON.stringify(readSessionMessages({ sessionKey: keyLineage, storePath: store }));
    expect(dump).not.toContain("已删除");
    expect(dump).not.toContain("trajectory");
    expect(dump).not.toContain("checkpoint");
  });

  it("keyword search spans the whole lineage, newest-first", () => {
    const hits = searchMessages(
      readSessionMessages({ sessionKey: keyLineage, storePath: store }),
      "腾讯插件",
    );
    expect(hits.map((m) => m.text)).toEqual(["新会话的腾讯插件问题", "老会话的腾讯插件问题"]);
  });

  it("--last N reflects the lineage, not just the current session", () => {
    const recent = takeRecent(
      readSessionMessages({ sessionKey: keyLineage, storePath: store }),
      3,
    );
    expect(recent.map((m) => m.text)).toEqual([
      "老会话的回答",
      "新会话的腾讯插件问题",
      "新会话的回答",
    ]);
  });

  it("dedupes an identical message present in both an archive and the live file", () => {
    fs.appendFileSync(
      path.join(root, "sid-old.jsonl.reset.2026-07-30T10-00-00Z"),
      assistantMsg("跨文件重复内容", 2500) + "\n",
    );
    fs.appendFileSync(path.join(root, "sid-cur.jsonl"), assistantMsg("跨文件重复内容", 2500) + "\n");
    const out = readSessionMessages({ sessionKey: keyLineage, storePath: store });
    const dupCount = out.filter((m) => m.text === "跨文件重复内容").length;
    expect(dupCount).toBe(1);
  });

  it("ignores malicious / out-of-dir session ids in usageFamilySessionIds", () => {
    // Craft a lineage with a traversal-shaped id and a live current session.
    const evilStore = path.join(root, "evil-sessions.json");
    fs.writeFileSync(
      evilStore,
      JSON.stringify({
        [keyLineage]: {
          sessionId: "sid-cur",
          usageFamilySessionIds: ["../../outside", "/etc/passwd", "sid-cur"],
        },
      }),
    );
    // A file at the location a naive `../../outside` traversal would land — it
    // must never be read. Written outside `root`, so cleaned up explicitly.
    const outside = path.join(root, "..", "outside.jsonl");
    fs.writeFileSync(outside, userMsg("SHOULD NOT READ", 1) + "\n");
    try {
      const out = readSessionMessages({ sessionKey: keyLineage, storePath: evilStore });
      expect(JSON.stringify(out)).not.toContain("SHOULD NOT READ");
      // Only the safe current session is returned.
      expect(out.map((m) => m.text)).toEqual(["新会话的腾讯插件问题", "新会话的回答"]);
    } finally {
      fs.rmSync(outside, { force: true });
    }
  });

  it("tolerates non-string family ids and skips empty transcript files", () => {
    const store2 = path.join(root, "sessions2.json");
    fs.writeFileSync(
      store2,
      JSON.stringify({
        [keyLineage]: {
          sessionId: "sid-cur",
          // Non-string / empty ids must be ignored, not crash or leak.
          usageFamilySessionIds: ["sid-old", 123, null, "", "sid-empty", "sid-cur"],
        },
      }),
    );
    // An in-lineage but empty transcript file must be skipped, not throw.
    fs.writeFileSync(path.join(root, "sid-empty.jsonl"), "");
    const out = readSessionMessages({ sessionKey: keyLineage, storePath: store2 });
    expect(out.map((m) => m.text)).toEqual([
      "老会话的腾讯插件问题",
      "老会话的回答",
      "新会话的腾讯插件问题",
      "新会话的回答",
    ]);
  });

  it("orders and dedupes messages that lack timestamps", () => {
    const store3 = path.join(root, "sessions3.json");
    fs.writeFileSync(
      store3,
      JSON.stringify({
        [keyLineage]: { sessionId: "sid-nots", usageFamilySessionIds: ["sid-nots"] },
      }),
    );
    fs.writeFileSync(
      path.join(root, "sid-nots.jsonl"),
      [userMsg("无时间戳甲"), assistantMsg("无时间戳乙"), userMsg("无时间戳甲")].join("\n") + "\n",
    );
    const out = readSessionMessages({ sessionKey: keyLineage, storePath: store3 });
    // Second identical untimestamped user line is deduped; file order preserved.
    expect(out.map((m) => m.text)).toEqual(["无时间戳甲", "无时间戳乙"]);
  });

  it("drops a mid-file truncated line that leaves no complete record", () => {
    const store4 = path.join(root, "sessions4.json");
    fs.writeFileSync(
      store4,
      JSON.stringify({
        [keyLineage]: { sessionId: "sid-long", usageFamilySessionIds: ["sid-long"] },
      }),
    );
    // A single long line; a tiny per-file cap slices into it with no newline left.
    fs.writeFileSync(path.join(root, "sid-long.jsonl"), userMsg("超长单行".repeat(50), 1) + "\n");
    const out = readSessionMessages({ sessionKey: keyLineage, storePath: store4, maxBytes: 10 });
    expect(out).toEqual([]);
  });

  it("respects the total byte budget (newest file wins, older archive dropped)", () => {
    // Budget = exactly the current (newest) file; the older archive can't be read.
    const currentSize = fs.statSync(path.join(root, "sid-cur.jsonl")).size;
    const out = readSessionMessages({
      sessionKey: keyLineage,
      storePath: store,
      maxTotalBytes: currentSize,
    });
    expect(out.map((m) => m.text)).toEqual(["新会话的腾讯插件问题", "新会话的回答"]);
    expect(out.some((m) => m.text === "老会话的腾讯插件问题")).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// handleHistoryCommand (orchestration)
// ---------------------------------------------------------------------------

describe("handleHistoryCommand", () => {
  const base = {
    to: "peerA",
    contextToken: "ctx",
    baseUrl: "https://api.example.com",
    token: "bot-token",
    agentId: "main",
    sessionKey: "agent:main:openclaw-weixin:acct1:peera",
    storePath: "/tmp/does-not-matter/sessions.json",
  };

  const sentText = () => mockSendMessageWeixin.mock.calls.at(-1)![0].text as string;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("no args -> help", async () => {
    await handleHistoryCommand({ ...base, args: "" });
    expect(sentText()).toContain("历史消息检索");
    expect(mockSendMessageWeixin.mock.calls[0][0].opts).toMatchObject({ contextToken: "ctx" });
  });

  it("invalid --last -> error text", async () => {
    await handleHistoryCommand({ ...base, args: "--last abc" });
    expect(sentText()).toContain("⚠️ 用法");
  });

  it("search path uses injected reader", async () => {
    await handleHistoryCommand({
      ...base,
      args: "腾讯插件",
      readMessages: () => msgs([["user", "腾讯插件很好", 1]]),
    });
    expect(sentText()).toContain("腾讯插件很好");
    expect(sentText()).toContain("按时间倒序");
  });

  it("--last path uses injected reader", async () => {
    await handleHistoryCommand({
      ...base,
      args: "--last 2",
      readMessages: () =>
        msgs([
          ["user", "m1", 1],
          ["assistant", "m2", 2],
          ["user", "m3", 3],
        ]),
    });
    const text = sentText();
    expect(text).toContain("最近 2 条");
    expect(text).toContain("m2");
    expect(text).toContain("m3");
    expect(text).not.toContain("m1");
  });

  it("swallows reader errors and replies with a friendly message", async () => {
    const errLog = vi.fn();
    await handleHistoryCommand({
      ...base,
      args: "腾讯插件",
      errLog,
      readMessages: () => {
        throw new Error("disk blew up");
      },
    });
    expect(sentText()).toContain("❌ 历史检索失败");
    expect(errLog).toHaveBeenCalled();
  });

  it("reads real lineage transcripts when no reader is injected", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "wx-history-real-"));
    try {
      const store = path.join(dir, "sessions.json");
      const key = "agent:main:openclaw-weixin:acct1:peera";
      fs.writeFileSync(
        store,
        JSON.stringify({ [key]: { sessionId: "sid-r", usageFamilySessionIds: ["sid-r"] } }),
      );
      fs.writeFileSync(
        path.join(dir, "sid-r.jsonl"),
        userMsg("真实读取的腾讯插件消息", 1000) + "\n",
      );
      await handleHistoryCommand({ ...base, args: "腾讯插件", sessionKey: key, storePath: store });
      expect(sentText()).toContain("真实读取的腾讯插件消息");
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
