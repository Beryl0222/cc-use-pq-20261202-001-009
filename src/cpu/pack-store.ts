import { createHash } from "node:crypto";
import { closeSync, fsyncSync, mkdirSync, openSync, readFileSync, readdirSync, renameSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { byteWidth, DType, Storage } from "../graph/tensor.js";
import { demand, WorkbenchError } from "../graph/wire.js";
import { canonical, digest } from "../ledger/digest.js";
import { COLUMN_TILE, packBlock } from "./packed.js";

export const PACK_PROTOCOL = "projection-pack-v1";
export const PACK_ENGINE = "cpu-v1";
export const DEFAULT_PACK_RESIDENT_BYTES = 64 * 2 ** 20;
const PACK_KEY_PATTERN = /^[a-f0-9]{64}$/;

export type PackPolicy = "off" | "auto" | "required";
export const PACK_POLICIES: readonly PackPolicy[] = ["off", "auto", "required"];

/**
 * 复用凭据的全部要素：打包格式版本、引擎、列块宽度、精度、收缩/列维以及
 * 右侧物理块的实际字节内容指纹。名称、图 id、形状本身都不在凭据内。
 */
export interface PackIdentity {
  protocol: typeof PACK_PROTOCOL;
  engine: typeof PACK_ENGINE;
  tileColumns: number;
  dtype: DType;
  k: number;
  n: number;
  contentDigest: string;
}

export interface PackKeySpec {
  key: string;
  dtype: DType;
  k: number;
  n: number;
  bytes: number;
  contentDigest: string;
}

export function blockContentDigest(source: Storage, base: number, elements: number): string {
  const width = source.BYTES_PER_ELEMENT;
  const start = source.byteOffset + base * width;
  const bytes = Buffer.from(source.buffer, start, elements * width);
  return createHash("sha256").update(bytes).digest("hex");
}

export function makePackIdentity(dtype: DType, k: number, n: number, contentDigest: string): PackIdentity {
  return { protocol: PACK_PROTOCOL, engine: PACK_ENGINE, tileColumns: COLUMN_TILE, dtype, k, n, contentDigest };
}

export function packKeyFor(identity: PackIdentity): string {
  return digest(identity);
}

export function packSpecFor(source: Storage, base: number, dtype: DType, k: number, n: number): PackKeySpec {
  const contentDigest = blockContentDigest(source, base, k * n);
  const identity = makePackIdentity(dtype, k, n, contentDigest);
  return {
    key: packKeyFor(identity), dtype, k, n,
    bytes: k * n * byteWidth(dtype), contentDigest,
  };
}

export type PackAcquireStatus = "reused" | "prepared" | "repacked";

export interface AcquiredPack {
  spec: PackKeySpec;
  buffer: ArrayBuffer;
  data: Storage;
  status: PackAcquireStatus;
  resident: boolean;
}

interface ResidentEntry {
  buffer: ArrayBuffer;
  bytes: number;
  lastUsed: number;
}

interface PackManifest {
  schemaVersion: 1;
  key: string;
  identity: PackIdentity;
  bytes: number;
  blobSha256: string;
  createdAt: string;
}

export interface PackCatalogEntry {
  key: string;
  dtype: DType;
  k: number;
  n: number;
  bytes: number;
  contentDigest: string;
  blobSha256: string | null;
  resident: boolean;
  createdAt: string | null;
}

export interface PackCapacity {
  root: string | null;
  limitBytes: number;
  residentBytes: number;
  freeBytes: number;
  artifactCount: number;
  storeBytes: number;
}

function sha256ArrayBuffer(buffer: ArrayBuffer): string {
  return createHash("sha256").update(Buffer.from(buffer)).digest("hex");
}

function syncDirectory(path: string): void {
  try {
    const fd = openSync(path, "r");
    try {
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
  } catch {
    // 某些文件系统不支持目录同步；原子改名与文件 fsync 仍提供主要保证。
  }
}

function randomSuffix(): string {
  return createHash("sha256").update(String(Math.random()) + process.pid + Date.now()).digest("hex").slice(0, 16);
}

function packView(spec: PackKeySpec, buffer: ArrayBuffer): Storage {
  const expected = spec.k * spec.n;
  return spec.dtype === "f32" ? new Float32Array(buffer, 0, expected) : new Float64Array(buffer, 0, expected);
}

/**
 * 内容寻址的投影制品库。磁盘上每个 key 对应不可变的 `<key>.bin` 打包字节与
 * `<key>.json` sidecar；进程内维护有上限的 LRU 驻留缓存。多个 Workbench/进程
 * 共享同一目录时通过临时文件 + 原子改名发布相同内容。
 */
export class PackStore {
  readonly root: string | null;
  readonly residentLimitBytes: number;
  private readonly cache = new Map<string, ResidentEntry>();
  private residentBytes = 0;
  private clock = 0;

  constructor(root?: string, options: { residentLimitBytes?: number } = {}) {
    this.root = root === undefined ? null : root;
    const envLimit = Number(process.env.TENSOR_PACK_RESIDENT_BYTES ?? "");
    const limit = options.residentLimitBytes
      ?? (Number.isSafeInteger(envLimit) && envLimit > 0 ? envLimit : DEFAULT_PACK_RESIDENT_BYTES);
    demand(Number.isSafeInteger(limit) && limit >= 0, "FORMAT", "投影制品驻留额度无效");
    this.residentLimitBytes = limit;
    if (this.root !== null) {
      mkdirSync(this.root, { recursive: true, mode: 0o700 });
    }
  }

  private blobPath(key: string): string {
    demand(PACK_KEY_PATTERN.test(key), "FORMAT", "投影制品标识不合法");
    return join(this.root!, key + ".bin");
  }

  private manifestPath(key: string): string {
    return join(this.root!, key + ".json");
  }

  private touch(key: string): void {
    const entry = this.cache.get(key);
    if (entry) entry.lastUsed = ++this.clock;
  }

  private evictIfNeeded(needed: number): void {
    if (this.residentLimitBytes === 0) return;
    while (this.residentBytes + needed > this.residentLimitBytes && this.cache.size > 0) {
      let oldestKey: string | undefined;
      let oldest = Infinity;
      for (const [key, entry] of this.cache) {
        if (entry.lastUsed < oldest) {
          oldest = entry.lastUsed;
          oldestKey = key;
        }
      }
      if (oldestKey === undefined) break;
      const entry = this.cache.get(oldestKey)!;
      this.cache.delete(oldestKey);
      this.residentBytes -= entry.bytes;
    }
  }

  private admit(key: string, buffer: ArrayBuffer): void {
    const bytes = buffer.byteLength;
    if (this.residentLimitBytes === 0 || bytes > this.residentLimitBytes) {
      // 单个制品超过驻留上限：本次运行直接使用临时缓冲，不进入 LRU。
      return;
    }
    const existing = this.cache.get(key);
    if (existing) {
      this.residentBytes -= existing.bytes;
      this.cache.delete(key);
    }
    this.evictIfNeeded(bytes);
    this.cache.set(key, { buffer, bytes, lastUsed: ++this.clock });
    this.residentBytes += bytes;
  }

  /** 校验磁盘制品存在、长度正确且 sidecar 校验和匹配；返回独立的 ArrayBuffer 副本。 */
  private readDurable(key: string, bytes: number): ArrayBuffer | null {
    if (this.root === null) return null;
    let raw: Buffer;
    try {
      raw = readFileSync(this.blobPath(key));
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
      throw new WorkbenchError("STORAGE_UNAVAILABLE", `投影制品 ${key} 无法读取`);
    }
    if (raw.length !== bytes) return null;
    let manifest: PackManifest | null = null;
    try {
      manifest = JSON.parse(readFileSync(this.manifestPath(key), "utf8")) as PackManifest;
    } catch {
      manifest = null;
    }
    if (manifest !== null) {
      if (manifest.key !== key || manifest.bytes !== bytes) return null;
      const slice = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
      if (manifest.blobSha256 !== sha256ArrayBuffer(slice)) return null;
    }
    return raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
  }

  private publish(key: string, identity: PackIdentity, buffer: ArrayBuffer): void {
    if (this.root === null) return;
    const bytes = buffer.byteLength;
    const manifest: PackManifest = {
      schemaVersion: 1, key, identity, bytes,
      blobSha256: sha256ArrayBuffer(buffer), createdAt: new Date().toISOString(),
    };
    const directory = this.root;
    const blobTmp = join(directory, "." + key + "." + randomSuffix() + ".bin.tmp");
    const manifestTmp = join(directory, "." + key + "." + randomSuffix() + ".json.tmp");
    const fd = openSync(blobTmp, "wx", 0o600);
    try {
      writeFileSync(fd, Buffer.from(buffer));
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    writeFileSync(manifestTmp, canonical(manifest) + "\n", { mode: 0o600 });
    try {
      renameSync(blobTmp, this.blobPath(key));
      renameSync(manifestTmp, this.manifestPath(key));
      syncDirectory(directory);
    } finally {
      try { unlinkSync(blobTmp); } catch { /* 已改名 */ }
      try { unlinkSync(manifestTmp); } catch { /* 已改名 */ }
    }
  }

  private blobExists(key: string): boolean {
    if (this.root === null) return false;
    try {
      return statSync(this.blobPath(key)).isFile();
    } catch {
      return false;
    }
  }

  /**
   * 取得一个 key 对应的打包制品。优先驻留缓存与磁盘；缺失或校验失败时用当前
   * 右块内容现场打包，并原子发布到制品库。调用方必须已用当前常量内容核对 key。
   */
  acquire(spec: PackKeySpec, identity: PackIdentity, source: Storage | null, base: number): AcquiredPack {
    const cached = this.cache.get(spec.key);
    if (cached && cached.buffer.byteLength === spec.bytes) {
      this.touch(spec.key);
      return { spec, buffer: cached.buffer, data: packView(spec, cached.buffer), status: "reused", resident: true };
    }
    const durable = this.readDurable(spec.key, spec.bytes);
    if (durable !== null) {
      this.admit(spec.key, durable);
      const resident = this.cache.get(spec.key)?.buffer === durable;
      return { spec, buffer: durable, data: packView(spec, durable), status: "reused", resident };
    }
    demand(source !== null, "PLAN", `投影制品 ${spec.key} 缺失且没有可打包的常量内容`);
    const buffer = packBlock(source, base, spec.k, spec.n, spec.dtype);
    const repaired = this.blobExists(spec.key);
    this.publish(spec.key, identity, buffer);
    this.admit(spec.key, buffer);
    return {
      spec, buffer, data: packView(spec, buffer),
      status: repaired ? "repacked" : "prepared", resident: this.cache.has(spec.key),
    };
  }

  inspect(key: string, bytes: number): { present: boolean; valid: boolean; resident: boolean } {
    const residentEntry = this.cache.get(key);
    if (residentEntry && residentEntry.buffer.byteLength === bytes) {
      return { present: true, valid: true, resident: true };
    }
    if (this.root === null) return { present: false, valid: false, resident: false };
    const buffer = this.readDurable(key, bytes);
    return { present: buffer !== null, valid: buffer !== null, resident: false };
  }

  warm(key: string, spec: PackKeySpec): boolean {
    if (this.cache.has(key)) {
      this.touch(key);
      return true;
    }
    const durable = this.readDurable(key, spec.bytes);
    if (durable === null) return false;
    this.admit(key, durable);
    return this.cache.has(key);
  }

  capacity(): PackCapacity {
    let artifactCount = 0;
    let storeBytes = 0;
    if (this.root !== null) {
      for (const entry of readdirSync(this.root, { withFileTypes: true })) {
        if (entry.isFile() && entry.name.endsWith(".bin") && PACK_KEY_PATTERN.test(entry.name.slice(0, -4))) {
          artifactCount++;
          try {
            storeBytes += statSync(join(this.root, entry.name)).size;
          } catch {
            // 并发发布中的临时/消失文件忽略
          }
        }
      }
    }
    return {
      root: this.root, limitBytes: this.residentLimitBytes, residentBytes: this.residentBytes,
      freeBytes: Math.max(0, this.residentLimitBytes - this.residentBytes),
      artifactCount, storeBytes,
    };
  }

  catalog(): PackCatalogEntry[] {
    const entries: PackCatalogEntry[] = [];
    if (this.root === null) {
      for (const [key, entry] of this.cache) {
        entries.push({
          key, dtype: "f32", k: 0, n: 0, bytes: entry.bytes, contentDigest: "",
          blobSha256: null, resident: true, createdAt: null,
        });
      }
      return entries.sort((a, b) => a.key.localeCompare(b.key));
    }
    for (const file of readdirSync(this.root, { withFileTypes: true })) {
      if (!file.isFile() || !file.name.endsWith(".bin")) continue;
      const key = file.name.slice(0, -4);
      if (!PACK_KEY_PATTERN.test(key)) continue;
      let manifest: PackManifest | null = null;
      try {
        manifest = JSON.parse(readFileSync(this.manifestPath(key), "utf8")) as PackManifest;
      } catch {
        manifest = null;
      }
      entries.push({
        key,
        dtype: manifest?.identity.dtype ?? "f32",
        k: manifest?.identity.k ?? 0,
        n: manifest?.identity.n ?? 0,
        bytes: manifest?.bytes ?? statSync(join(this.root, file.name)).size,
        contentDigest: manifest?.identity.contentDigest ?? "",
        blobSha256: manifest?.blobSha256 ?? null,
        resident: this.cache.has(key),
        createdAt: manifest?.createdAt ?? null,
      });
    }
    return entries.sort((a, b) => a.key.localeCompare(b.key));
  }

  checkDirectories(): void {
    if (this.root === null) return;
    demand(statSync(this.root).isDirectory(), "STORAGE_UNAVAILABLE", "投影制品目录无法读取");
  }
}
