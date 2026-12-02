import { BoundGraph } from "../graph/bind.js";
import { DType, count, materialize, Storage } from "../graph/tensor.js";
import { array, demand, fields, identifier, integer, option } from "../graph/wire.js";
import { digestId } from "../ledger/digest.js";
import { offset, MatrixLayout } from "../cpu/layout.js";
import { COLUMN_TILE, packedMatmulFromBlocks } from "../cpu/packed.js";
import {
  AcquiredPack, PackCapacity, PackKeySpec, PackPolicy, PACK_POLICIES, PACK_PROTOCOL, PACK_ENGINE, PackStore,
  blockContentDigest, makePackIdentity, packKeyFor, packSpecFor,
} from "../cpu/pack-store.js";
import { MAX_BYTES, MAX_VISITS } from "./plan.js";
import type { Step } from "./plan.js";

/* ---------------- 计划内的确定性投影描述（随计划归档） ---------------- */

export interface PackBlockRecord {
  key: string;
  dtype: DType;
  k: number;
  n: number;
  elements: number;
  bytes: number;
  contentDigest: string;
  /** 常量图值名，仅用于溯源；绝不是复用凭据。 */
  constant: string;
  constantShape: number[];
  /** 该物理块在常量扁平存储中的起始元素偏移。 */
  offset: number;
  /** 哪些输出批平坦下标读取这个物理块（广播映射）。 */
  batches: number[];
  packVisits: number;
}

export interface PackStepRecord {
  stepId: string;
  nodeId: string;
  right: string;
  tileColumns: number;
  blocks: PackBlockRecord[];
  computeVisits: number;
  /** 该步骤不同物理块各打包一次的访问量。 */
  packVisits: number;
  /** 旧内核按每个输出批重复打包的访问量（节省基线）。 */
  legacyPackVisits: number;
  nominalVisits: number;
  /** 该步骤内去重 key 的制品字节合计。 */
  uniqueBytes: number;
}

export interface PackKeyRecord {
  key: string;
  dtype: DType;
  k: number;
  n: number;
  bytes: number;
  contentDigest: string;
}

export interface PackPlanRecord {
  protocol: string;
  engine: string;
  tileColumns: number;
  policy: PackPolicy;
  steps: PackStepRecord[];
  keys: PackKeyRecord[];
  packBytes: number;
}

/**
 * 依据实际绑定图与最终步骤布局推导制品需求。只有右参数是图登记常量的
 * matmul-packed 步骤才参与；输入或上游节点产物一律不登记。
 */
export function analyzePackPlan(bound: BoundGraph, steps: readonly Step[], policy: PackPolicy): PackPlanRecord | undefined {
  if (policy === "off") return undefined;
  const stepRecords: PackStepRecord[] = [];
  const keyRecords = new Map<string, PackKeyRecord>();
  const keyOrder: string[] = [];

  for (const step of steps) {
    if (step.call.kind !== "matmul-packed") continue;
    const rightId = step.args[1];
    if (rightId === undefined || !Object.hasOwn(bound.graph.constants, rightId)) continue;
    const constant = bound.graph.constants[rightId];
    const tensor = materialize(constant);
    const layout = step.call.layout;
    const { blocks, k, n } = layout;
    const batchCount = count(blocks);

    const groups = new Map<number, number[]>();
    for (let batch = 0; batch < batchCount; batch++) {
      const base = offset(batch, blocks, layout.right);
      const list = groups.get(base);
      if (list) list.push(batch);
      else groups.set(base, [batch]);
    }

    const blocks2: PackBlockRecord[] = [];
    const stepKeys = new Set<string>();
    let uniqueBytes = 0;
    for (const [base, batches] of [...groups.entries()].sort((a, b) => a[0] - b[0])) {
      const spec = packSpecFor(tensor.data, base, constant.dtype, k, n);
      blocks2.push({
        key: spec.key, dtype: spec.dtype, k, n, elements: k * n, bytes: spec.bytes,
        contentDigest: spec.contentDigest, constant: rightId, constantShape: [...constant.shape],
        offset: base, batches, packVisits: k * n,
      });
      if (!keyRecords.has(spec.key)) {
        keyRecords.set(spec.key, {
          key: spec.key, dtype: spec.dtype, k, n, bytes: spec.bytes, contentDigest: spec.contentDigest,
        });
        keyOrder.push(spec.key);
      }
      if (!stepKeys.has(spec.key)) {
        stepKeys.add(spec.key);
        uniqueBytes += spec.bytes;
      }
    }

    const computeVisits = count(step.spec.shape) * k;
    const packVisits = blocks2.reduce((total, block) => total + block.packVisits, 0);
    stepRecords.push({
      stepId: step.id, nodeId: step.id, right: rightId, tileColumns: COLUMN_TILE,
      blocks: blocks2, computeVisits, packVisits,
      legacyPackVisits: batchCount * k * n,
      nominalVisits: computeVisits + packVisits, uniqueBytes,
    });
  }

  if (stepRecords.length === 0) return undefined;
  return {
    protocol: PACK_PROTOCOL, engine: PACK_ENGINE, tileColumns: COLUMN_TILE, policy,
    steps: stepRecords, keys: keyOrder.map(key => keyRecords.get(key)!),
    packBytes: keyOrder.reduce((total, key) => total + keyRecords.get(key)!.bytes, 0),
  };
}

/* ---------------- 运行期成本统计（写入运行证据） ---------------- */

export interface PackStepStats {
  stepId: string;
  reused: number;
  prepared: number;
  repacked: number;
  reusedKeys: string[];
  preparedKeys: string[];
  repackedKeys: string[];
  /** 本次实际执行的打包元素访问量。 */
  packVisits: number;
  /** 因复用而省去的打包访问量。 */
  savedVisits: number;
  /** 该步骤涉及的去重制品字节。 */
  bytes: number;
  reusedBytes: number;
  preparedBytes: number;
  repackedBytes: number;
}

export interface PackRuntimeStats {
  enabled: true;
  blockUses: number;
  reused: number;
  prepared: number;
  repacked: number;
  packVisits: number;
  savedVisits: number;
  /** 本次运行占用的唯一制品字节（计入运行额度）。 */
  packBytes: number;
  reusedBytes: number;
  preparedBytes: number;
  repackedBytes: number;
  keys: string[];
  steps: PackStepStats[];
}

export interface StepPackExecutionArgs {
  record: PackStepRecord;
  left: Storage;
  right: Storage;
  layout: MatrixLayout;
  dtype: DType;
  write: (index: number, value: number) => void;
}

/** 一次运行内的制品取用：同 key 在本运行的后续步骤/批直接共享。 */
export class PackExecution {
  private readonly used = new Map<string, AcquiredPack>();
  private readonly keyBytes = new Map<string, number>();

  constructor(private readonly store: PackStore) {}

  runStep(args: StepPackExecutionArgs): { visits: number; stats: PackStepStats } {
    const { record, left, right, layout, dtype, write } = args;
    const blockPacks = new Map<number, Storage>();
    const stats: PackStepStats = {
      stepId: record.stepId, reused: 0, prepared: 0, repacked: 0,
      reusedKeys: [], preparedKeys: [], repackedKeys: [],
      packVisits: 0, savedVisits: 0, bytes: record.uniqueBytes,
      reusedBytes: 0, preparedBytes: 0, repackedBytes: 0,
    };

    for (const block of record.blocks) {
      // 运行时用当前右矩阵字节重新核对凭据；内容一变 key 必变，绝不会用旧制品。
      const actualDigest = blockContentDigest(right, block.offset, block.k * block.n);
      const identity = makePackIdentity(dtype, block.k, block.n, actualDigest);
      const actualKey = packKeyFor(identity);
      let acquired = this.used.get(actualKey);
      let packedNow = false;
      let outcome: AcquiredPack["status"] = "reused";
      if (acquired === undefined) {
        const spec: PackKeySpec = {
          key: actualKey, dtype, k: block.k, n: block.n, bytes: block.bytes, contentDigest: actualDigest,
        };
        acquired = this.store.acquire(spec, identity, right, block.offset);
        this.used.set(actualKey, acquired);
        this.keyBytes.set(actualKey, acquired.spec.bytes);
        outcome = acquired.status;
        packedNow = outcome !== "reused";
      }
      for (const batch of block.batches) blockPacks.set(batch, acquired.data);

      if (packedNow) {
        stats.packVisits += block.packVisits;
        if (outcome === "prepared") {
          stats.prepared++;
          stats.preparedKeys.push(actualKey);
          stats.preparedBytes += block.bytes;
        } else {
          stats.repacked++;
          stats.repackedKeys.push(actualKey);
          stats.repackedBytes += block.bytes;
        }
      } else {
        stats.reused++;
        stats.reusedKeys.push(actualKey);
        stats.reusedBytes += block.bytes;
        stats.savedVisits += block.packVisits;
      }
    }

    const computeVisits = packedMatmulFromBlocks(left, layout, blockPacks, write);
    return { visits: computeVisits + stats.packVisits, stats };
  }

  summarize(stepStats: readonly PackStepStats[]): PackRuntimeStats {
    const total = (key: keyof Pick<PackStepStats, "reused" | "prepared" | "repacked" | "packVisits" | "savedVisits"
      | "reusedBytes" | "preparedBytes" | "repackedBytes">) =>
      stepStats.reduce((sum, step) => sum + step[key], 0);
    return {
      enabled: true,
      blockUses: stepStats.reduce((sum, step) => sum + step.reused + step.prepared + step.repacked, 0),
      reused: total("reused"), prepared: total("prepared"), repacked: total("repacked"),
      packVisits: total("packVisits"), savedVisits: total("savedVisits"),
      packBytes: [...this.keyBytes.values()].reduce((sum, bytes) => sum + bytes, 0),
      reusedBytes: total("reusedBytes"), preparedBytes: total("preparedBytes"), repackedBytes: total("repackedBytes"),
      keys: [...this.keyBytes.keys()].sort(),
      steps: [...stepStats],
    };
  }
}

/* ---------------- 开跑前的承诺/容量评估 ---------------- */

export interface PackReservationKey {
  key: string;
  dtype: DType;
  k: number;
  n: number;
  bytes: number;
  contentDigest: string;
  state: "committed" | "pending";
  resident: boolean;
  usedBy: { stepId: string; right: string }[];
}

export interface PackReservationStepBlock {
  key: string;
  state: "committed" | "pending";
  resident: boolean;
  offset: number;
  batches: number[];
  bytes: number;
}

export interface PackReservationStep {
  stepId: string;
  nodeId: string;
  right: string;
  blocks: PackReservationStepBlock[];
}

export interface PackReservation {
  enabled: boolean;
  policy: PackPolicy;
  budgetBytes: number;
  sourceBytes: number;
  slotBytes: number;
  scratchBytes: number;
  workspaceBytes: number;
  packBytes: number;
  requiredBytes: number;
  fits: boolean;
  ready: boolean;
  capacity: PackCapacity;
  committedKeys: PackReservationKey[];
  pendingKeys: PackReservationKey[];
  steps: PackReservationStep[];
  totals: {
    keyCount: number;
    committedCount: number;
    pendingCount: number;
    committedBytes: number;
    pendingBytes: number;
    computeVisits: number;
    nominalPackVisits: number;
    legacyPackVisits: number;
    estimatedVisits: number;
    reuseSavedVisits: number;
  };
}

function disabledReservation(budgetBytes: number, capacity: PackCapacity): PackReservation {
  return {
    enabled: false, policy: "off", budgetBytes,
    sourceBytes: 0, slotBytes: 0, scratchBytes: 0, workspaceBytes: 0, packBytes: 0,
    requiredBytes: 0, fits: true, ready: true, capacity,
    committedKeys: [], pendingKeys: [], steps: [],
    totals: {
      keyCount: 0, committedCount: 0, pendingCount: 0, committedBytes: 0, pendingBytes: 0,
      computeVisits: 0, nominalPackVisits: 0, legacyPackVisits: 0, estimatedVisits: 0, reuseSavedVisits: 0,
    },
  };
}

/**
 * 对照当前制品库实况评估一笔计划：已验证存在的 key 是可承诺复用；缺失 key
 * 只能在办理时准备。预算按“张量工作区 + 唯一常驻制品字节”核对，容量快照
 * 反映进程内 LRU 驻留现状。
 */
export function assessPackReservation(store: PackStore, plan: {
  config: { budgetBytes: number; packs: PackPolicy };
  sourceBytes: number; slotBytes: number; scratchBytes: number; requiredBytes: number;
  estimatedVisits: number;
  packs?: PackPlanRecord;
}): PackReservation {
  const capacity = store.capacity();
  if (!plan.packs) return disabledReservation(plan.config.budgetBytes, capacity);
  const record = plan.packs;
  const stateByKey = new Map<string, { state: "committed" | "pending"; resident: boolean }>();
  const usedBy = new Map<string, { stepId: string; right: string }[]>();
  for (const step of record.steps) {
    for (const block of step.blocks) {
      const list = usedBy.get(block.key) ?? [];
      list.push({ stepId: step.stepId, right: step.right });
      usedBy.set(block.key, list);
    }
  }
  for (const key of record.keys) {
    const inspection = store.inspect(key.key, key.bytes);
    stateByKey.set(key.key, {
      state: inspection.valid ? "committed" : "pending",
      resident: inspection.resident,
    });
  }
  // 把已承诺但尚未驻留的磁盘制品预热进 LRU，使紧接着的运行在同一进程内命中。
  for (const key of record.keys) {
    const state = stateByKey.get(key.key)!;
    if (state.state === "committed" && !state.resident) {
      const spec: PackKeySpec = {
        key: key.key, dtype: key.dtype, k: key.k, n: key.n, bytes: key.bytes, contentDigest: key.contentDigest,
      };
      if (store.warm(key.key, spec)) state.resident = true;
    }
  }

  const committedKeys: PackReservationKey[] = [];
  const pendingKeys: PackReservationKey[] = [];
  for (const key of record.keys) {
    const state = stateByKey.get(key.key)!;
    const entry: PackReservationKey = {
      key: key.key, dtype: key.dtype, k: key.k, n: key.n, bytes: key.bytes,
      contentDigest: key.contentDigest, state: state.state, resident: state.resident,
      usedBy: usedBy.get(key.key) ?? [],
    };
    (state.state === "committed" ? committedKeys : pendingKeys).push(entry);
  }

  const steps: PackReservationStep[] = record.steps.map(step => ({
    stepId: step.stepId, nodeId: step.nodeId, right: step.right,
    blocks: step.blocks.map(block => {
      const state = stateByKey.get(block.key)!;
      return {
        key: block.key, state: state.state, resident: state.resident,
        offset: block.offset, batches: [...block.batches], bytes: block.bytes,
      };
    }),
  }));

  const workspaceBytes = plan.sourceBytes + plan.slotBytes + plan.scratchBytes;
  const packBytes = record.packBytes;
  const requiredBytes = workspaceBytes + packBytes;
  const fits = requiredBytes === plan.requiredBytes && requiredBytes <= plan.config.budgetBytes;
  const pendingCount = pendingKeys.length;
  const ready = fits && (record.policy !== "required" || pendingCount === 0);
  const computeVisits = record.steps.reduce((sum, step) => sum + step.computeVisits, 0);
  const nominalPackVisits = record.steps.reduce((sum, step) => sum + step.packVisits, 0);
  const legacyPackVisits = record.steps.reduce((sum, step) => sum + step.legacyPackVisits, 0);
  // 若所有已承诺 key 都被复用，相对旧的逐批重打包可节省的打包访问量。
  const reuseSavedVisits = record.steps.reduce((sum, step) =>
    sum + step.blocks.reduce((inner, block) => {
      const state = stateByKey.get(block.key)!;
      return inner + (state.state === "committed" ? block.packVisits : 0);
    }, 0), 0);

  return {
    enabled: true, policy: record.policy, budgetBytes: plan.config.budgetBytes,
    sourceBytes: plan.sourceBytes, slotBytes: plan.slotBytes, scratchBytes: plan.scratchBytes,
    workspaceBytes, packBytes, requiredBytes, fits, ready,
    capacity: store.capacity(), committedKeys, pendingKeys, steps,
    totals: {
      keyCount: record.keys.length,
      committedCount: committedKeys.length, pendingCount: pendingKeys.length,
      committedBytes: committedKeys.reduce((sum, key) => sum + key.bytes, 0),
      pendingBytes: pendingKeys.reduce((sum, key) => sum + key.bytes, 0),
      computeVisits, nominalPackVisits, legacyPackVisits,
      estimatedVisits: plan.estimatedVisits, reuseSavedVisits,
    },
  };
}

/* ---------------- 归档解码（容错、严格校验） ---------------- */

export function readPackPolicy(value: unknown, path: string): PackPolicy {
  return option(value, path, PACK_POLICIES);
}

function readPackBlock(value: unknown, path: string): PackBlockRecord {
  const raw = fields(value, path, [
    "key", "dtype", "k", "n", "elements", "bytes", "contentDigest", "constant", "constantShape",
    "offset", "batches", "packVisits",
  ]);
  const key = digestId(raw.key, path + ".key");
  const dtype = option(raw.dtype, path + ".dtype", ["f32", "f64"] as const);
  const k = integer(raw.k, path + ".k", 1, MAX_VISITS);
  const n = integer(raw.n, path + ".n", 1, MAX_VISITS);
  const elements = integer(raw.elements, path + ".elements", 1, MAX_VISITS);
  const bytes = integer(raw.bytes, path + ".bytes", 1, MAX_BYTES);
  demand(elements === k * n && bytes === elements * (dtype === "f32" ? 4 : 8),
    "CORRUPT", `${path} 的制品尺寸与精度不符`);
  const contentDigest = digestId(raw.contentDigest, path + ".contentDigest");
  const constant = identifier(raw.constant, path + ".constant");
  const constantShape = array(raw.constantShape, path + ".constantShape", 6)
    .map(dim => integer(dim, path + ".constantShape", 1, 2 ** 20));
  const offset = integer(raw.offset, path + ".offset", 0, MAX_BYTES);
  const batches = array(raw.batches, path + ".batches", 256)
    .map(batch => integer(batch, path + ".batches", 0, MAX_VISITS));
  demand(batches.length > 0 && new Set(batches).size === batches.length, "CORRUPT", `${path} 的批映射不完整`);
  const packVisits = integer(raw.packVisits, path + ".packVisits", 1, MAX_VISITS);
  demand(packVisits === k * n, "CORRUPT", `${path} 的打包工作量不符`);
  return {
    key, dtype, k, n, elements, bytes, contentDigest, constant, constantShape, offset, batches, packVisits,
  };
}

export function readPackStepRecord(value: unknown, path: string): PackStepRecord {
  const raw = fields(value, path, [
    "stepId", "nodeId", "right", "tileColumns", "blocks", "computeVisits", "packVisits",
    "legacyPackVisits", "nominalVisits", "uniqueBytes",
  ]);
  const stepId = identifier(raw.stepId, path + ".stepId");
  const nodeId = identifier(raw.nodeId, path + ".nodeId");
  const right = identifier(raw.right, path + ".right");
  const tileColumns = integer(raw.tileColumns, path + ".tileColumns", 1, 256);
  const blocks = array(raw.blocks, path + ".blocks", 256).map((block, i) =>
    readPackBlock(block, `${path}.blocks[${i}]`));
  const computeVisits = integer(raw.computeVisits, path + ".computeVisits", 0, MAX_VISITS);
  const packVisits = integer(raw.packVisits, path + ".packVisits", 0, MAX_VISITS);
  const legacyPackVisits = integer(raw.legacyPackVisits, path + ".legacyPackVisits", 0, MAX_VISITS);
  const nominalVisits = integer(raw.nominalVisits, path + ".nominalVisits", 0, MAX_VISITS);
  const uniqueBytes = integer(raw.uniqueBytes, path + ".uniqueBytes", 0, MAX_BYTES);
  demand(tileColumns === COLUMN_TILE && blocks.length > 0, "CORRUPT", `${path} 的打包格式不受支持`);
  demand(packVisits === blocks.reduce((sum, block) => sum + block.packVisits, 0),
    "CORRUPT", `${path} 的打包访问量合计不符`);
  demand(nominalVisits === computeVisits + packVisits, "CORRUPT", `${path} 的名义访问量不符`);
  return {
    stepId, nodeId, right, tileColumns, blocks, computeVisits, packVisits, legacyPackVisits,
    nominalVisits, uniqueBytes,
  };
}

export function readPackPlanRecord(value: unknown): PackPlanRecord {
  const raw = fields(value, "packs", ["protocol", "engine", "tileColumns", "policy", "steps", "keys", "packBytes"]);
  demand(raw.protocol === PACK_PROTOCOL && raw.engine === PACK_ENGINE
    && raw.tileColumns === COLUMN_TILE, "INCOMPATIBLE", "计划的投影制品协议版本不受支持");
  const policy = readPackPolicy(raw.policy, "packs.policy");
  const steps = array(raw.steps, "packs.steps", 256).map((step, i) => readPackStepRecord(step, `packs.steps[${i}]`));
  const keys = array(raw.keys, "packs.keys", 256).map((entry, i) => {
    const path = `packs.keys[${i}]`;
    const rawKey = fields(entry, path, ["key", "dtype", "k", "n", "bytes", "contentDigest"]);
    const key = digestId(rawKey.key, path + ".key");
    const contentDigest = digestId(rawKey.contentDigest, path + ".contentDigest");
    return {
      key,
      dtype: option(rawKey.dtype, path + ".dtype", ["f32", "f64"] as const),
      k: integer(rawKey.k, path + ".k", 1, MAX_VISITS),
      n: integer(rawKey.n, path + ".n", 1, MAX_VISITS),
      bytes: integer(rawKey.bytes, path + ".bytes", 1, MAX_BYTES),
      contentDigest,
    };
  });
  const packBytes = integer(raw.packBytes, "packs.packBytes", 0, MAX_BYTES);
  demand(packBytes === keys.reduce((sum, key) => sum + key.bytes, 0)
    && new Set(keys.map(key => key.key)).size === keys.length, "CORRUPT", "制品 key 合计不符");
  demand(steps.every(step => step.blocks.every(block => keys.some(key => key.key === block.key))),
    "CORRUPT", "计划步骤引用了未登记的制品 key");
  return { protocol: PACK_PROTOCOL, engine: PACK_ENGINE, tileColumns: COLUMN_TILE, policy, steps, keys, packBytes };
}

export function readPackStepStats(value: unknown, path: string): PackStepStats {
  const raw = fields(value, path, [
    "stepId", "reused", "prepared", "repacked", "reusedKeys", "preparedKeys", "repackedKeys",
    "packVisits", "savedVisits", "bytes", "reusedBytes", "preparedBytes", "repackedBytes",
  ]);
  const names = (field: string) => array(raw[field], `${path}.${field}`, 256)
    .map((entry, i) => digestId(entry, `${path}.${field}[${i}]`));
  return {
    stepId: identifier(raw.stepId, path + ".stepId"),
    reused: integer(raw.reused, path + ".reused", 0, 256),
    prepared: integer(raw.prepared, path + ".prepared", 0, 256),
    repacked: integer(raw.repacked, path + ".repacked", 0, 256),
    reusedKeys: names("reusedKeys"),
    preparedKeys: names("preparedKeys"),
    repackedKeys: names("repackedKeys"),
    packVisits: integer(raw.packVisits, path + ".packVisits", 0, MAX_VISITS),
    savedVisits: integer(raw.savedVisits, path + ".savedVisits", 0, MAX_VISITS),
    bytes: integer(raw.bytes, path + ".bytes", 0, MAX_BYTES),
    reusedBytes: integer(raw.reusedBytes, path + ".reusedBytes", 0, MAX_BYTES),
    preparedBytes: integer(raw.preparedBytes, path + ".preparedBytes", 0, MAX_BYTES),
    repackedBytes: integer(raw.repackedBytes, path + ".repackedBytes", 0, MAX_BYTES),
  };
}

export function readPackRuntimeStats(value: unknown): PackRuntimeStats {
  const raw = fields(value, "stats.pack", [
    "enabled", "blockUses", "reused", "prepared", "repacked", "packVisits", "savedVisits",
    "packBytes", "reusedBytes", "preparedBytes", "repackedBytes", "keys", "steps",
  ]);
  demand(raw.enabled === true, "CORRUPT", "运行制品统计的启用标记不符");
  const keys = array(raw.keys, "stats.pack.keys", 256)
    .map((entry, i) => digestId(entry, `stats.pack.keys[${i}]`));
  const steps = array(raw.steps, "stats.pack.steps", 256)
    .map((entry, i) => readPackStepStats(entry, `stats.pack.steps[${i}]`));
  return {
    enabled: true,
    blockUses: integer(raw.blockUses, "stats.pack.blockUses", 0, 256),
    reused: integer(raw.reused, "stats.pack.reused", 0, 256),
    prepared: integer(raw.prepared, "stats.pack.prepared", 0, 256),
    repacked: integer(raw.repacked, "stats.pack.repacked", 0, 256),
    packVisits: integer(raw.packVisits, "stats.pack.packVisits", 0, MAX_VISITS),
    savedVisits: integer(raw.savedVisits, "stats.pack.savedVisits", 0, MAX_VISITS),
    packBytes: integer(raw.packBytes, "stats.pack.packBytes", 0, MAX_BYTES),
    reusedBytes: integer(raw.reusedBytes, "stats.pack.reusedBytes", 0, MAX_BYTES),
    preparedBytes: integer(raw.preparedBytes, "stats.pack.preparedBytes", 0, MAX_BYTES),
    repackedBytes: integer(raw.repackedBytes, "stats.pack.repackedBytes", 0, MAX_BYTES),
    keys, steps,
  };
}
