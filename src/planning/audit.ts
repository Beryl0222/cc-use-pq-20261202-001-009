import { BoundGraph } from "../graph/bind.js";
import { byteWidth, count, sameShape, TensorSpec } from "../graph/tensor.js";
import { demand } from "../graph/wire.js";
import { Kernel } from "../cpu/contract.js";
import { digest } from "../ledger/digest.js";
import { Plan } from "./plan.js";
import { RuntimeStats } from "./run.js";
import { analyzePackPlan } from "./packs.js";

interface Allocation {
  tensor: TensorSpec;
  slot: number | null;
}

export interface TraceStep {
  id: string;
  kernel: Kernel;
  slot: number;
  occupancy: number;
  workspace: number;
  bytesAfterRelease: number;
  reused: boolean;
  visits: number;
  remainingValues: string[];
  pack?: {
    nominalVisits: number;
    packVisits: number;
    computeVisits: number;
    uniqueBytes: number;
  };
}

export interface PlanTrace {
  sourceBytes: number;
  arenaBytes: number;
  workspaceBytes: number;
  packBytes: number;
  requiredBytes: number;
  logicalPeakBytes: number;
  retainedBytes: number;
  estimatedVisits: number;
  reusedWrites: number;
  steps: TraceStep[];
}

function size(tensor: TensorSpec): number {
  return count(tensor.shape) * byteWidth(tensor.dtype);
}

function references(plan: Omit<Plan, "id">): Map<string, number> {
  const uses = new Map<string, number>();
  for (const target of [...plan.steps.flatMap(step => step.args), ...Object.values(plan.outputs)]) {
    uses.set(target, (uses.get(target) ?? 0) + 1);
  }
  return uses;
}

function symbolsMatch(bound: BoundGraph, key: string, recorded: TensorSpec): boolean {
  const actual = bound.specs.get(key);
  return actual !== undefined && actual.dtype === recorded.dtype && sameShape(actual.shape, recorded.shape);
}

export function tracePlan(bound: BoundGraph, plan: Omit<Plan, "id">): PlanTrace {
  demand(plan.graphHash === digest(bound.graph) && digest(bound.graph.outputs) === digest(plan.outputs),
    "PLAN", "计划追踪的输出与原图不符");
  const uses = references(plan);
  const sourceNames = new Set(plan.sources);
  demand(sourceNames.size === plan.sources.length
    && [...bound.sources.keys()].every(key => sourceNames.has(key) === uses.has(key)),
    "PLAN", "计划的图输入覆盖不符");
  const live = new Map<string, Allocation>();
  let sourceBytes = 0;
  for (const name of sourceNames) {
    const tensor = bound.sources.get(name);
    demand(tensor && uses.has(name), "PLAN", `${name} 无可核验的来源`);
    sourceBytes += size(tensor);
    live.set(name, { tensor, slot: null });
  }
  const slots = new Map(plan.slots.map(slot => [slot.id, slot]));
  demand(slots.size === plan.slots.length, "PLAN", "计划缓冲槽编号重复");
  const arenaBytes = [...slots.values()].reduce((sum, slot) => sum + slot.elements * byteWidth(slot.dtype), 0);
  // 制品投影必须能由当前绑定图与布局重新推导，防止归档计划被替换为不匹配的复用凭据。
  if (plan.packs !== undefined) {
    const expected = analyzePackPlan(bound, plan.steps, plan.packs.policy);
    demand(expected !== undefined && digest(expected) === digest(plan.packs),
      "PLAN", "计划的投影制品描述与当前图的布局、精度或常量内容不符");
    for (const pack of plan.packs.steps) {
      const step = plan.steps.find(candidate => candidate.id === pack.stepId);
      demand(step?.pack !== undefined && digest(step.pack) === digest(pack),
        "PLAN", `步骤 ${pack.stepId} 的制品投影与计划摘要不符`);
    }
  } else {
    demand(plan.packBytes === 0 && plan.steps.every(step => step.pack === undefined),
      "PLAN", "计划缺少制品投影却带有制品步骤");
  }
  const original = new Map(bound.nodes.map(({ node }) => [node.id, node]));
  const activeSlots = new Map<number, string>();
  const usedSlots = new Set<number>();
  const seenNodes = new Set<string>();
  let current = sourceBytes;
  let logicalPeakBytes = current;
  let workspaceBytes = 0;
  let estimatedVisits = 0;
  let reusedWrites = 0;
  const steps: TraceStep[] = [];

  for (const step of plan.steps) {
    const node = original.get(step.id);
    demand(node && !seenNodes.has(step.id) && uses.has(step.id)
      && node.args.length === step.args.length && node.args.every((arg, i) => arg === step.args[i])
      && symbolsMatch(bound, step.id, step.spec), "PLAN", `${step.id} 的算子或张量合同与原图不符`);
    seenNodes.add(step.id);
    const slot = slots.get(step.slot);
    demand(slot && slot.dtype === step.spec.dtype && slot.elements >= count(step.spec.shape),
      "PLAN", `${step.id} 的缓冲槽规格不足`);
    demand(!activeSlots.has(step.slot), "PLAN", `${step.id} 会覆盖仍在使用的 ${activeSlots.get(step.slot)}`);
    const reused = usedSlots.has(step.slot);
    if (reused) reusedWrites++;
    usedSlots.add(step.slot);
    activeSlots.set(step.slot, step.id);
    live.set(step.id, { tensor: step.spec, slot: step.slot });
    current += size(step.spec);
    const occupancy = current;
    workspaceBytes = Math.max(workspaceBytes, step.scratchBytes);
    const packWorkspace = step.pack?.uniqueBytes ?? 0;
    logicalPeakBytes = Math.max(logicalPeakBytes, current + step.scratchBytes + packWorkspace);
    estimatedVisits += step.visits;
    const released = new Set<string>();
    for (const arg of step.args) {
      const existing = live.get(arg);
      const remaining = (uses.get(arg) ?? 0) - 1;
      demand(existing && remaining >= 0 && arg !== step.id, "PLAN", `${step.id} 的输入 ${arg} 不可读`);
      uses.set(arg, remaining);
      if (remaining === 0) {
        current -= size(existing.tensor);
        live.delete(arg);
        released.add(arg);
        if (existing.slot !== null) activeSlots.delete(existing.slot);
      }
    }
    demand(released.size === step.release.length && step.release.every(arg => released.has(arg))
      && new Set(step.release).size === released.size, "PLAN", `${step.id} 的释放时机与消费者不符`);
    steps.push({
      id: step.id, kernel: step.call.kind, slot: step.slot, occupancy, workspace: step.scratchBytes,
      bytesAfterRelease: current, reused, visits: step.visits, remainingValues: [...live.keys()].sort(),
      pack: step.pack ? {
        nominalVisits: step.pack.nominalVisits,
        packVisits: step.pack.packVisits,
        computeVisits: step.pack.computeVisits,
        uniqueBytes: step.pack.uniqueBytes,
      } : undefined,
    });
  }
  const retained = new Set(Object.values(plan.outputs));
  demand(retained.size === live.size && [...retained].every(name => live.has(name)) && usedSlots.size === slots.size,
    "PLAN", "退出时保留的图值或槽不完整");
  const packBytes = plan.packs?.packBytes ?? 0;
  const requiredBytes = sourceBytes + arenaBytes + workspaceBytes + packBytes;
  demand(requiredBytes <= plan.config.budgetBytes && requiredBytes === plan.requiredBytes
    && sourceBytes === plan.sourceBytes && arenaBytes === plan.slotBytes && workspaceBytes === plan.scratchBytes
    && packBytes === plan.packBytes
    && logicalPeakBytes === plan.logicalPeakBytes && estimatedVisits === plan.estimatedVisits,
    "PLAN", "追踪的容量或算子工作量与计划摘要不符");
  return {
    sourceBytes, arenaBytes, workspaceBytes, packBytes, requiredBytes,
    logicalPeakBytes, retainedBytes: current, estimatedVisits, reusedWrites, steps,
  };
}

export function verifyStats(trace: PlanTrace, stats: RuntimeStats): void {
  demand(stats.requiredBytes === trace.requiredBytes && stats.sourceBytes === trace.sourceBytes
    && stats.slotBytes === trace.arenaBytes && stats.scratchBytes === trace.workspaceBytes
    && (stats.packBytes ?? 0) === trace.packBytes
    && stats.logicalPeakBytes === trace.logicalPeakBytes && stats.retainedBytes === trace.retainedBytes
    && stats.reusedWrites === trace.reusedWrites,
    "CORRUPT", "保存的运行总量与原计划的容量或访问证据不符");
  if (trace.packBytes > 0) {
    const pack = stats.pack;
    demand(pack !== undefined && pack.enabled && stats.packBytes === pack.packBytes,
      "CORRUPT", "打包制品计划缺少对应的运行制品统计");
    demand(stats.visits + pack.savedVisits === trace.estimatedVisits,
      "CORRUPT", "制品复用节省的访问量无法与计划工作量对账");
    const stepPackAccesses = pack.steps.reduce((sum, step) => sum + step.packVisits + step.savedVisits, 0);
    const plannedPackAccesses = trace.steps.reduce((sum, step) => sum + (step.pack?.packVisits ?? 0), 0);
    demand(stepPackAccesses === plannedPackAccesses, "CORRUPT", "各步骤的准备/复用访问量与计划投影不符");
  } else {
    demand(stats.visits === trace.estimatedVisits && stats.pack === undefined && stats.packBytes === 0,
      "CORRUPT", "保存的运行访问量与原计划不符");
  }
  demand(Number.isFinite(stats.durationMs) && stats.durationMs >= 0
    && stats.steps.length === trace.steps.length, "CORRUPT", "运行计时或步骤数无效");
  const counts: RuntimeStats["kernels"] = {};
  for (const [i, planned] of trace.steps.entries()) {
    const ran = stats.steps[i];
    demand(ran.id === planned.id && ran.kernel === planned.kernel && ran.slot === planned.slot
      && ran.occupiedBytes === planned.occupancy && ran.scratchBytes === planned.workspace
      && ran.reused === planned.reused
      && Number.isFinite(ran.durationMs) && ran.durationMs >= 0 && ran.durationMs <= stats.durationMs,
      "CORRUPT", `步骤 ${planned.id} 的运行证据与计划不符`);
    if (planned.pack) {
      const pack = ran.pack;
      demand(pack !== undefined && pack.stepId === planned.id
        && ran.visits + pack.savedVisits === planned.visits
        && pack.packVisits + pack.savedVisits === planned.pack.packVisits
        && pack.bytes === planned.pack.uniqueBytes
        && pack.reused + pack.prepared + pack.repacked > 0,
        "CORRUPT", `步骤 ${planned.id} 的制品准备、复用或重新打包证据与计划不符`);
    } else {
      demand(ran.visits === planned.visits && ran.pack === undefined,
        "CORRUPT", `步骤 ${planned.id} 的内核访问次数超出计划`);
    }
    counts[ran.kernel] = (counts[ran.kernel] ?? 0) + 1;
  }
  demand(digest(counts) === digest(stats.kernels), "CORRUPT", "运行内核计数与步骤记录不符");
  if (stats.pack) {
    const summed = stats.pack.steps.reduce((acc, step) => ({
      reused: acc.reused + step.reused,
      prepared: acc.prepared + step.prepared,
      repacked: acc.repacked + step.repacked,
      packVisits: acc.packVisits + step.packVisits,
      savedVisits: acc.savedVisits + step.savedVisits,
      reusedBytes: acc.reusedBytes + step.reusedBytes,
      preparedBytes: acc.preparedBytes + step.preparedBytes,
      repackedBytes: acc.repackedBytes + step.repackedBytes,
      blockUses: acc.blockUses + step.reused + step.prepared + step.repacked,
    }), {
      reused: 0, prepared: 0, repacked: 0, packVisits: 0, savedVisits: 0,
      reusedBytes: 0, preparedBytes: 0, repackedBytes: 0, blockUses: 0,
    });
    demand(stats.pack.reused === summed.reused && stats.pack.prepared === summed.prepared
      && stats.pack.repacked === summed.repacked && stats.pack.packVisits === summed.packVisits
      && stats.pack.savedVisits === summed.savedVisits && stats.pack.blockUses === summed.blockUses
      && stats.pack.reusedBytes === summed.reusedBytes && stats.pack.preparedBytes === summed.preparedBytes
      && stats.pack.repackedBytes === summed.repackedBytes
      && stats.pack.steps.length === stats.steps.filter(step => step.pack !== undefined).length,
      "CORRUPT", "运行制品汇总与逐步骤记录不符");
  }
}
