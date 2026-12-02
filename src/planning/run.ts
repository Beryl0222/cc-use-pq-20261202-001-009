import { performance } from "node:perf_hooks";
import { BoundGraph } from "../graph/bind.js";
import { count, materialize, round, serialize, storage, Tensor, TensorLiteral } from "../graph/tensor.js";
import { demand, WorkbenchError } from "../graph/wire.js";
import { applyKernel } from "../cpu/kernels.js";
import { Kernel } from "../cpu/contract.js";
import { PackStore } from "../cpu/pack-store.js";
import { PackExecution, PackRuntimeStats, PackStepStats } from "./packs.js";
import { Plan } from "./plan.js";

export interface StepStats {
  id: string;
  kernel: Kernel;
  slot: number;
  occupiedBytes: number;
  scratchBytes: number;
  visits: number;
  reused: boolean;
  durationMs: number;
  pack?: PackStepStats;
}

export interface RuntimeStats {
  requiredBytes: number;
  sourceBytes: number;
  slotBytes: number;
  scratchBytes: number;
  packBytes: number;
  logicalPeakBytes: number;
  retainedBytes: number;
  reusedWrites: number;
  visits: number;
  kernels: Partial<Record<Kernel, number>>;
  durationMs: number;
  steps: StepStats[];
  pack?: PackRuntimeStats;
}

export interface Execution {
  outputs: Record<string, TensorLiteral>;
  stats: RuntimeStats;
}

export function runPlan(bound: BoundGraph, plan: Plan, packRuntime?: PackExecution): Execution {
  const started = performance.now();
  const values = new Map<string, Tensor>();
  for (const id of plan.sources) {
    values.set(id, materialize(bound.sources.get(id)!));
  }
  const arena = plan.slots.map(slot => storage(slot.dtype, slot.elements));
  const sourceBytes = [...values.values()].reduce((total, tensor) => total + tensor.data.byteLength, 0);
  const slotBytes = arena.reduce((total, slot) => total + slot.byteLength, 0);
  const scratch = new ArrayBuffer(plan.scratchBytes);
  const scratchBytes = scratch.byteLength;
  const packExecution = packRuntime ?? (plan.packs ? new PackExecution(new PackStore()) : undefined);
  const packStepStats: PackStepStats[] = [];
  const nodes = new Map(bound.nodes.map(node => [node.node.id, node]));
  const owners = new Map<number, string>();
  const slotsByValue = new Map<string, number>();
  const written = new Set<number>();
  const kernels: RuntimeStats["kernels"] = {};
  const steps: StepStats[] = [];
  let reusedWrites = 0;
  let visits = 0;
  let live = sourceBytes;
  let logicalPeakBytes = live;

  for (const step of plan.steps) {
    const target = arena[step.slot];
    const node = nodes.get(step.id);
    demand(node && target && !owners.has(step.slot), "PLAN", `步骤 ${step.id} 的槽被占用或不存在`);
    const operands = step.args.map(id => {
      const value = values.get(id);
      demand(value, "PLAN", `步骤 ${step.id} 读到了已释放的值 ${id}`);
      return value.data;
    });
    const data = target.subarray(0, count(step.spec.shape));
    demand(data.length === count(step.spec.shape), "PLAN", `${step.id} 的槽容量不足`);
    const start = performance.now();
    let actualVisits: number;
    let stepPack: PackStepStats | undefined;
    const packRecord = step.pack;
    if (packRecord && packExecution) {
      const matrixLayout = step.call.kind === "matmul-packed" ? step.call.layout : null;
      demand(matrixLayout !== null, "PLAN", `步骤 ${step.id} 的内核不是打包矩阵乘`);
      const result = packExecution.runStep({
        record: packRecord,
        left: operands[0]!,
        right: operands[1]!,
        layout: matrixLayout,
        dtype: step.spec.dtype,
        write: (index, value) => {
          const rounded = round(value, step.spec.dtype);
          if (!Number.isFinite(rounded)) {
            throw new WorkbenchError("NUMERIC", `${step.id} 在位置 ${index} 产生超出 ${step.spec.dtype} 的数值`, {
              node: step.id, index,
            });
          }
          data[index] = rounded;
        },
      });
      actualVisits = result.visits;
      stepPack = result.stats;
      packStepStats.push(stepPack);
    } else {
      actualVisits = applyKernel(node, step.call, operands, data, scratch);
      demand(actualVisits === step.visits, "PLAN", `${step.id} 的内核访问次数超出计划`);
    }
    const durationMs = performance.now() - start;
    values.set(step.id, { ...step.spec, data });
    owners.set(step.slot, step.id);
    slotsByValue.set(step.id, step.slot);
    const reused = written.has(step.slot);
    if (reused) reusedWrites++;
    written.add(step.slot);
    const kernel = step.call.kind;
    kernels[kernel] = (kernels[kernel] ?? 0) + 1;
    visits += actualVisits;
    live += data.byteLength;
    const stepPackBytes = packRecord?.uniqueBytes ?? 0;
    logicalPeakBytes = Math.max(logicalPeakBytes, live + step.scratchBytes + stepPackBytes);
    steps.push({
      id: step.id, kernel, slot: step.slot, occupiedBytes: live,
      scratchBytes: step.scratchBytes, visits: actualVisits, reused, durationMs,
      ...(stepPack ? { pack: stepPack } : {}),
    });
    for (const expired of step.release) {
      const value = values.get(expired);
      demand(value, "PLAN", `释放了不存在的图值 ${expired}`);
      live -= value.data.byteLength;
      values.delete(expired);
      const slot = slotsByValue.get(expired);
      if (slot !== undefined) {
        owners.delete(slot);
        slotsByValue.delete(expired);
      }
    }
  }

  const pack = packExecution && plan.packs ? packExecution.summarize(packStepStats) : undefined;
  // 运行期实际占用的唯一制品字节以执行器去重后的 key 集合为准。
  const packBytes = pack?.packBytes ?? 0;
  const requiredBytes = sourceBytes + slotBytes + scratchBytes + packBytes;
  demand(requiredBytes === plan.requiredBytes && requiredBytes <= plan.config.budgetBytes,
    "PLAN", "实际张量容量与获准预算不一致");
  demand(logicalPeakBytes === plan.logicalPeakBytes, "PLAN", "运行的逻辑峰值与计划不一致");
  if (pack) {
    demand(visits + pack.savedVisits === plan.estimatedVisits,
      "PLAN", "制品复用后的访问量与计划工作量无法对账");
  } else {
    demand(visits === plan.estimatedVisits, "PLAN", "运行统计与计划的工作量不一致");
  }
  const outputs = Object.fromEntries(Object.entries(plan.outputs).map(([name, id]) => {
    const tensor = values.get(id);
    demand(tensor, "PLAN", `输出 ${name} 的值未保留`);
    return [name, serialize(tensor)];
  }));
  return {
    outputs,
    stats: {
      requiredBytes, sourceBytes, slotBytes, scratchBytes, packBytes,
      logicalPeakBytes, retainedBytes: live, reusedWrites, visits, kernels,
      durationMs: performance.now() - started, steps,
      ...(pack ? { pack } : {}),
    },
  };
}
