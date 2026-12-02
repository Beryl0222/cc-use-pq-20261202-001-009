import assert from "node:assert/strict";
import test, { TestContext } from "node:test";
import { once } from "node:events";
import { AddressInfo } from "node:net";
import { writeFileSync, readdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { Workbench } from "../src/workbench/workbench.js";
import { workbenchServer } from "../src/workbench/http.js";
import { dispatch } from "../src/workbench/commands.js";
import { code, literal, temporary } from "./support.js";
import type { Graph } from "../src/graph/contract.js";
import type { TensorLiteral } from "../src/graph/tensor.js";

const BIG = 256 * 2 ** 20;

function w16(seed = 7): number[] {
  return Array.from({ length: 256 }, (_, i) => ((i * seed + 3) % 13) - 6);
}

/** 两个连续投影节点共用同一个常量右矩阵，正是字幕预览的复现形状。 */
function sharedGraph(weights: number[] = w16(), version = "v1"): Graph {
  return {
    schemaVersion: 1, id: "subtitle-proj", version,
    inputs: { features: { dtype: "f32", shape: [3, 16] } },
    constants: { weights: { dtype: "f32", shape: [16, 16], data: weights } },
    nodes: [
      { id: "project-a", op: "matmul", args: ["features", "weights"] },
      { id: "project-b", op: "matmul", args: ["project-a", "weights"] },
    ],
    outputs: { first: "project-a", second: "project-b" },
  };
}

const featuresFeed: TensorLiteral = {
  dtype: "f32", shape: [3, 16],
  data: Array.from({ length: 48 }, (_, i) => ((i * 3 + 1) % 9) - 4),
};

const packConfig = (overrides: Record<string, unknown> = {}) => ({
  kernels: "packed", buffers: "reuse", packs: "auto", budgetBytes: BIG, ...overrides,
});

function setup(t: TestContext, graph: Graph = sharedGraph()) {
  const path = temporary(t);
  const bench = new Workbench(path);
  bench.registerGraph(graph);
  const ref = { id: graph.id, version: graph.version };
  const input = bench.registerInput(ref, { features: featuresFeed });
  return { path, bench, ref, input };
}

test("连续投影节点与跨运行复用同一内容寻址打包，访问节省可对账且结果不变", t => {
  const { bench, ref, input } = setup(t);
  const preview = bench.previewPlan(input.id, packConfig());
  assert.equal(preview.pack?.enabled, true);
  assert.equal(preview.pack?.pendingKeys.length, 1);
  assert.equal(preview.pack?.committedKeys.length, 0);
  assert.equal(preview.value.packs?.steps.length, 2);
  assert.equal(preview.value.packBytes, 1024);
  const [a, b] = preview.value.packs!.steps;
  assert.equal(a.blocks[0]!.key, b.blocks[0]!.key);
  assert.equal(a.nominalVisits, 1024);

  const plan = bench.registerPlan(input.id, packConfig());
  assert.equal(plan.id, preview.id);
  const reservation = bench.reservePacks(input.id, plan.id);
  assert.equal(reservation.ready, true);
  assert.equal(reservation.pendingKeys.length, 1);
  assert.equal(reservation.requiredBytes, plan.value.requiredBytes);

  const run1 = bench.run(input.id, plan.id);
  const p1 = run1.value.stats.pack!;
  assert.equal(p1.prepared, 1);
  assert.equal(p1.reused, 1); // 第二个节点在同一次运行内共享刚准备的制品
  assert.equal(p1.repacked, 0);
  assert.equal(p1.packVisits, 256);
  assert.equal(p1.savedVisits, 256);
  assert.equal(run1.value.stats.visits, 2048 - 256);
  assert.equal(run1.value.stats.packBytes, 1024);
  assert.equal(run1.value.stats.steps[0]!.pack!.prepared, 1);
  assert.equal(run1.value.stats.steps[1]!.pack!.reused, 1);
  assert.deepEqual(bench.getRun(run1.id), run1.value);
  assert.equal(bench.auditRun(run1.id).verified, true);

  const run2 = bench.run(input.id, plan.id);
  const p2 = run2.value.stats.pack!;
  assert.equal(p2.prepared, 0);
  assert.equal(p2.reused, 2);
  assert.equal(p2.savedVisits, 512);
  assert.equal(p2.packVisits, 0);
  assert.equal(run2.value.stats.visits, 1536); // 只剩两个投影的计算访问
  assert.equal(bench.auditRun(run2.id).verified, true);

  // 与不使用制品的标量内核计划逐元素一致：累加与写回顺序未改变。
  const scalar = bench.registerPlan(input.id, { kernels: "scalar", buffers: "reuse" });
  const scalarRun = bench.run(input.id, scalar.id);
  assert.deepEqual(run2.value.outputs.first, scalarRun.value.outputs.first);
  assert.deepEqual(run2.value.outputs.second, scalarRun.value.outputs.second);

  // 计划对照同时跑两条路径并对账制品节省；校准路径也使用同一制品执行。
  const comparison = bench.comparePlans(input.id, scalar.id, plan.id, { absolute: 0, relative: 0 });
  assert.equal(comparison.matched, true);
  assert.equal(comparison.candidate.pack?.reused, 2);
  assert.equal(comparison.packDelta!.savedPackVisits, 512);
  assert.equal(comparison.delta.visits, 0); // 复用后打包访问归零，计算访问与标量路径相同
  const calibration = bench.calibrate(input.id, plan.id, { absolute: 0, relative: 0 });
  assert.equal(calibration.value.passed, true);
  assert.equal(calibration.value.candidateHash, calibration.value.referenceHash);

  // 下一份输入（同形状、不同特征值）沿用同一计划 id，仍命中常量制品且数值正确。
  const nextFeed: TensorLiteral = {
    dtype: "f32", shape: [3, 16], data: featuresFeed.data.map(value => value + 1),
  };
  const nextInput = bench.registerInput(ref, { features: nextFeed });
  const run3 = bench.run(nextInput.id, plan.id);
  assert.equal(run3.value.stats.pack?.reused, 2);
  assert.equal(run3.value.stats.pack?.prepared, 0);
  const scalarNext = bench.registerPlan(nextInput.id, { kernels: "scalar", buffers: "reuse" });
  const expectedNext = bench.run(nextInput.id, scalarNext.id);
  assert.deepEqual(run3.value.outputs.first, expectedNext.value.outputs.first);
  assert.deepEqual(run3.value.outputs.second, expectedNext.value.outputs.second);

  const catalog = bench.listPacks();
  assert.equal(catalog.packs.length, 1);
  assert.equal(catalog.capacity.artifactCount, 1);
  assert.equal(catalog.capacity.residentBytes, 1024);
  assert.equal(catalog.packs[0]!.resident, true);
});

test("跨进程重开后按原输入和计划复核，磁盘制品同样命中", t => {
  const { path, bench, input } = setup(t);
  const plan = bench.registerPlan(input.id, packConfig());
  const run1 = bench.run(input.id, plan.id);
  const run2 = bench.run(input.id, plan.id);
  assert.equal(bench.auditRun(run2.id).verified, true);

  const reopened = new Workbench(path);
  assert.deepEqual(reopened.getPlan(plan.id), plan.value);
  assert.equal(reopened.packStore.capacity().residentBytes, 0); // 新实例驻留缓存为空
  const explained = reopened.explainPlan(input.id, plan.id);
  assert.equal(explained.pack?.enabled, true);
  assert.equal(explained.pack?.committedKeys.length, 1);
  assert.ok(explained.pack?.capacity.residentBytes > 0); // 评估时把已承诺制品预热进驻留缓存
  const reserve = reopened.reservePacks(input.id, plan.id);
  assert.equal(reserve.committedKeys.length, 1);
  assert.ok(reserve.capacity.residentBytes > 0);

  const rerun = reopened.run(input.id, plan.id);
  assert.equal(rerun.value.stats.pack!.reused, 2);
  assert.equal(rerun.value.stats.pack!.prepared, 0);
  assert.equal(reopened.auditRun(rerun.id).verified, true);
  const replay = reopened.replayRun(run1.id);
  assert.equal(replay.matched, true);
  assert.equal(reopened.auditRun(run1.id).verified, true);
  assert.deepEqual(reopened.getRun(run1.id).outputs, run1.value.outputs);
});

test("同名常量换内容后使用新制品；旧版本运行仍按原输入计划复核", t => {
  const { path, bench, ref, input } = setup(t, sharedGraph(w16(7), "v1"));
  const planV1 = bench.registerPlan(input.id, packConfig());
  const runV1 = bench.run(input.id, planV1.id);
  const keyV1 = runV1.value.stats.pack!.keys[0]!;

  // 模型版本更新：名字仍是 weights、形状不变，内容已换。
  const changed = w16(7).map((value, i) => (i === 0 ? value + 5 : value));
  const graphV2 = sharedGraph(changed, "v2");
  bench.registerGraph(graphV2);
  const inputV2 = bench.registerInput({ id: ref.id, version: "v2" }, { features: featuresFeed });
  const planV2 = bench.registerPlan(inputV2.id, packConfig());
  assert.notEqual(planV2.id, planV1.id);
  const reserveV2 = bench.reservePacks(inputV2.id, planV2.id);
  assert.equal(reserveV2.pendingKeys.length, 1); // 新内容的 key 不存在
  const runV2 = bench.run(inputV2.id, planV2.id);
  const keyV2 = runV2.value.stats.pack!.keys[0]!;
  assert.notEqual(keyV2, keyV1);
  assert.equal(runV2.value.stats.pack!.prepared, 1);
  // 新内容确实参与计算：v2 输出与 v1 不同，且与同输入的标量内核计划逐元素一致。
  assert.notDeepEqual(runV2.value.outputs.first, runV1.value.outputs.first);
  const scalarV2 = bench.registerPlan(inputV2.id, { kernels: "scalar", buffers: "reuse" });
  const expectedV2 = bench.run(inputV2.id, scalarV2.id);
  assert.deepEqual(runV2.value.outputs.first, expectedV2.value.outputs.first);
  assert.deepEqual(runV2.value.outputs.second, expectedV2.value.outputs.second);

  // 制品库同时保留两个内容的制品，名字从来不是凭据。
  assert.equal(bench.listPacks().packs.length, 2);

  // 旧 v1 运行的归属、审计与重放不受 v2 影响。
  const historic = bench.inspectRun(runV1.id);
  assert.equal(historic.graph.graph.version, "v1");
  assert.equal(bench.auditRun(runV1.id).verified, true);
  assert.equal(bench.replayRun(runV1.id).matched, true);

  // 再办一次旧 v1 输入与计划：仍命中旧内容制品，输出与首次一致。
  const rerunV1 = bench.run(input.id, planV1.id);
  assert.equal(rerunV1.value.stats.pack!.reused, 2);
  assert.deepEqual(rerunV1.value.outputs, runV1.value.outputs);

  // 新实例中旧记录同样可复核。
  const reopened = new Workbench(path);
  assert.equal(reopened.auditRun(runV1.id).verified, true);
  assert.equal(reopened.replayRun(runV2.id).matched, true);
});

test("复用凭据由内容与布局决定：异名同内容共享，同形异内容分离", t => {
  const path = temporary(t);
  const bench = new Workbench(path);
  const same = w16(11);
  const graph: Graph = {
    schemaVersion: 1, id: "name-check", version: "v1",
    inputs: { x: { dtype: "f32", shape: [3, 16] } },
    constants: {
      weightA: { dtype: "f32", shape: [16, 16], data: same },
      weightB: { dtype: "f32", shape: [16, 16], data: [...same] },
      weightC: { dtype: "f32", shape: [16, 16], data: w16(12) },
    },
    nodes: [
      { id: "nA", op: "matmul", args: ["x", "weightA"] },
      { id: "nB", op: "matmul", args: ["nA", "weightB"] },
      { id: "nC", op: "matmul", args: ["x", "weightC"] },
    ],
    outputs: { a: "nA", b: "nB", c: "nC" },
  };
  bench.registerGraph(graph);
  const input = bench.registerInput({ id: graph.id, version: "v1" }, { x: featuresFeed });
  const plan = bench.registerPlan(input.id, packConfig());
  // weightA 与 weightB 内容完全相同 → 同一个 key；weightC 内容不同 → 另一个 key。
  assert.equal(plan.value.packs!.keys.length, 2);
  const keysByStep = plan.value.packs!.steps.map(step => step.blocks[0]!.key);
  assert.equal(keysByStep[0], keysByStep[1]);
  assert.notEqual(keysByStep[0], keysByStep[2]);
  const run = bench.run(input.id, plan.id);
  assert.equal(run.value.stats.pack!.prepared, 2);
  assert.equal(run.value.stats.pack!.reused, 1); // nB 复用 nA 的同内容块
  assert.equal(bench.listPacks().packs.length, 2);
  const scalar = bench.registerPlan(input.id, { kernels: "scalar" });
  const expected = bench.run(input.id, scalar.id);
  assert.deepEqual(run.value.outputs.a, expected.value.outputs.a);
  assert.deepEqual(run.value.outputs.b, expected.value.outputs.b);
  assert.deepEqual(run.value.outputs.c, expected.value.outputs.c);
});

test("同一常量经不同广播形状读取时，相同物理块共享、不同块分别处理", t => {
  const path = temporary(t);
  const bench = new Workbench(path);
  // w 带批轴 [2]，两个物理 4×8 块内容不同。
  const block0 = Array.from({ length: 32 }, (_, i) => (i % 5) - 2);
  const block1 = Array.from({ length: 32 }, (_, i) => ((i * 3 + 1) % 7) - 3);
  const block2 = Array.from({ length: 32 }, (_, i) => ((i * 5 + 2) % 6) - 3);
  const wData = [...block0, ...block1];
  const graph: Graph = {
    schemaVersion: 1, id: "broadcast-proj", version: "v1",
    inputs: {
      x2: { dtype: "f32", shape: [2, 5, 4] },
      x1: { dtype: "f32", shape: [1, 5, 4] },
      xs: { dtype: "f32", shape: [3, 5, 4] },
    },
    constants: {
      w: { dtype: "f32", shape: [2, 4, 8], data: wData },
      ws: { dtype: "f32", shape: [1, 4, 8], data: block2 },
    },
    nodes: [
      { id: "bat2", op: "matmul", args: ["x2", "w"] },   // 批 [2] 对 [2]：逐块映射
      { id: "bat1", op: "matmul", args: ["x1", "w"] },   // 批 [1] 广播到 [2]：读同样两块
      { id: "dup", op: "matmul", args: ["xs", "ws"] },   // 常量批维为 1：三个输出批共读一块
    ],
    outputs: { o2: "bat2", o1: "bat1", od: "dup" },
  };
  bench.registerGraph(graph);
  const feed = {
    x2: literal([2, 5, 4], Array.from({ length: 40 }, (_, i) => (i % 4) - 1)),
    x1: literal([1, 5, 4], Array.from({ length: 20 }, (_, i) => (i % 4) - 1)),
    xs: literal([3, 5, 4], Array.from({ length: 60 }, (_, i) => (i % 4) - 1)),
  };
  const input = bench.registerInput({ id: graph.id, version: "v1" }, feed);
  const plan = bench.registerPlan(input.id, packConfig());
  const [bat2, bat1, dup] = plan.value.packs!.steps;
  assert.equal(bat2.blocks.length, 2);
  assert.deepEqual(bat2.blocks.map(b => b.batches), [[0], [1]]);
  assert.equal(bat1.blocks.length, 2);
  assert.deepEqual(bat1.blocks.map(b => b.offset), bat2.blocks.map(b => b.offset));
  assert.equal(bat1.blocks[0]!.key, bat2.blocks[0]!.key);
  assert.equal(bat1.blocks[1]!.key, bat2.blocks[1]!.key);
  assert.notEqual(bat2.blocks[0]!.key, bat2.blocks[1]!.key);
  assert.equal(dup.blocks.length, 1);
  assert.deepEqual(dup.blocks[0]!.batches, [0, 1, 2]);
  assert.equal(dup.legacyPackVisits, 96); // 旧路径按 3 个输出批重复打包
  assert.equal(dup.packVisits, 32);      // 新路径只打包一个物理块
  assert.equal(plan.value.packs!.keys.length, 3); // w 两块 + ws 一块

  const run1 = bench.run(input.id, plan.id);
  const p = run1.value.stats.pack!;
  assert.equal(p.prepared, 3);
  assert.equal(p.reused, 2); // bat1 复用 bat2 准备的两块
  assert.equal(bench.auditRun(run1.id).verified, true);
  const run2 = bench.run(input.id, plan.id);
  assert.equal(run2.value.stats.pack!.reused, 5); // 3 个步骤共 5 个块使用
  assert.equal(run2.value.stats.pack!.savedVisits, 2 * 32 + 32 + 2 * 32);

  const scalar = bench.registerPlan(input.id, { kernels: "scalar", buffers: "reuse" });
  const expected = bench.run(input.id, scalar.id);
  for (const name of ["o2", "o1", "od"] as const) {
    assert.deepEqual(run2.value.outputs[name], expected.value.outputs[name], name);
  }
});

test("未登记为常量的右矩阵随输入变化，绝不继承别次运行的制品", t => {
  const path = temporary(t);
  const bench = new Workbench(path);
  const graph: Graph = {
    schemaVersion: 1, id: "input-right", version: "v1",
    inputs: {
      x: { dtype: "f32", shape: [3, 16] },
      b: { dtype: "f32", shape: [16, 16] },
    },
    constants: { w: { dtype: "f32", shape: [16, 16], data: w16(5) } },
    nodes: [
      { id: "from-input", op: "matmul", args: ["x", "b"] },
      { id: "from-constant", op: "matmul", args: ["x", "w"] },
      { id: "node-right", op: "transpose", args: ["w"], perm: [1, 0] },
      { id: "from-node", op: "matmul", args: ["x", "node-right"] },
    ],
    outputs: { oi: "from-input", oc: "from-constant", on: "from-node" },
  };
  bench.registerGraph(graph);
  const b1 = literal([16, 16], w16(21));
  const b2 = literal([16, 16], w16(22));
  const input1 = bench.registerInput({ id: graph.id, version: "v1" }, { x: featuresFeed, b: b1 });
  const input2 = bench.registerInput({ id: graph.id, version: "v1" }, { x: featuresFeed, b: b2 });
  const plan1 = bench.registerPlan(input1.id, packConfig());
  const plan2 = bench.registerPlan(input2.id, packConfig());
  assert.equal(plan1.id, plan2.id); // 同形状共享计划
  // 只有右参数是图常量的 from-constant 与（右为转置节点的 from-node 不合格）
  assert.deepEqual(plan1.value.packs!.steps.map(s => s.stepId), ["from-constant"]);
  const r1 = bench.run(input1.id, plan1.id);
  const r2 = bench.run(input2.id, plan2.id);
  assert.equal(r1.value.stats.pack!.prepared, 1);
  assert.equal(r2.value.stats.pack!.reused, 1); // 常量 w 的制品跨输入复用
  assert.notDeepEqual(r1.value.outputs.oi.data, r2.value.outputs.oi.data); // 输入右矩阵确实变化
  assert.deepEqual(r1.value.outputs.oi,
    bench.run(input1.id, bench.registerPlan(input1.id, { kernels: "scalar" }).id).value.outputs.oi);
  // 磁盘上只有常量 w 的一个制品，没有为输入 b 或节点产物写制品。
  const bins = readdirSync(join(path, "packs")).filter(name => name.endsWith(".bin"));
  assert.equal(bins.length, 1);
  assert.equal(r1.value.stats.steps[0]!.pack, undefined); // from-input 走旧暂存路径
  assert.equal(r1.value.stats.steps[3]!.pack, undefined); // from-node 同样
  assert.equal(bench.auditRun(r2.id).verified, true);
});

test("额度包含常驻制品字节：过紧预算登记前拒绝，登记后 reserve 说清承诺", t => {
  const path = temporary(t);
  const bench = new Workbench(path);
  const graph: Graph = {
    schemaVersion: 1, id: "budget-proj", version: "v1",
    inputs: { x: { dtype: "f32", shape: [3, 16] } },
    constants: { w: { dtype: "f32", shape: [16, 32], data: Array.from({ length: 512 }, (_, i) => (i % 5) - 2) } },
    nodes: [{ id: "proj", op: "matmul", args: ["x", "w"] }],
    outputs: { o: "proj" },
  };
  bench.registerGraph(graph);
  const input = bench.registerInput({ id: graph.id, version: "v1" }, {
    x: literal([3, 16], featuresFeed.data),
  });

  // 旧的逐列暂存只需 k*16*4 = 1024 字节；完整制品需 k*n*4 = 2048 字节。
  const legacy = bench.registerPlan(input.id, { kernels: "packed", buffers: "fresh", packs: "off", budgetBytes: 4000 });
  assert.equal(legacy.value.requiredBytes, 3648);
  bench.run(input.id, legacy.id);

  assert.throws(() => bench.registerPlan(input.id, packConfig({ buffers: "fresh", budgetBytes: 4000 })),
    (error: unknown) => code("BUDGET")(error) && (error as { details: { packBytes: number; requiredBytes: number } }).details.packBytes === 2048
      && (error as { details: { requiredBytes: number } }).details.requiredBytes === 4672);
  assert.deepEqual(readdirSync(join(path, "plans")), [legacy.id + ".json"]);

  const plan = bench.registerPlan(input.id, packConfig({ buffers: "fresh", budgetBytes: 4672 }));
  assert.equal(plan.value.requiredBytes, 4672);
  assert.equal(plan.pack?.committedKeys.length, 0);
  assert.equal(plan.pack?.pendingKeys.length, 1);
  const reservation = bench.reservePacks(input.id, plan.id);
  assert.deepEqual(reservation.totals, {
    keyCount: 1, committedCount: 0, pendingCount: 1,
    committedBytes: 0, pendingBytes: 2048,
    computeVisits: 3 * 32 * 16, nominalPackVisits: 512, legacyPackVisits: 512,
    estimatedVisits: 3 * 32 * 16 + 512, reuseSavedVisits: 0,
  });  const run = bench.run(input.id, plan.id);
  assert.equal(run.value.stats.pack!.prepared, 1);
  assert.equal(bench.auditRun(run.id).verified, true);

  // 办理时制品文件损坏：新实例开跑前的评估把它降为 pending，运行中安全重打包并如实记 repacked。
  const blob = join(path, "packs", run.value.stats.pack!.keys[0]! + ".bin");
  writeFileSync(blob, Buffer.alloc(10));
  const reopened = new Workbench(path);
  const before = reopened.reservePacks(input.id, plan.id);
  assert.equal(before.committedKeys.length, 0);
  assert.equal(before.pendingKeys.length, 1);
  const repaired = reopened.run(input.id, plan.id);
  assert.equal(repaired.value.stats.pack!.repacked, 1);
  assert.equal(repaired.value.stats.pack!.prepared, 0);
  assert.equal(bench.auditRun(repaired.id).verified, true);
  const scalar = reopened.registerPlan(input.id, { kernels: "scalar", buffers: "fresh" });
  assert.deepEqual(repaired.value.outputs.o, reopened.run(input.id, scalar.id).value.outputs.o);
});

test("缺失制品在开跑前可见，运行准备后再次办理全部承诺命中", t => {
  const { path, bench, input } = setup(t);
  const plan = bench.registerPlan(input.id, packConfig());
  const run = bench.run(input.id, plan.id);
  const key = run.value.stats.pack!.keys[0]!;
  rmSync(join(path, "packs", key + ".bin"), { force: true });
  rmSync(join(path, "packs", key + ".json"), { force: true });
  const reopened = new Workbench(path);
  const reservation = reopened.reservePacks(input.id, plan.id);
  assert.equal(reservation.committedKeys.length, 0);
  assert.equal(reservation.pendingKeys.length, 1);
  const rerun = reopened.run(input.id, plan.id);
  assert.equal(rerun.value.stats.pack!.prepared, 1);
  assert.equal(rerun.value.stats.pack!.repacked, 0);
  assert.equal(reopened.reservePacks(input.id, plan.id).committedKeys.length, 1);
});

test("required 策略要求登记时制品齐备，缺失即拒绝且不生成计划", t => {
  const { bench, input } = setup(t);
  assert.throws(() => bench.registerPlan(input.id, packConfig({ packs: "required" })), code("PACK_MISSING"));
  const plan = bench.registerPlan(input.id, packConfig());
  bench.run(input.id, plan.id);
  const required = bench.registerPlan(input.id, packConfig({ packs: "required" }));
  assert.equal(required.pack?.ready, true);
  const run = bench.run(input.id, required.id);
  assert.equal(run.value.stats.pack!.reused, 2);
});

test("配置词汇兼容 packs 策略别名，请求顶层字段与别名操作可达", t => {
  const { bench, input } = setup(t);
  for (const config of [
    { kernels: "packed", packs: "reuse" },
    { kernels: "packed", packReuse: true },
    { kernels: "packed", packCache: "on" },
  ]) {
    const candidate = bench.previewPlan(input.id, config);
    assert.equal(candidate.value.config.packs, "auto");
    assert.ok(candidate.value.packs);
  }
  const off = bench.previewPlan(input.id, { kernels: "packed" });
  assert.equal(off.value.config.packs, "off");
  assert.equal(off.value.packs, undefined);

  // 命令层接受请求顶层 packs 并合并进 config；别名操作映射到同一方法。
  const registered = dispatch(bench, "register-plan", {
    inputId: input.id, packs: "auto", config: { kernels: "packed", buffers: "reuse" },
  }) as ReturnType<Workbench["registerPlan"]>;
  assert.equal(registered.value.config.packs, "auto");
  assert.equal(registered.pack?.enabled, true);
  const catalogReply = dispatch(bench, "pack-status", {}) as ReturnType<Workbench["listPacks"]>;
  assert.equal(catalogReply.capacity.root?.endsWith(join("packs")) ?? false, true);
  const reserved = dispatch(bench, "reserve-pack", { inputId: input.id, planId: registered.id }) as
    ReturnType<Workbench["reservePacks"]>;
  assert.equal(reserved.enabled, true);
});

test("HTTP 办理面提供同样的承诺核对与跨运行复用证据", async t => {
  const path = temporary(t);
  const server = workbenchServer(path);
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve())));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  async function call(action: string, value: unknown, status = 200): Promise<any> {
    const reply = await fetch(`${base}/v1/${action}`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(value),
    });
    const body = await reply.json();
    assert.equal(reply.status, status, JSON.stringify(body));
    return body;
  }
  const graph = sharedGraph();
  await call("register-graph", { graph });
  const ref = { id: graph.id, version: graph.version };
  const input = await call("register-input", { graph: ref, feed: { features: featuresFeed } });
  const plan = await call("register-plan", { inputId: input.id, config: packConfig() });
  assert.equal(plan.pack.pendingKeys.length, 1);
  const reserve = await call("reserve-packs", { inputId: input.id, planId: plan.id });
  assert.equal(reserve.enabled, true);
  const run1 = await call("run", { inputId: input.id, planId: plan.id });
  assert.equal(run1.value.stats.pack.prepared, 1);
  const run2 = await call("run", { inputId: input.id, planId: plan.id });
  assert.equal(run2.value.stats.pack.reused, 2);
  assert.equal(run2.value.stats.pack.savedVisits, 512);
  const catalog = await call("list-packs", {});
  assert.equal(catalog.packs.length, 1);
  const audit = await call("audit-run", { runId: run2.id });
  assert.equal(audit.verified, true);
  // 别名操作指向同一能力。
  const status = await call("pack-status", {});
  assert.equal(status.capacity.artifactCount, 1);
  const badReserve = await fetch(`${base}/v1/reserve-packs`, {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ inputId: input.id, planId: "a".repeat(64) }),
  });
  assert.equal(badReserve.status, 404);
});
