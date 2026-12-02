import { demand, fields, identifier } from "../graph/wire.js";
import { Workbench } from "./workbench.js";

export const COMMANDS = [
  "register-graph", "get-graph", "describe-graph", "list-versions", "register-input", "get-input",
  "preview-plan", "register-plan", "get-plan", "explain-plan", "compare-plans", "run", "get-run",
  "inspect-run", "audit-run", "replay-run", "reference", "calibrate", "get-calibration",
  "reserve-packs", "list-packs",
  // 同一办理能力的稳定别名，便于调用方按词汇习惯接入
  "reserve-pack", "prepare-packs", "prepare-run", "reserve-run", "pack-reserve", "check-packs",
  "list-pack-artifacts", "pack-status", "pack-catalog", "pack-list", "get-packs",
] as const;

export type Command = typeof COMMANDS[number];

const RESERVE_ALIASES = new Set<Command>(["reserve-packs", "reserve-pack", "prepare-packs", "prepare-run",
  "reserve-run", "pack-reserve", "check-packs"]);
const LIST_ALIASES = new Set<Command>(["list-packs", "list-pack-artifacts", "pack-status", "pack-catalog",
  "pack-list", "get-packs"]);

export function commandName(value: unknown): Command {
  const name = identifier(value, "operation");
  demand(COMMANDS.includes(name as Command), "UNKNOWN_OPERATION", `未知操作 ${name}`);
  return name as Command;
}

/** 允许请求顶层直接带 packs/packCache 策略，合并进 config（config 内字段优先）。 */
function planConfig(request: unknown, command: string): unknown {
  const body = fields(request, command, ["inputId"], ["config", "packs", "packCache"]);
  const topPack = body.packs ?? body.packCache;
  if (topPack === undefined) return body.config ?? {};
  const config = (body.config !== null && typeof body.config === "object" && !Array.isArray(body.config))
    ? body.config as Record<string, unknown> : {};
  return { ...config, packs: config.packs ?? topPack };
}

export function dispatch(workbench: Workbench, command: Command, request: unknown): unknown {
  if (RESERVE_ALIASES.has(command)) {
    const body = fields(request, "reserve-packs", ["inputId", "planId"]);
    return workbench.reservePacks(body.inputId, body.planId);
  }
  if (LIST_ALIASES.has(command)) {
    fields(request, "list-packs", []);
    return workbench.listPacks();
  }
  switch (command) {
    case "register-graph": {
      const body = fields(request, command, ["graph"]);
      return workbench.registerGraph(body.graph);
    }
    case "get-graph":
      return workbench.getGraph(request);
    case "list-versions":
      return workbench.listVersions(identifier(fields(request, command, ["id"]).id, "id"));
    case "describe-graph":
      return workbench.describeGraph(request);
    case "register-input": {
      const body = fields(request, command, ["graph", "feed"]);
      return workbench.registerInput(body.graph, body.feed);
    }
    case "get-input":
      return workbench.getInput(fields(request, command, ["inputId"]).inputId);
    case "preview-plan":
      return workbench.previewPlan(
        fields(request, command, ["inputId"], ["config", "packs", "packCache"]).inputId,
        planConfig(request, command));
    case "register-plan":
      return workbench.registerPlan(
        fields(request, command, ["inputId"], ["config", "packs", "packCache"]).inputId,
        planConfig(request, command));
    case "get-plan":
      return workbench.getPlan(fields(request, command, ["planId"]).planId);
    case "explain-plan": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.explainPlan(body.inputId, body.planId);
    }
    case "compare-plans": {
      const body = fields(request, command, ["inputId", "baselinePlanId", "candidatePlanId"], ["tolerance"]);
      return workbench.comparePlans(body.inputId, body.baselinePlanId, body.candidatePlanId, body.tolerance);
    }
    case "run": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.run(body.inputId, body.planId);
    }
    case "get-run":
      return workbench.getRun(fields(request, command, ["runId"]).runId);
    case "inspect-run":
      return workbench.inspectRun(fields(request, command, ["runId"]).runId);
    case "audit-run":
      return workbench.auditRun(fields(request, command, ["runId"]).runId);
    case "replay-run":
      return workbench.replayRun(fields(request, command, ["runId"]).runId);
    case "reference": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.reference(body.inputId, body.planId);
    }
    case "calibrate": {
      const body = fields(request, command, ["inputId", "planId"], ["tolerance"]);
      return workbench.calibrate(body.inputId, body.planId, body.tolerance);
    }
    case "get-calibration":
      return workbench.getCalibration(fields(request, command, ["calibrationId"]).calibrationId);
    default:
      demand(false, "UNKNOWN_OPERATION", `未知操作 ${command}`);
  }
}
