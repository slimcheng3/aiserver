import type { EnvironmentInfo, RuntimeInfo } from "./types";

export function matchesMachine(runtime: RuntimeInfo, env: EnvironmentInfo | null | undefined): boolean {
  if (!env) return false;
  if (env.device === "ascend" && runtime.hardware !== "ascend") return false;
  if (env.device === "cuda" && runtime.hardware !== "nvidia") return false;
  const wanted = runtime.hardwareModels ?? [];
  if (wanted.length === 0 || !env.deviceModel) return true;
  const current = env.deviceModel.toLowerCase();
  return wanted.some((item) => item.toLowerCase() === current);
}

export function hardwareLabel(runtime: RuntimeInfo): string {
  return runtime.hardware === "ascend" ? "昇腾" : "英伟达";
}

export function catalogHardwareLabel(runtime: RuntimeInfo): string {
  const catalog = runtime.catalogHardware ?? runtime.hardware;
  if (catalog === "auto") return "英伟达 | 昇腾";
  return catalog === "ascend" ? "昇腾" : "英伟达";
}

export function modelLabels(runtime: RuntimeInfo): string[] {
  return runtime.hardwareModels?.length ? runtime.hardwareModels : ["通用"];
}

export function catalogModelLabels(runtime: RuntimeInfo): string[] {
  const models = runtime.catalogHardwareModels ?? runtime.hardwareModels;
  return models?.length ? models : ["通用"];
}
