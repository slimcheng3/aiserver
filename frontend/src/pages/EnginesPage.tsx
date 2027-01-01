import { useEffect, useState } from "react";
import { api } from "../api";
import { protocolLabel } from "../format";
import { catalogHardwareLabel, catalogModelLabels, hardwareLabel, matchesMachine, modelLabels } from "../hardware";
import type { EnvironmentInfo, ModelDef, QuantType, RuntimeInfo } from "../types";

const QUANTS: QuantType[] = ["fp16", "bf16", "int8", "awq", "gptq", "fp8"];

const NOTE: Record<string, string> = {
  "local/sam3-engine:latest": "SAM 3 分割服务。权重是单个 checkpoint，构建时不打进镜像。",
  "local/sam3-ascend-engine:latest": "同一份 SAM 3 服务，跑在昇腾上。310P 和 910B 使用各自的 CANN 底包。",
  "local/genpose2-engine:latest": "GenPose2 位姿服务。构建时编译推理依赖，三个 pth 权重不进镜像。",
  "local/vllm-engine:latest": "Qwen 推理服务，OpenAI 兼容接口。权重是模型目录，不进镜像。",
  "local/flashrt-engine:latest": "π0.5 策略服务，WebSocket 长连接。构建时按本机芯片编译内核，权重不进镜像。",
  "local/pi05-ascend-310p-engine:latest": "π0.5 在昇腾 310P 上的策略服务，OpenPI WebSocket。首次加载会编译图，权重不进镜像。",
  "local/base-cuda128-torch:latest": "只有 CUDA、Python 和 PyTorch。英伟达机器上，自定义运行时默认从这张镜像开始。",
};

export function EnginesPage() {
  const [models, setModels] = useState<ModelDef[]>([]);
  const [runtimes, setRuntimes] = useState<RuntimeInfo[]>([]);
  const [env, setEnv] = useState<EnvironmentInfo | null>(null);
  const [building, setBuilding] = useState<Record<string, boolean>>({});
  const [jobs, setJobs] = useState<import("../types").BuildJob[]>([]);
  const [error, setError] = useState("");
  const [scope, setScope] = useState<"all" | "machine">("all");
  const [showBaseForm, setShowBaseForm] = useState(false);
  const [showRuntimeForm, setShowRuntimeForm] = useState(false);

  function reload() {
    return Promise.all([api.models(), api.runtimes(), api.environment(), api.builds("")]).then(
      ([modelList, runtimeList, environment, buildJobs]) => {
        setModels(modelList);
        setRuntimes(runtimeList);
        setEnv(environment);
        setJobs(buildJobs);
        const active: Record<string, boolean> = {};
        for (const job of buildJobs) {
          if (job.status === "running" || job.status === "queued") active[job.image] = true;
        }
        setBuilding(active);
      },
    );
  }

  useEffect(() => {
    reload().catch((reason: Error) => setError(reason.message));
  }, []);

  const pulling = jobs.find((job) => job.action === "pull" && (job.status === "running" || job.status === "queued")) ?? null;
  const visible = env ? runtimes.filter((runtime) => matchesMachine(runtime, env)) : [];
  const bases = visible.filter((runtime) => runtime.kind === "base");
  const builtins = visible.filter((runtime) => runtime.kind === "builtin");
  const users = visible.filter((runtime) => runtime.kind === "user");
  const readyCount = env ? visible.filter((runtime) => env.images[runtime.image]).length : 0;
  const tableRows = scope === "machine" ? visible : runtimes;

  useEffect(() => {
    if (pulling) setShowBaseForm(true);
  }, [pulling?.id]);

  return (
    <div className="page">
      <p className="page-kicker">先准备镜像</p>
      <h1 className="page-title">运行时</h1>
      <p className="page-lead">
        运行时是加载模型、对外提供推理服务的容器镜像。权重不打进镜像，到装配页再挂进去。先在总表里确认硬件和模型，再构建这台机器能用的运行时。
      </p>
      {error && <p className="error">{error}</p>}
      {env && (
        <div className="facts">
          <div className="fact">
            <span>Docker</span>
            <strong>{env.docker.ok ? "可用" : "不可用"}</strong>
            <span>{env.docker.detail}</span>
          </div>
          <div className="fact">
            <span>加速卡</span>
            <strong>{machineLabel(env)}</strong>
            <span>下面卡片只列出这台机器能用的运行时</span>
          </div>
          <div className="fact">
            <span>本机已有</span>
            <strong>
              {readyCount} / {visible.length}
            </strong>
            <span>已有的可以直接去装配，或下载到另一台机器</span>
          </div>
        </div>
      )}

      <section className="runtime-block">
        <div className="runtime-head">
          <div>
            <h2 className="section-title">全部运行时</h2>
            <p className="hint">总表列出目录里的全部运行时、硬件和模型。标了「本机可用」的，可以在这台机器上构建或下载。</p>
          </div>
          <div className="tabs">
            <button type="button" className={scope === "all" ? "tab on" : "tab"} onClick={() => setScope("all")}>
              全部
            </button>
            <button type="button" className={scope === "machine" ? "tab on" : "tab"} onClick={() => setScope("machine")}>
              本机可用
            </button>
          </div>
        </div>
        <RuntimeSummary
          runtimes={tableRows}
          models={models}
          env={env}
          building={building}
        />
      </section>

      <section className="runtime-block">
        <h2 className="section-title">本机可用</h2>
        <p className="hint">这些运行时匹配当前加速卡。镜像已经在本机时，普通构建会跳过；服务代码改过之后，用重新构建再打一次。</p>
        <div className="grid-models">
          {builtins.map((runtime) => (
            <RuntimeCard key={runtime.image} runtime={runtime} models={models} env={env} building={building} />
          ))}
        </div>
        {env && builtins.length === 0 && <p className="empty">这台机器上没有对应的内置运行时。</p>}
      </section>

      <section className="runtime-block">
        <h2 className="section-title">基础镜像</h2>
        <p className="hint">基础镜像提供 Python 和加速卡环境。自定义运行时从这里长出来。交付台不会改里面的 PyTorch 或 CANN。</p>
        <div className="grid-models">
          {bases.map((runtime) => (
            <RuntimeCard
              key={runtime.image}
              runtime={runtime}
              models={models}
              env={env}
              building={building}
              onChanged={() => reload().catch((reason: Error) => setError(reason.message))}
            />
          ))}
        </div>
      </section>

      <section className="runtime-block">
        <div className="runtime-head">
          <div>
            <h2 className="section-title">自定义运行时</h2>
            <p className="hint">目录里的加载方式不够用时，选一张基础镜像，上传自己的 serve.py。新镜像单独保存，内置运行时保持原样。</p>
          </div>
          <div className="toolbar">
            <button type="button" className="btn" onClick={() => setShowBaseForm((open) => !open)}>
              {showBaseForm ? "收起登记" : "登记基础镜像"}
            </button>
            <button type="button" className="btn primary" onClick={() => setShowRuntimeForm((open) => !open)}>
              {showRuntimeForm ? "收起新建" : "新建运行时"}
            </button>
          </div>
        </div>
        <div className="grid-models">
          {users.map((runtime) => (
            <RuntimeCard key={runtime.image} runtime={runtime} models={models} env={env} building={building} />
          ))}
        </div>
        {env && users.length === 0 && <p className="empty">还没有自定义运行时。需要额外的 Python 包时，再新建一份。</p>}
        {showBaseForm && (
          <NewBaseForm
            device={env?.device}
            pulling={pulling}
            onCreated={() => reload().catch((reason: Error) => setError(reason.message))}
          />
        )}
        {showRuntimeForm && (
          <NewRuntimeForm
            bases={bases}
            device={env?.device}
            deviceModel={env?.deviceModel}
            onCreated={() => reload().catch((reason: Error) => setError(reason.message))}
          />
        )}
      </section>
    </div>
  );
}

function RuntimeCard({
  runtime,
  models,
  env,
  building,
  onChanged,
}: {
  runtime: RuntimeInfo;
  models: ModelDef[];
  env: EnvironmentInfo | null;
  building: Record<string, boolean>;
  onChanged?: () => void;
}) {
  const ready = Boolean(env?.images[runtime.image]);
  const active = Boolean(building[runtime.image]);
  const [rebuilding, setRebuilding] = useState(false);
  const [cardError, setCardError] = useState("");
  const kindLabel = runtime.kind === "base" ? "基础镜像" : runtime.kind === "user" ? "自定义" : "内置";
  const registeredBase = runtime.kind === "base" && runtime.id.startsWith("base_");

  async function rebuild() {
    setRebuilding(true);
    setCardError("");
    try {
      await api.startBuild(runtime.image, true);
      location.hash = `#/build?image=${encodeURIComponent(runtime.image)}`;
    } catch (reason) {
      setCardError(reason instanceof Error ? reason.message : "重新构建没有开始");
      setRebuilding(false);
    }
  }

  async function removeBase() {
    if (!window.confirm(`取消登记「${runtime.name}」？本机上的镜像文件会留着。`)) return;
    setCardError("");
    try {
      await api.deleteBase(runtime.image);
      onChanged?.();
    } catch (reason) {
      setCardError(reason instanceof Error ? reason.message : "取消登记失败");
    }
  }

  return (
    <article className="model-card runtime-card" data-kind={runtime.kind} data-tone={toneFor(runtime, models)}>
      <div className="card-top">
        <span className="badge-row">
          <span className={`badge ${runtime.kind}`}>{kindLabel}</span>
          <span className={`badge ${runtime.hardware}`}>{hardwareLabel(runtime)}</span>
          {modelLabels(runtime).map((model) => (
            <span key={model} className="badge chip">
              {model}
            </span>
          ))}
        </span>
        <span className={`badge ${ready ? "ready" : active ? "starting" : "stopped"}`}>
          {ready ? "本机已有" : active ? "构建中" : "未构建"}
        </span>
      </div>
      <h2 className="card-name">{runtimeTitle(runtime, models)}</h2>
      <p className="mono">{runtime.image}</p>
      <p className="hint">{runtimeNote(runtime, env?.device)}</p>
      {runtime.models.length > 0 && (
        <p className="hint">
          可装配：
          {runtime.models.map((id, index) => (
            <span key={id}>
              {index > 0 ? "、" : ""}
              <a href={`#/new?model=${id}`}>{models.find((model) => model.id === id)?.displayName ?? id}</a>
            </span>
          ))}
          {runtime.weightQuants.length > 0 ? ` · ${runtime.weightQuants.join("、")}` : ""}
          {` · ${protocolLabel(runtime.protocol)} ${runtime.port}`}
        </p>
      )}
      {(runtime.kind !== "base" || ready || registeredBase) && (
        <div className="card-actions">
          {registeredBase && (
            <button type="button" className="btn" onClick={() => void removeBase()}>
              取消登记
            </button>
          )}
          {runtime.kind !== "base" &&
            (active ? (
              <a className="btn" href={`#/build?image=${encodeURIComponent(runtime.image)}`}>
                构建中
              </a>
            ) : ready ? (
              <button type="button" className="btn" disabled={rebuilding} onClick={() => void rebuild()}>
                {rebuilding ? "正在开始…" : "重新构建"}
              </button>
            ) : (
              <a className="btn primary" href={`#/build?image=${encodeURIComponent(runtime.image)}`}>
                构建
              </a>
            ))}
          {ready && runtime.kind !== "base" && runtime.models[0] && (
            <a className="btn primary" href={`#/new?model=${runtime.models[0]}`}>
              去装配
            </a>
          )}
          {ready && (
            <a className="btn tar-download" href={`/api/runtimes/tar?image=${encodeURIComponent(runtime.image)}`}>
              下载
            </a>
          )}
        </div>
      )}
      {cardError && <p className="error">{cardError}</p>}
    </article>
  );
}

function RuntimeSummary({
  runtimes,
  models,
  env,
  building,
}: {
  runtimes: RuntimeInfo[];
  models: ModelDef[];
  env: EnvironmentInfo | null;
  building: Record<string, boolean>;
}) {
  if (!env) return <p className="muted">正在读取…</p>;
  return (
    <div className="table-wrap runtime-summary">
      <table className="table">
        <thead>
          <tr>
            <th>运行时</th>
            <th>硬件</th>
            <th>型号</th>
            <th>模型</th>
            <th>本机</th>
            <th>状态</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          {runtimes.map((runtime) => {
            const ready = Boolean(env.images[runtime.image]);
            const active = Boolean(building[runtime.image]);
            const usable = matchesMachine(runtime, env);
            return (
              <tr key={runtime.image} className={usable ? undefined : "runtime-other"}>
                <td title={runtime.image}>{runtimeTitle(runtime, models)}</td>
                <td>{catalogHardwareLabel(runtime)}</td>
                <td>{catalogModelLabels(runtime).join(" | ")}</td>
                <td>{runtime.models.length ? runtime.models.map((id) => models.find((model) => model.id === id)?.displayName ?? id).join(" | ") : "—"}</td>
                <td>{usable ? "可用" : "其他机器"}</td>
                <td>{ready ? "本机已有" : active ? "构建中" : "未构建"}</td>
                <td className="runtime-ops">
                  <RuntimeOps runtime={runtime} usable={usable} ready={ready} active={active} />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {runtimes.length === 0 && <p className="empty">还没有运行时。</p>}
    </div>
  );
}

function RuntimeOps({
  runtime,
  usable,
  ready,
  active,
}: {
  runtime: RuntimeInfo;
  usable: boolean;
  ready: boolean;
  active: boolean;
}) {
  const [busy, setBusy] = useState(false);
  const buildHref = `#/build?image=${encodeURIComponent(runtime.image)}`;

  async function rebuild() {
    setBusy(true);
    try {
      await api.startBuild(runtime.image, true);
      location.hash = buildHref;
    } catch {
      setBusy(false);
    }
  }

  if (!usable) return <span className="muted">—</span>;
  const actions = [];
  if (runtime.kind !== "base") {
    if (active) actions.push(<a key="build" href={buildHref}>构建中</a>);
    else if (ready) {
      actions.push(
        <button key="rebuild" type="button" className="text-btn" disabled={busy} onClick={() => void rebuild()}>
          {busy ? "正在开始…" : "重新构建"}
        </button>,
      );
    } else actions.push(<a key="build" href={buildHref}>构建</a>);
  }
  if (ready && runtime.kind !== "base" && runtime.models[0]) {
    actions.push(
      <a key="pack" href={`#/new?model=${runtime.models[0]}`}>
        装配
      </a>,
    );
  }
  if (ready) {
    actions.push(
      <a key="tar" href={`/api/runtimes/tar?image=${encodeURIComponent(runtime.image)}`}>
        下载
      </a>,
    );
  }
  if (actions.length === 0) return <span className="muted">—</span>;
  return (
    <span className="runtime-ops-row">
      {actions.map((action, index) => (
        <span key={index}>
          {index > 0 ? " | " : ""}
          {action}
        </span>
      ))}
    </span>
  );
}

function runtimeTitle(runtime: RuntimeInfo, models: ModelDef[]): string {
  if (runtime.kind === "user") return runtime.name;
  if (runtime.kind === "base") {
    if (runtime.name && runtime.name !== runtime.image) return runtime.name;
    if (runtime.hardware === "ascend") return "CANN 基础镜像";
    if (runtime.image.includes("cuda") || runtime.image.includes("base-cuda")) return "CUDA 基础镜像";
    return "基础镜像";
  }
  const names = modelNames(runtime, models);
  if (runtime.image === "local/pi05-ascend-310p-engine:latest") return "Π0.5-torch-ascend";
  if (runtime.image.includes("ascend")) return `${names} 昇腾`;
  if (runtime.image.includes("flashrt")) return `${names} FlashRT`;
  if (runtime.image.includes("vllm")) return `${names} vLLM`;
  return names || runtime.image;
}

function runtimeNote(runtime: RuntimeInfo, device: EnvironmentInfo["device"] | undefined): string {
  if (NOTE[runtime.image]) return NOTE[runtime.image];
  if (runtime.kind === "base" && runtime.hardware === "ascend") {
    return device === "ascend"
      ? "昇腾 CANN 和 Python。这台机器上，自定义运行时默认从这张镜像开始。"
      : "昇腾 CANN 和 Python。昇腾机器上，自定义运行时默认从这张镜像开始。";
  }
  if (runtime.kind === "base") return runtime.note || "登记的基础镜像。本机没有时，登记过程会从仓库拉取。";
  if (runtime.baseImage) return `父镜像 ${runtime.baseImage}。服务代码随这份运行时保存，权重不进镜像。`;
  return "服务代码随这份运行时保存。权重不进镜像。";
}

function machineLabel(env: EnvironmentInfo): string {
  if (env.device === "cuda") return env.deviceModel ? `NVIDIA ${env.deviceModel}` : "NVIDIA";
  if (env.device === "ascend") return env.deviceModel ? `昇腾 ${env.deviceModel}` : "昇腾";
  return "未检测到加速卡";
}

function modelNames(runtime: RuntimeInfo, models: ModelDef[]): string {
  return runtime.models.map((id) => models.find((model) => model.id === id)?.displayName ?? id).join("、");
}

function baseCopy(device: EnvironmentInfo["device"] | undefined): { hint: string; name: string; image: string } {
  if (device === "cuda") {
    return {
      hint: "镜像名要带标签。本机已经有的会直接登记；没有的会按这个名字从仓库拉取。拉取可能较久，完成前请留在此页。",
      name: "例如 CUDA 12.4",
      image: "nvcr.io/nvidia/pytorch:24.08-py3",
    };
  }
  return {
    hint: "镜像名要带标签。本机已经有的会直接登记；没有的会按这个名字从仓库拉取。拉取可能较久，完成前请留在此页。",
    name: "例如基础镜像",
    image: "带标签的镜像名",
  };
}

function toneFor(runtime: RuntimeInfo, models: ModelDef[]): string {
  const model = models.find((item) => runtime.models.includes(item.id));
  return model?.tone ?? "ink";
}

function NewBaseForm({
  device,
  pulling,
  onCreated,
}: {
  device: EnvironmentInfo["device"] | undefined;
  pulling: import("../types").BuildJob | null;
  onCreated: () => void;
}) {
  const [name, setName] = useState("");
  const [image, setImage] = useState("");
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [saving, setSaving] = useState(false);

  async function waitForPull(job: import("../types").BuildJob, target: string) {
    let current = job;
    while (current.status === "running" || current.status === "queued") {
      setNotice(current.logs[current.logs.length - 1] ?? `正在从仓库拉取 ${target}`);
      await new Promise((resolve) => setTimeout(resolve, 1000));
      const listed = await api.builds(target);
      current = listed.find((item) => item.id === current.id) ?? current;
    }
    if (current.status === "failed") {
      const detail = [...current.logs].reverse().find((line) => line && line !== "拉取失败");
      throw new Error(detail ?? "拉取失败");
    }
  }

  useEffect(() => {
    if (!pulling) return;
    let stop = false;
    setSaving(true);
    setError("");
    waitForPull(pulling, pulling.image)
      .then(() => {
        if (stop) return;
        setNotice(`已登记 ${pulling.image}。新建运行时时可以选它作为父镜像。`);
        onCreated();
      })
      .catch((reason: Error) => {
        if (!stop) setError(reason.message);
      })
      .finally(() => {
        if (!stop) setSaving(false);
      });
    return () => {
      stop = true;
    };
  }, [pulling?.id]);

  async function submit() {
    setSaving(true);
    setError("");
    setNotice("");
    try {
      const created = await api.registerBase({ name, image, note });
      if (created.job && created.job.status !== "ready" && created.job.status !== "failed") {
        await waitForPull(created.job, image.trim());
      }
      if (created.job?.status === "failed") {
        throw new Error(created.job.logs[created.job.logs.length - 1] ?? "拉取失败");
      }
      setNotice("已登记。新建运行时时可以选它作为父镜像。");
      setName("");
      setImage("");
      setNote("");
      onCreated();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "登记失败");
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="section">
      <h2 className="section-title">登记基础镜像</h2>
      <p className="hint">{baseCopy(device).hint}</p>
      {error && <p className="error">{error}</p>}
      {notice && <p className="ok">{notice}</p>}
      <div className="form-grid">
        <div className="field">
          <label htmlFor="base-name">名称</label>
          <input id="base-name" className="input" value={name} onChange={(event) => setName(event.target.value)} placeholder={baseCopy(device).name} />
        </div>
        <div className="field">
          <label htmlFor="base-image">镜像名</label>
          <input
            id="base-image"
            className="input"
            value={image}
            onChange={(event) => setImage(event.target.value)}
            placeholder={baseCopy(device).image}
            spellCheck={false}
          />
        </div>
        <div className="field span-2">
          <label htmlFor="base-note">说明，可以不填</label>
          <input id="base-note" className="input" value={note} onChange={(event) => setNote(event.target.value)} />
        </div>
      </div>
      <div className="toolbar" style={{ marginTop: 12 }}>
        <button type="button" className="btn" disabled={saving} onClick={() => void submit()}>
          {saving ? "正在登记或拉取…" : "登记"}
        </button>
      </div>
    </section>
  );
}

function NewRuntimeForm({
  bases,
  device,
  deviceModel,
  onCreated,
}: {
  bases: RuntimeInfo[];
  device: EnvironmentInfo["device"] | undefined;
  deviceModel: string | undefined;
  onCreated: () => void;
}) {
  const [name, setName] = useState("");
  const [baseImage, setBaseImage] = useState("");
  const [modelsText, setModelsText] = useState("");
  const [hardwareModelsText, setHardwareModelsText] = useState(deviceModel ?? "");
  const [quants, setQuants] = useState<QuantType[]>(["fp16"]);
  const [serve, setServe] = useState<File | null>(null);
  const [requirements, setRequirements] = useState<File | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [saving, setSaving] = useState(false);
  const selectedBase = bases.some((item) => item.image === baseImage) ? baseImage : (bases[0]?.image ?? "");

  useEffect(() => {
    if (deviceModel) setHardwareModelsText((current) => current || deviceModel);
  }, [deviceModel]);

  function toggle(list: string[], value: string, on: boolean): string[] {
    return on ? [...list, value] : list.filter((item) => item !== value);
  }

  async function submit() {
    if (!serve) {
      setError("请上传 serve.py");
      return;
    }
    setSaving(true);
    setError("");
    setNotice("");
    try {
      const modelIds = modelsText
        .split(/[\n,，]/)
        .map((item) => item.trim())
        .filter(Boolean);
      if (modelIds.length === 0) {
        setError("请填写这份运行时可以加载的模型");
        setSaving(false);
        return;
      }
      const body = new FormData();
      body.set("name", name);
      body.set("models", modelIds.join(","));
      body.set("weightQuants", quants.join(","));
      body.set("baseImage", selectedBase);
      body.set("hardwareModels", hardwareModelsText);
      body.set("serve", serve);
      if (requirements) body.set("requirements", requirements);
      const created = await api.createRuntime(body);
      const parent = bases.find((item) => item.image === selectedBase);
      setNotice(
        parent?.codeRef
          ? `已保存 ${created.name}。构建时如果本机还没有 ${selectedBase}，会先构建这张基础镜像。`
          : `已保存 ${created.name}。构建时使用父镜像 ${selectedBase}。`,
      );
      setName("");
      setModelsText("");
      setHardwareModelsText(deviceModel ?? "");
      setServe(null);
      setRequirements(null);
      onCreated();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "保存失败");
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="section">
      <h2 className="section-title">从基础镜像新建</h2>
      <p className="hint">
        serve.py 需要实现 load、infer 和 main。不确定怎么写时，先下载参考样例。requirements.txt 里的包要钉死版本。硬件型号留空表示这一架构下都能用。权重不要打进镜像。
      </p>
      {error && <p className="error">{error}</p>}
      {notice && <p className="ok">{notice}</p>}
      <div className="form-grid">
        <div className="field">
          <label htmlFor="runtime-name">名称</label>
          <input id="runtime-name" className="input" value={name} onChange={(event) => setName(event.target.value)} />
        </div>
        <div className="field">
          <label htmlFor="runtime-base">基础镜像</label>
          <select id="runtime-base" className="select" value={selectedBase} onChange={(event) => setBaseImage(event.target.value)}>
            {bases.map((item) => (
              <option key={item.image} value={item.image}>
                {item.name === item.image ? item.image : `${item.name} · ${item.image}`}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <div className="label-line">
            <label htmlFor="runtime-serve">serve.py</label>
            <a className="text-link" href="/samples/serve.py" download="serve.py">
              下载参考样例
            </a>
          </div>
          <input id="runtime-serve" className="input" type="file" accept=".py,text/x-python" onChange={(event) => setServe(event.target.files?.[0] ?? null)} />
        </div>
        <div className="field span-2">
          <label htmlFor="runtime-req">requirements.txt，可以不传</label>
          <input id="runtime-req" className="input" type="file" accept=".txt,text/plain" onChange={(event) => setRequirements(event.target.files?.[0] ?? null)} />
        </div>
      </div>
      <div className="field" style={{ marginTop: 12 }}>
        <label htmlFor="runtime-models">这份运行时可以加载哪些模型</label>
        <textarea
          id="runtime-models"
          className="textarea"
          value={modelsText}
          onChange={(event) => setModelsText(event.target.value)}
          placeholder={"一行一个模型 id\nsam3\nyolo11"}
          spellCheck={false}
        />
      </div>
      <div className="field" style={{ marginTop: 12 }}>
        <label htmlFor="runtime-hardware-models">适用的硬件型号</label>
        <input
          id="runtime-hardware-models"
          className="input"
          value={hardwareModelsText}
          onChange={(event) => setHardwareModelsText(event.target.value)}
          placeholder={device === "ascend" ? "310P、910B" : "4090、5090"}
          spellCheck={false}
        />
      </div>
      <p className="hint">能直接读的权重精度</p>
      <div className="choice-row">
        {QUANTS.map((quant) => (
          <label key={quant} className={quants.includes(quant) ? "choice on" : "choice"}>
            <input
              type="checkbox"
              checked={quants.includes(quant)}
              onChange={(event) => setQuants(toggle(quants, quant, event.target.checked) as QuantType[])}
            />
            <span>{quant}</span>
          </label>
        ))}
      </div>
      <div className="toolbar" style={{ marginTop: 12 }}>
        <button type="button" className="btn primary" disabled={saving || bases.length === 0} onClick={() => void submit()}>
          {saving ? "正在保存…" : "保存运行时"}
        </button>
      </div>
    </section>
  );
}
