import axios from "axios";

const api = axios.create({ baseURL: "/api", timeout: 300000 });
api.interceptors.response.use(response=>response,error=>{
  if(error.response?.status===401&&error.response?.data?.detail==='请先登录')
    window.dispatchEvent(new Event('ope-auth-required'));
  return Promise.reject(error);
});

export interface Job {
  id: string; kind: string; name: string; status: string; progress: number; stage: string;
  error?: string; warning?: string; native_id?: string; created_at: string; updated_at: string;
  started_at?: string; finished_at?: string; parent_id?: string; depends_on: string[];
  payload: Record<string, any>; artifact?: Record<string, any>; cancel_requested: boolean;
  events: { time: string; status: string; message: string }[];
}
export interface Instance {
  key: string; id: string; endpoint: string; api_mode: string; role: string; status: string; source: string;
  source_id?: string; source_name?: string; origin_endpoint?: string; model_path?: string; valid?: boolean;
}
export type SourceApiType = 'openai' | 'openeval' | 'ollama';
export interface SourceModel {id: string; role: 'generation' | 'embedding';}
export interface ModelSource {
  api_key_masked: string;
  id: string; name: string; endpoint: string; api_type: SourceApiType; has_key: boolean;
  created_at: string; models: SourceModel[];
}
export interface SourceDraft {name: string; endpoint: string; api_type: SourceApiType; api_key: string;}
export const modelSourceApi = {
  revealKey: (id:string) => api.post<{api_key:string}>(`/model-sources/${id}/key`,{}),
  testModel: (sourceId:string, model:SourceModel) => api.post<{ok:boolean;message:string;preview?:string;elapsed_ms:number}>(`/model-sources/${sourceId}/test-model`, model),
  list: () => api.get<{sources: ModelSource[]}>('/model-sources'),
  test: (payload: SourceDraft) => api.post<{test_id: string; model_count: number; message: string}>('/model-sources/test', payload),
  register: (test_id: string) => api.post<ModelSource>('/model-sources', {test_id}),
  models: (sourceId: string) => api.get<{models: {id: string; owned_by: string}[]; configured: SourceModel[]}>(`/model-sources/${sourceId}/models`),
  configure: (sourceId: string, models: SourceModel[]) => api.post<ModelSource>(`/model-sources/${sourceId}/models`, {models}),
};
export const jobApi = {
  list: (params?: { kind?: string; status?: string; limit?: number; offset?: number }) => api.get<{ jobs: Job[]; total: number }>("/jobs", { params }),
  get: (id: string) => api.get<Job>(`/jobs/${id}`),
  submit: (kind: string, payload: object, name = "", depends_on: string[] = []) => api.post<Job>("/jobs", { kind, payload, name, depends_on }),
  cancel: (id: string) => api.post<Job>(`/jobs/${id}/cancel`),
  retry: (id: string) => api.post<Job>(`/jobs/${id}/retry`),
  instances: () => api.get<{ instances: Instance[]; runtime: ModelRuntimeState; warnings: string[] }>("/jobs/instances"),
  library: () => api.get<{ models: (ScannedModel & { size_bytes?: number; source?: string })[]; directory: string; warnings: string[] }>("/jobs/library"),
};
export function errorText(error: any): string {
  const detail = error?.response?.data?.detail;
  return typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : String(error);
}

export interface ScoreAggregation {
  method: "mean" | "first" | "weighted";
  weights?: Record<string, number>;
}

export interface Task {
  id: string; name: string; status: string; model_id: string; dataset_id: string;
  backend?: string; total: number;
  created_at: string; updated_at: string;
  /** 0~100，不是 0~1 —— 后端已换算，直接拼进 width:X% */
  progress: number;
  started_at?: string | null; finished_at?: string | null;
  prompt_template?: string; metrics?: string[]; score_aggregation?: ScoreAggregation;
  max_tokens?: number | null; temperature?: number | null; top_p?: number | null;
  enable_thinking?: boolean;
  label?:string;phase?:string;generated?:number;scored?:number;
  error?: string | null;
}

export interface EvalTaskList {
  tasks: Task[];
  summary: Partial<Record<string, number>>;
  total: number;
  active: string[];
  error?: string;
}

export interface TaskResult {
  task_id: string; idx: number; status: string;
  output?: string | null; score?: number | null; error?: string | null;
  finished_at?: string | null; scores?: Record<string, number> | null;
  input_snapshot?:Record<string,any>|null;input_hash?:string|null;generation?:Record<string,any>|null;
}

export interface TaskResults {
  results: TaskResult[];
  counts: Record<string, number>;
  total: number;
  error?: string;
}

export interface TaskEvent {
  id: number | null; task_id: string; kind: string;
  detail?: Record<string, unknown> | null; created_at: string;
}

export interface TaskDetail {
  task: Task;
  report: ReportMetrics | null;
  report_created_at?: string | null;
  result_counts: Record<string, number>;
  active: boolean;
  error?: string;
}

export interface DatasetInfo { id: string; sample_count: number; size_bytes: number }
export interface MappingFile { root: number; file: string; size_bytes: number; }
export interface MappingRule {
  source: string; target: string; transform: 'copy' | 'text' | 'json' | 'join'; separator?: string;
  kind?: 'field' | 'sequence' | 'constant' | 'affix'; prefix?: string; suffix?: string;
  start?: number; step?: number; width?: number; value?: unknown;
}
export interface MappingSource { root: number; file: string; record_path: string; }
export interface MappingPayload extends MappingSource { fingerprint: string; rules: MappingRule[]; dataset_id: string; output_format?: "json" | "jsonl"; }
export interface MappingAnalysis {
  count: number; fingerprint: string; containers: string[];
  fields: { path: string; present: number; missing: number; empty: number; types: string[] }[];
  samples: Record<string, unknown>[]; suggested_rules: MappingRule[]; error?: string;
}
export interface MappingPreview {
  total: number; valid: number; invalid: number; can_build: boolean;
  samples: Record<string, unknown>[]; errors: { row: number; message: string }[]; error?: string;
  evaluation_ready: boolean;
}
export interface RecordsPreview {
  total: number; offset: number; limit: number; records: Record<string, unknown>[];
  fields: string[]; containers: string[]; fingerprint: string; error?: string;
}
export const dataMappingApi = {
  files: (query = '') => api.get<{ roots: string[]; files: MappingFile[]; truncated: boolean; max_bytes: number; error?: string }>('/evaluators/data-mapping/files', { params: { query } }),
  analyze: (payload: MappingSource) => api.post<MappingAnalysis>('/evaluators/data-mapping/analyze', payload),
  preview: (payload: MappingPayload) => api.post<MappingPreview>('/evaluators/data-mapping/preview', payload),
  records: (payload: MappingSource & { offset?: number; limit?: number }) => api.post<RecordsPreview>('/evaluators/data-mapping/records', payload),
};
export interface DatasetList {
  datasets: DatasetInfo[]; dataset_dir: string; max_bytes?: number; error?: string;
  local_files?: MappingFile[];
}
export interface DatasetFieldCheck {
  total: number; field_count: number; consistent: boolean; affected_rows: number;
  partial_fields: number; isolated_fields: number; containers: string[]; fingerprint: string;
  row_examples_limit: number; error?: string;
  fields: {path:string; present:number; missing:number; nulls:number; empty:number;
    types:string[]; isolated:boolean; present_rows:number[]; missing_rows:number[]}[];
}
export const datasetFileApi = {
  openDirectory: () => api.post<{path:string;message:string}>('/evaluators/datasets/open-directory'),
  records: (payload:MappingSource & {offset?:number;limit?:number}) => api.post<RecordsPreview>('/evaluators/datasets/records',payload),
  upload: (file: File, filename: string, progress: (percent:number) => void) => api.post<{file:string;size_bytes:number}>(
    '/evaluators/datasets/upload', file, { params:{filename}, headers:{'Content-Type':'application/octet-stream'},
      onUploadProgress: event => progress(Math.round(event.loaded / (event.total || file.size || 1) * 100)) }),
  downloadUrl: (file:string) => `/api/evaluators/datasets/file?${new URLSearchParams({file})}`,
  check: (source:MappingSource) => api.post<DatasetFieldCheck>('/evaluators/datasets/check', source),
};
export interface MetricInfo { name: string; description: string; scope?: string }
export interface MetricList {
  metrics: MetricInfo[]; aggregation_methods: string[]; error?: string;
}
export interface PromptTemplate { id: string; template: string }
export interface PromptTemplateList {
  templates: PromptTemplate[]; allowed_fields: string[]; error?: string;
}

/** 指标分数分布。stderr 为 null 表示样本数不足 2，不编造数字。 */
export interface ScoreSummary { mean?: number; score?: number; stderr: number | null; n: number }

export interface ReportMetrics {
  performance?:Record<string,any>;
  complete?: boolean;
  n_total: number; n_scored: number; n_failed: number; n_skipped: number;
  final: ScoreSummary;
  per_metric: Record<string, ScoreSummary>;
  per_corpus_metric?: Record<string, {value:number;n:number}>;
  task_score?: {score:number;metrics:string[];components:Record<string,number>};
  aggregation: ScoreAggregation;
  metrics: string[];
}

export interface Report {
  task_id: string; task_name: string; metrics: Record<string, unknown>; created_at: string;
  error?: string;
}

export interface ReportList { reports: Report[]; error?: string }

export interface ModelInfo {
  id: string; object?: string; created?: number; owned_by?: string;
  loaded?: boolean; name?: string; provider?: string; endpoint?: string; status?: string;
}

export interface ServiceHealth {
  status?: string; ready?: boolean; loaded?: boolean; model?: string; model_name?: string;
  provider?: string; backend?: string; engine?: string; endpoint?: string;
  error?: string; [key: string]: unknown;
}

export interface ServiceInfo extends ServiceHealth { [key: string]: unknown; }

export interface ModelConfig {
  model_name?: string; model_path?: string; backend?: string; engine?: string;
  max_tokens?: number; temperature?: number; top_p?: number; enable_thinking?: boolean;
  supported_backends?: string[]; vllm_available?: boolean; [key: string]: unknown;
}

export interface ConfigParams extends Record<string, unknown> {
  max_tokens?: number; temperature?: number; top_p?: number; enable_thinking?: boolean;
}

export interface ReloadParams extends Record<string, unknown> {
  model_name?: string; model_path?: string; backend?: string; engine?: string;
  tensor_parallel_size?: number; gpu_memory_utilization?: number; max_model_len?: number;
  dtype?: string; data_parallel_size?: number; device_map?: string; torch_dtype?: string;
  load_in_8bit?: boolean; load_in_4bit?: boolean;
  lm_eval_dtype?: string; lm_eval_trust_remote_code?: boolean;
  lm_eval_use_fast_tokenizer?: boolean; lm_eval_add_bos_token?: boolean;
  lm_eval_max_model_len?: number;
}

export interface ConfigField {
  key: string; label: string; type: string; default?: unknown; min?: number; max?: number;
  step?: number; options?: { value: string; label: string }[]; description?: string;
}

export interface ScannedModel {
  name: string; path: string; valid?: boolean; model_type: string; architectures: string[];
  has_tokenizer: boolean; formats?: string[];
}
export interface DirEntry { name: string; path: string; is_dir: boolean; error?: string; }
export interface ModelDirInfo {
  directory: string; default: string; is_default: boolean; pinned: boolean;
  persisted: string | null; count: number; models: ScannedModel[];
  unreachable?: boolean; error?: string;
}
export type ScanDirInfo = ModelDirInfo;
export interface LoadProgress {
  stage: string; label: string; percent: number; message: string;
  started_at: number | null; updated_at: number | null; elapsed: number;
  cancelled: boolean; error: string | null; terminal: boolean;
}
export interface ModelRuntimeState {
  status: string; busy: boolean; ready: boolean; model: string; provider?: string;
  error?: string | null; active_requests?: number; progress: LoadProgress | null;
}

/** `POST /models/reload` 立即返回 202，进度经 `modelState()` 轮询。 */
export interface ReloadResponse {
  status: string; model?: string; backend?: string;
  progress?: LoadProgress; error?: string; detail?: string;
}

/** 加载进行中时 `status` 为 `cancelling`，表示"已请求停止加载"。 */
export interface UnloadResponse {
  status: string; model: string | null; detail?: string; error?: string;
}
export interface ChatMessage { reasoning_content?: string; reasoning?: string; completion_tokens?:number; characters?:number; role: "system" | "user" | "assistant"; content: string; elapsed?: number; total_tokens?: number; finish_reason?: string; }
export interface UsageInfo { prompt_tokens: number; completion_tokens: number; total_tokens: number; }
export interface ChatCompletion {
  id?: string; model?: string; choices?: { message?: ChatMessage; finish_reason?: string }[];
  usage?: UsageInfo; created?: number; [key: string]: unknown;
}
export interface ChatResult { status: string; result?: ChatCompletion; error?: string; }
export interface Report { task_id: string; task_name: string; metrics: Record<string, unknown>; created_at: string; }
export interface LogTail {
  lines: string[];
  total: number;
  scanned: number;
  truncated: boolean;
  file: string;
}

// ── 下载服务 ──

export type DownloadKind = "model" | "dataset";
export type DownloadStatus = "pending" | "running" | "done" | "failed" | "cancelled";
/** `env` 表示下载源被环境变量锁定，用户的选择不生效。 */
export type DownloadSource = "official" | "mirror" | "custom" | "env";

export interface SourceOption { value: DownloadSource; label: string; url: string; }
export interface DownloadSourceCheck {
  value: 'official' | 'mirror' | 'modelscope'; label: string; url: string; available: boolean;
  status: string; message: string; sha?: string; file_count?: number;
}

export interface DownloadConfig {
  token_masked: string;
  modelscope_token_masked: string;
  model_dir: string;
  model_dir_default: string;
  model_dir_is_default: boolean;
  model_dir_pinned: boolean;
  dataset_dir: string;
  dataset_dir_default: string;
  dataset_dir_is_default: boolean;
  dataset_dir_pinned: boolean;
  /** 用户填写的自定义地址；切到官方/镜像时仍保留 */
  endpoint: string;
  source: DownloadSource;
  source_label: string;
  source_url: string;
  source_display: string;
  source_locked: boolean;
  source_options: SourceOption[];
  has_token: boolean;
  has_modelscope_token?: boolean;
  mirror_fallback_enabled?: boolean;
  mirror_fallback_locked?: boolean;
  token: string;
  cache_dir: string;
  default_cache_dir: string;
  max_concurrent: number;
  max_repo_gb: number;
  error?: string;
}

export interface RemoteFile { path: string; size: number; }
export interface RemoteSearchResult {
  kind?: DownloadKind; sources?: string[];
  display_source?: 'official' | 'mirror' | 'modelscope';
  reference_sha?: string; aggregation?: 'single' | 'unconfirmed' | 'verified_files';
  id: string; downloads?: number; likes?: number; pipeline_tag?: string;
  author?: string; library_name?: string; last_modified?: string; tags?: string[];
}
export interface RemoteRepoInfo {
  repo_id: string; kind: DownloadKind; files: RemoteFile[]; file_count: number;
  listed_files: number; truncated: boolean; total_bytes: number;
  gated: boolean; private: boolean; sha?: string | null; downloads?: number | null;
  error?: string;
}

export interface DownloadTask {
  id: string; repo_id: string; kind: DownloadKind; target: string;
  allow_patterns: string[]; revision: string;
  status: DownloadStatus; stage: string; label: string;
  percent: number; message: string; error?: string | null;
  created_at: number; updated_at: number; elapsed: number; terminal: boolean;
  result?: { target: string; files: number; size_bytes: number; weights: number } | null;
}

export interface TaskSummary {
  total: number; active: number; running: number; pending: number;
  max_concurrent: number; max_pending: number;
}

export interface TaskList { summary: TaskSummary; tasks: DownloadTask[]; }

export interface LocalRepo {
  name: string; path: string; kind: DownloadKind; size_bytes: number;
  files: number; weights: number; has_tokenizer: boolean;
}

export interface LocalList { kind: DownloadKind; directory: string; count: number; repos: LocalRepo[]; }

export interface DownloadRequest {
  repo_id: string; kind: DownloadKind;
  allow_patterns?: string[] | string; revision?: string;
  selected_files?: string[];
  source?: 'official' | 'mirror' | 'modelscope';
  reference_source?: 'official' | 'mirror' | 'modelscope';
  reference_sha?: string; expected_sha?: string;
}

export const healthApi = () => api.get<ServiceHealth>("/health");

export interface CreateTaskPayload {
  name: string; model_id: string; dataset_id: string; backend?: string;
  prompt_template?: string; metrics?: string[];
  score_aggregation?: ScoreAggregation;
  max_tokens?: number | null; temperature?: number | null; top_p?: number | null;
  enable_thinking?: boolean;
}

export const taskApi = {
  list: (params?: { status?: string; limit?: number; offset?: number }) =>
    api.get<EvalTaskList>("/tasks", { params }),
  get: (id: string) => api.get<TaskDetail>(`/tasks/${id}`),
  create: (data: CreateTaskPayload) => api.post<Task & { error?: string }>("/tasks", data),
  run: (id: string) => api.post<{ queued: boolean; error?: string }>(`/tasks/${id}/run`),
  cancel: (id: string) => api.post<{ cancelled: boolean; error?: string }>(`/tasks/${id}/cancel`),
  remove: (id: string) => api.delete<{ deleted: string; error?: string }>(`/tasks/${id}`),
  results: (id: string, params?: { limit?: number; offset?: number }) =>
    api.get<TaskResults>(`/tasks/${id}/results`, { params }),
  events: (id: string) => api.get<{ events: TaskEvent[]; error?: string }>(`/tasks/${id}/events`),
  rebuildReport: (id: string) =>
    api.post<{ metrics: ReportMetrics; error?: string }>(`/tasks/${id}/report`),
};

export const modelApi = {
  openDirectory: () => api.post<{path:string;message:string}>('/models/open-directory'),
  list: () => api.get<ModelInfo[]>("/models"),
  check: (endpoint: string) => api.post("/models/check", { endpoint }),
  status: () => api.get<ServiceHealth>("/models/status"),
  ready: () => api.get<ServiceHealth>("/models/ready"),
  health: () => api.get<ServiceHealth>("/models/health"),
  info: () => api.get<ServiceInfo>("/models/info"),
  getConfig: () => api.get<ModelConfig>("/models/config"),
  updateConfig: (params: ConfigParams) => api.post<ModelConfig>("/models/config", params),
  getConfigSchema: () => api.get<{ fields: ConfigField[] }>("/models/config/schema"),
  scan: (directory: string) =>
    api.post<{ directory: string; count: number; models: ScannedModel[]; error?: string }>(
      "/models/scan", { directory },
    ),
  browse: (path?: string) => api.get<DirEntry[]>("/models/browse", { params: { path: path || "" } }),
  getScanDir: () => api.get<ModelDirInfo>("/models/scan-dir"),
  setScanDir: (directory: string) => api.post<ModelDirInfo>("/models/scan-dir", { directory }),
  modelState: () => api.get<ModelRuntimeState>("/models/model-state"),
  reload: (params?: ReloadParams) => api.post<ReloadResponse>("/models/reload", params || {}),
  unload: () => api.post<UnloadResponse>("/models/unload"),
  chatSubmit: (messages: ChatMessage[], params?: Record<string, unknown>) =>
    api.post<{ task_id: string }>("/models/chat/submit", { messages, ...params }),
  chatResult: (taskId: string) => api.get<ChatResult>(`/models/chat/result/${taskId}`),
  logs: (tail?: number, level?: string) => api.get<string>("/models/logs", { params: { tail, level } }),
  logsRaw: (tail?: number, level?: string) =>
    api.get<LogTail>("/models/logs/raw", { params: { tail, level } }),
};

export const evaluatorApi = {
  taskTypes: () => api.get<{ task_types: { id: string; label: string; metrics: string[]; description: string; prompt_template?: string; plugin?: boolean }[]; error?: string }>("/evaluators/task-types"),
  status: () => api.get("/evaluators/status"), info: () => api.get("/evaluators/info"),
  logs: (tail?: number, level?: string) => api.get<string>("/evaluators/logs", { params: { tail, level } }),
  datasets: () => api.get<DatasetList>("/evaluators/datasets"),
  metrics: () => api.get<MetricList>("/evaluators/metrics"),
  promptTemplates: () => api.get<PromptTemplateList>("/evaluators/prompt-templates"),
};

export const downloadApi = {
  revealToken:(provider:'hf'|'ms')=>api.post<{token:string;error?:string}>(`/downloads/credentials/${provider}`,{}),
  sources: (payload: DownloadRequest) => api.post<{sources: DownloadSourceCheck[]; checks: DownloadSourceCheck[]; error?: string}>("/downloads/sources", payload),
  search: (query: string, kind: string, signal?:AbortSignal) => api.get<{ results: RemoteSearchResult[]; warnings?:string[]; error?: string }>("/downloads/search", { params: { query, kind },signal,timeout:30000 }),
  health: () => api.get<{ status: string; active: number; error?: string }>("/downloads/health"),
  info: () => api.get<Record<string, unknown>>("/downloads/info"),
  getConfig: () => api.get<DownloadConfig>("/downloads/config"),
  updateConfig: (payload: Partial<DownloadConfig> & { clear_token?: boolean; modelscope_token?: string; clear_modelscope_token?: boolean }) =>
    api.post<{ updated: Record<string, unknown>; config: DownloadConfig; error?: string }>(
      "/downloads/config", payload,
    ),
  dirs: () => api.get<Record<string, unknown>>("/downloads/dirs"),
  local: (kind: DownloadKind) => api.get<LocalList>("/downloads/local", { params: { kind } }),
  inspect: (repoId: string, kind: DownloadKind, revision = '', source = 'auto') =>
    api.post<RemoteRepoInfo>("/downloads/inspect", { repo_id: repoId, kind, revision, source }),
  start: (payload: DownloadRequest) =>
    api.post<DownloadTask & { error?: string }>("/downloads", payload),
  tasks: () => api.get<TaskList & { error?: string }>("/downloads/tasks"),
  task: (taskId: string) => api.get<DownloadTask & { error?: string }>(`/downloads/tasks/${taskId}`),
  cancel: (taskId: string) => api.post<DownloadTask & { error?: string }>(`/downloads/tasks/${taskId}/cancel`),
  remove: (taskId: string) =>
    api.post<{ status: string; error?: string }>(`/downloads/tasks/${taskId}/remove`),
  clearFinished: () => api.post<{ removed: number }>("/downloads/tasks/clear"),
  logs: (tail?: number, level?: string) =>
    api.get<LogTail & { error?: string }>("/downloads/logs", { params: { tail, level } }),
};
export const reportApi = {
  list: () => api.get<ReportList>("/reports"),
  get: (taskId: string) => api.get<Report & { metrics: ReportMetrics }>(`/reports/${taskId}`),
};
export interface EvaluationRecord {id:string;name:string;description?:string;version:number;[key:string]:any;}
export interface EvaluationCatalog {
  metrics:EvaluationRecord[];classes:EvaluationRecord[];definitions:EvaluationRecord[];suites:EvaluationRecord[];
  builtin_metrics:MetricInfo[];datasets:DatasetInfo[];task_types:{id:string;label:string;metrics:string[]}[];instances:Instance[];errors:string[];
}
export interface EvaluationBatch {
  sample_selection?:{mode:string;value?:number};
  id:string;name:string;created_at:string;jobs:{id:string;model_key:string;model_label:string;definition_id:string}[];
  summaries?:{model:string;target:string;score:number|null;complete:boolean;components:{id:string;status:string;score:number|null;weight:number}[]}[];
}
export const evaluationPlanApi = {
  catalog:()=>api.get<EvaluationCatalog>('/evaluation-plans/catalog'),
  save:(category:string,payload:object)=>api.post<EvaluationRecord>(`/evaluation-plans/${category}`,payload),
  testMetric:(payload:object)=>api.post<{score:number}>('/evaluation-plans/metric-test',payload),
  preview:(payload:object)=>api.post<{count:number;preview_hash:string;rows:{name:string;model:string;definition_id:string;sample_count?:number;dataset_total?:number}[]}>('/evaluation-plans/batches/preview',payload),
  launch:(payload:object)=>api.post<EvaluationBatch>('/evaluation-plans/batches',payload),
  batches:()=>api.get<{batches:EvaluationBatch[]}>('/evaluation-plans/batches'),
  batch:(id:string)=>api.get<EvaluationBatch>(`/evaluation-plans/batches/${id}`),
};


export interface PublicKeyPolicy {
  name:string; enabled:boolean;
  quota_period_unit:'second'|'minute'|'hour'|'day'|'week'|'month'|'year'|'unlimited';
  quota_period_count:number; quota_mtokens:number|null; max_concurrency:number;
}
export interface PublicAPIKey extends PublicKeyPolicy {
  id:string; prefix:string; created_at:number; resets_at?:number|null;
  usage:{requests:number;prompt_tokens:number;output_tokens:number;reserved_tokens:number;total_tokens:number;active:number;failed:number};
}
export interface PublicAPIStatus {
  enabled:boolean; streaming_enabled:boolean; host:string; port:number; running:boolean; error:string;
  base_url:string; keys:PublicAPIKey[]; usage_timezone:string; supported_endpoints:string[];
}
export const publicAPI={
  status:()=>api.get<PublicAPIStatus>('/models/public-api'),
  configure:(config:{enabled:boolean;host:string;port:number;streaming_enabled:boolean})=>api.post<PublicAPIStatus>('/models/public-api',config),
  createKey:(policy:PublicKeyPolicy)=>api.post<{id:string;api_key:string}>('/models/public-api/keys',policy),
  updateKey:(id:string,policy:PublicKeyPolicy)=>api.post(`/models/public-api/keys/${id}`,policy),
};

export interface ServiceState {
  key:string; name:string; port:number; running:boolean; can_start:boolean;
  status:'running'|'stopped'|'starting'|'unhealthy'; message:string;
}
export const serviceApi={
  status:()=>api.get<{services:ServiceState[];all_running:boolean}>('/services',{timeout:6000}),
  start:(key:string)=>api.post<ServiceState>(`/services/${encodeURIComponent(key)}/start`,{},{timeout:10000}),
};
