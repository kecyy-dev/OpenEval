/** 评测任务状态的共享映射与格式化。
 *
 * 之前 `Tasks.vue` / `TaskDetail.vue` 各自硬编码一份状态映射，加状态时容易漏改。
 * 后端的枚举定义在 `evaluator/models.py` 的 ``TaskStatus``。
 */

import type { ReportMetrics } from "../api";

export function isCompleteReport(report: ReportMetrics | null | undefined): boolean {
  return !!report && report.complete !== false && report.n_scored === report.n_total
    && report.n_total > 0 && !report.n_failed && !report.n_skipped;
}

export type TaskStatus = "pending" | "running" | "completed" | "failed" | "cancelled";

export const TASK_STATUSES: TaskStatus[] = [
  "pending",
  "running",
  "completed",
  "failed",
  "cancelled",
];

const STATUS_LABELS: Record<string, string> = {
  pending: "等待中",
  running: "运行中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

export function statusLabel(status: string): string {
  return STATUS_LABELS[status] ?? status;
}

/** 需要轮询进度：只有 running 会自己往前走。 */
export function isPolling(status: string): boolean {
  return status === "running" || status === "pending";
}

/** 可取消：还没进入终态。 */
export function canCancel(status: string): boolean {
  return status === "pending" || status === "running";
}

/** 可运行/续评：completed 之外都允许（failed、cancelled 会跳过已完成的样本）。 */
export function canRun(status: string): boolean {
  return status !== "completed";
}

/** 只有不再运行/排队的任务才能删，否则后端返回 409。 */
export function canDelete(status: string, active: boolean): boolean {
  return !active && !isPolling(status);
}

/** 分数格式化。``null`` 表示样本数不足，不编造数字。 */
export function formatScore(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined) return "—";
  return value.toFixed(digits);
}

export function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

export function formatTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("zh-CN");
}
