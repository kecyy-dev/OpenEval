export const jobKinds: Record<string, string> = {
  download: "下载",
  deploy: "模型部署",
  unload: "模型卸载",
  connect: "接口登记",
  evaluation: "评测",
  chat: "对话调试",
  report: "报告重算",
  data_mapping: "数据映射",
};
export const jobStatuses: Record<string, string> = {
  pending: "等待中",
  waiting: "等待前置任务",
  running: "运行中",
  disconnected: "执行器离线",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
  blocked: "前置任务失败",
};
export const isTerminal = (status: string) =>
  ["completed", "failed", "cancelled", "blocked"].includes(status);

export function jobStageLabel(stage: string): string {
  const labels: Record<string, string> = {
    done: "下载完成",
    ready: "模型已就绪",
    idle: "服务空闲",
    loading: "模型加载中",
    cancelling: "正在取消",
    unloading: "模型卸载中",
  };
  return jobStatuses[stage] || labels[stage] || stage;
}
