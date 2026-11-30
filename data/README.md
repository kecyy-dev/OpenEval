# 运行期数据目录

- `eval.db` — 评测任务与报告的 SQLite 落盘位置，由 `OPE_EVALUATOR_SQLITE_PATH` /
  `OPE_SQLITE_PATH` 覆盖（默认 `data/eval.db`）。
- 上传的原始模型响应、中间产物等也放在这里。

除 `.gitkeep` 外，本目录内容不入版本库。