# labels.json 字段说明

`plan_labels.py` 写出、Agent 可修订、`apply_labels.py` 与 `verify_labels.py` 读取。
顶层结构：

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | string | 固定 `g04-labels/1` |
| `case_id` | string | 来自 case.json |
| `language_version` | object | `required`（`zh`/`en`/`zh-en`/`undetermined`）、`evidence`（task.md 中的依据词）、`source` |
| `image` | object | 原图路径、宽高、模式转换说明 |
| `font_rules` | object | 规范化后的字体要求（`families`/`cjk_families`/`latin_families`/`size_*`/`color`/`bold`/`italic`） |
| `capability_scope` | object | `image_model.state` 等能力范围判断 |
| `terms_mode` | bool | 是否按词表整体转换 |
| `labels` | array | 标签条目，见下表 |
| `unresolved` | array | `status != planned` 的标签 id |
| `warnings` | array | 解析告警（例如「有两处引号但没有改动动词」） |
| `needs_agent_review` | bool | 脚本提醒 Agent 必须复核 |

## labels[] 条目

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | string | `L01`、`L02`… |
| `action` | string | `replace` 替换 / `delete` 删除 / `add` 新增 |
| `old_text` | string | 图中原文字（`add` 时为空） |
| `new_text` | string | 目标文字；多行用 `\n` 显式分隔；`delete` 时为空 |
| `language` | string | `zh` / `en` / `zh-en` / `undetermined` |
| `hint` | string | task.md 中的位置描述原文，供人工判断 |
| `source` | string | 抽取来源（`task.md#L12`、`terms.json`、`task.md#table`） |
| `locate` | object | 定位结果，见下 |
| `provenance` | object | 替换文本来源校验：`verified`、`source`、`unverified_lines` |
| `status` | string | `planned` 可执行 / `needs_manual` 需人工 / `skipped` |
| `render` | object | 排版参数，见下 |
| `notes` | string | 备注 |

## locate

| 字段 | 说明 |
|---|---|
| `method` | `task_bbox+template` / `task_bbox` / `task_point+template` / `ocr_exact` / `ocr_joined` / `template` / `agent_confirmed` / `needs_manual` / `not_needed` |
| `bbox` | `[x0, y0, x1, y1]`，像素，原图坐标系 |
| `confidence` | 0–1，模板匹配为 NCC 得分 |
| `candidates` | 候选列表（含 `score`/`size`/`bbox`/`font`/`level`/`refined`） |
| `matched_size_px` | 匹配到的字号，用作新文字的基准字号 |
| `score_margin` | 与次优候选的得分差 |
| `bbox_unverified` | true 表示任务给的区域内没匹配到旧文本，仍按给定区域处理 |
| `reason` | 未定位的原因 |

## render（一般留空，由脚本按规则决定）

| 字段 | 默认 | 说明 |
|---|---|---|
| `font_family` | 按 font_rules | 指定字体族名 |
| `font_size_px` | 匹配到的旧字号 | 指定基准字号（像素） |
| `color` | 旧文字实测颜色 | `[r, g, b]` |
| `align` | `center` | 多行对齐：`left`/`center`/`right` |
| `anchor` | `center` | 相对旧包围盒的锚点：`center`/`left`/`right` |
| `max_width` | 旧包围盒宽度 × 阶梯系数 | 允许的最大行宽 |
| `bold` / `italic` | 按 font_rules | 布尔 |
| `rotation` | 0 | 逆时针角度 |
| `line_spacing` | 1.25 | 行距倍数 |
| `math` | 自动 | true 时用 matplotlib mathtext 渲染 |
| `box` | — | `action=add` 时必须给出放置框 |

## Agent 可以改什么

- `old_text` / `new_text`：只能改成 task.md 或 terms.json 里的原文；多行用 `\n`。
- `locate.bbox` / `locate.method` / `status`：确认位置后填写。
- `render.*`：task.md 明确要求时填写。
- 追加漏掉的条目、删除脚本误抽的条目。

## Agent 不可以做的

- 把 `new_text` 改成自己翻译的内容；
- 删掉限定语、缩写、截断；
- 把 `needs_manual` 改成 `planned` 却不给 `locate.bbox`；
- 把语言版本改成与 task.md 要求不符的版本。
