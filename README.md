# Qgent

把论文从「一份 PDF」变成「一个可 SQL 查询、可语义检索、且每句话都能追到原文章节的数据库」。

上传 PDF，然后用自然语言提问。Agent 自己决定去查实验数据表、还是去检索作者的声明、还是去正文里找公式和实现细节，最后给出带原文出处的回答——**出处不是模型说的，是 Python 回查数据库验证过的**。

```
你 > Transformer (big) 在 newstest2014 EN-DE 上的 BLEU 是多少？

  [tool] execute_sql(SELECT DISTINCT exp_group_id, evidence_path FROM experiments)
  [tool] execute_sql(SELECT model_name, dataset, metric, value, is_ours, ... WHERE exp_group_id = '...')
  [tool] execute_sql(SELECT DISTINCT model_name, dataset, metric FROM experiments WHERE ...)
  [tool] execute_sql(...)

**Transformer (big) 在 newstest2014 EN-DE 上的 BLEU 为 28.4。**

| 模型 | 数据集 | 指标 | BLEU | 是否作者模型 |
|---|---|---|---|---|
| Transformer (big) | newstest2014 EN-DE | BLEU | **28.4** | ✅ 是 |

> [来源: Section: 5.4 Regularization, Block Index: 1]
```

---

## 它解决什么问题

| 痛点 | 现有工具做不到 | Qgent 的做法 |
|---|---|---|
| 最有价值的数值压在表格里，检索粒度太粗 | 全文检索只能匹配字符串，答不了「哪篇参数量最小」 | 把表格抽成 `experiments` 表，跨论文聚合退化成一条 SQL |
| LLM 直接读论文必然幻觉，而学术场景编错一个数字比查不到更糟 | chat-with-PDF 的回答没有结构化溯源 | `evidence_path` 由 Python 按论文结构生成，回答里的引用再被逐条回查 |
| 表格最难解析：跨行跨列、空单元格语义、LaTeX、单位方向符号 | 通用 RAG 对表格基本无能为力 | 每张表一次隔离的 LLM 调用 + 专门的空单元格规则报告 + Python 侧数值归约 |
| 横向对比是纯体力活 | 商业工具闭源、不可本地化 | `--multi` 模式下一次 JOIN 取同一指标，模型自己算差距 |

## 核心设计

**1. 双通道检索，而不是一把向量库**

数值问题走 SQL（精确、可聚合），主观问题走 `claims` 向量检索（按 `claim_type` 分类），细节问题走 `text_chunks` 向量检索（可按 `chunk_types` 收窄）。三种提问三条路径。

**2. 溯源可验证，不靠 prompt 承诺**

- `evidence_path` 形如 `Section: 5.4 Regularization, Block Index: 1`，由 Python 按 `content_tree` 的真实结构生成，**不采信模型回抄**
- `text_chunks.content` 始终是原文，**不是模型的回声**
- 回答里的每条 `Section: ..., Block Index: n` 被回查数据库真实存在的路径集合；能匹配的引用会被改写成存储时的 canonical 标题（徽章永远等于 `content_tree` 里的 `sec_title`），对不上的降级为纯文本并附「⚠️ 证据校验未通过」，不再渲染成可信的徽章
- 另一条完全独立于模型的路径：每次工具调用返回的 `evidence_path` 被 Python 收进本轮 ledger，作为 `sources` 随回答返回；前端在答案下方折叠展示「本次检索来源」。模型即使一条行内引用都没写，读者仍有可点击的真实来源
- 点击徽章会在左侧打开对应论文并翻到相关页：`content_tree` 没有页码，页码由浏览器端在 PDF.js 文本层里找——优先搜工具返回的原文片段，其次搜章节标题，并跳过重复所有标题的目录页

**3. 隔离由代码保证**

`paper_id` 由 SQL guard 按括号深度注入到每条语句的**每个作用域**（子查询和 CTE 各自被过滤在自己那层）。单篇模式连 `papers` 表都不给读，连接本身是只读的，还带 15 秒语句超时。模型即使「忘记」加条件也逃不出去。

**4. 公式块旁路**

公式从不经过模型：`content` 是逐字复制的原始 LaTeX，标签强制为 `formula_latex`。既省调用又零幻觉。

**5. 没有 LangChain，也没有 Agent 框架**

工具调用循环、函数 schema、ReAct 观察处理全是手写的。因为有三件事必须由 Python 保证、不能交给框架抽象掉：SQL 隔离注入、引用真实性校验、工具结果的确定性整形。

---

## 架构

```
┌──────────────────── 写侧（离线批处理）────────────────────┐
│                                                          │
│  PDF ──▶ parse_pdf.py ──▶ parsed/<stem>/content_tree.json │
│         (mineru-kit)              │                       │
│                                   ▼                       │
│                 extract_pipeline.py --scan --write-db     │
│                 1 次 metadata + 每表 1 次 + 每 5 块 1 次    │
│                 公式块 0 次调用                            │
│                                   │                       │
└───────────────────────────────────┼───────────────────────┘
                                    ▼
                      PostgreSQL 16 + pgvector
                   papers / experiments / claims / text_chunks
                                    ▲
┌───────────────────────────────────┼───────────────────────┐
│                    读侧（在线问答） │                       │
│                                   │                       │
│  web/ (React+TS) ─HTTP▶ qgent (FastAPI) ──▶ chat_agent.py │
│   Vite + Query      /api/chat/stream        ReAct loop    │
│   PDF.js + KaTeX       ChatSession           ├ execute_sql│
│                        tasks (Postgres)      ├ search_…  │
│                              ▲               └ search_…  │
│                              └── qgent.worker（领取任务） │
└───────────────────────────────────────────────────────────┘
```

两条链路**不共享代码路径**，唯一的耦合是数据库 schema。写侧不知道 Agent 存在，读侧不知道 MinerU 存在。

---

## 快速开始

### 前置条件

- **Python 3.12**（开发环境为 3.12.10）
- **Docker**（跑 PostgreSQL + pgvector）
- 两个模型的 API key：
  - **chat 模型**（默认 `glm-5.2`，走 OpenAI 兼容端点）
  - **embedding 模型**（默认 `qwen3.7-text-embedding-flash`，走 DashScope）

> chat 与 embedding 是**两个不同的服务**，所以要两套 key。默认配置下 chat 走 Compshare，而 Compshare 不提供 embedding 模型。

### 1. 安装依赖

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

版本已按开发环境 pin（Python 3.12.10）。装完确认 `mineru-kit` 可执行文件在不在——`parse_pdf.py` 依赖它：

```bash
ls .venv/Scripts/ | grep mineru-kit
```

> ⚠️ 用**基础安装**的 `mineru`，不要改成 `mineru[all]`。`[all]` 等于 `[full]` = `[torch]` + vllm/lmdeploy，会多拉数 GB 的本地推理栈；本项目在 `standard` tier 下解析走默认的 llama-cpp 后端，用不到 torch。

### 2. 配置 `.env`

```bash
cp .env.example .env
```

然后填写：

```ini
POSTGRES_USER=qgent
POSTGRES_PASSWORD=<自己设一个>
POSTGRES_DB=qgent_db

DATABASE_URL=postgresql://qgent:<同一个密码>@localhost:5432/qgent_db
PGPASSWORD=<同一个密码>

# chat 模型：/v1 前缀是必须的，裸主机名对 /chat/completions 返回 404
LLM_BASE_URL=https://cp.compshare.cn/v1
LLM_API_KEY=...

# embedding 模型（DashScope）
DASHSCOPE_API_KEY=sk-...
```

`.env` 会被所有脚本自动加载（放在仓库根目录，脚本启动时读取）。**已导出的真实环境变量优先级更高**，不会被 `.env` 里的旧值覆盖。

### 3. 起数据库

```bash
docker compose up -d
```

首次启动时 `init.sql` 会自动建表建索引（含 HNSW 向量索引）。数据落在 `./pgdata`。

> `init.sql` 里 `claim_type` 的 CHECK 已经包含 `plan`。只有**在 `plan` 加入之前就已经建好的库**才需要执行一次 `migrate_claims_plan.sql`。`extract_pipeline.py --write-db` 会在花任何 API 调用之前检查这个约束，没放宽就直接拒绝并告诉你该跑哪个脚本。

### 4. 构建前端并起 Web 界面

```bash
# 首次运行、或改过 web/ 之后
cd web
npm install
npm run build
cd ..

.venv/Scripts/python.exe main.py
```

`main.py` 在 `web/dist/index.html` 存在时托管构建产物；没有构建过就回退到仓库根目录的旧版 `index.html`。所以前端迁移可以随时回退：删掉 `web/dist` 即可。

开发前端时另开一个终端：

```bash
cd web
npm run dev          # http://127.0.0.1:5173，/api 代理到 8000
```

打开 <http://127.0.0.1:8000>，把 PDF 拖进左侧上传区。解析与抽取在后台跑（侧边栏有进度卡和日志），完成后自动出现在文献库里。

`main.py` 默认在进程内启动 worker（`EMBED_WORKER=1`），一条命令就能跑完整链路。生产上关掉它并单独跑 worker：

```bash
EMBED_WORKER=0 .venv/Scripts/python.exe main.py
.venv/Scripts/python.exe -m qgent.worker
```

### 5. 或者只用命令行

```bash
# 单篇精读（paper_id 见 Web 界面或 papers 表）
.venv/Scripts/python.exe chat_agent.py --paper-id 4

# 跨库检索与横向对比
.venv/Scripts/python.exe chat_agent.py --multi
```

> 以上是本地开发跑法。要长期运行、放服务器、配反向代理，看 [部署说明.md](部署说明.md)。

---

## 使用

### 问答 Agent（读侧）

```bash
python chat_agent.py --paper-id 4                  # 单篇精读，会话锁定在一篇论文
python chat_agent.py --multi                       # 跨库模式，可横向对比多篇
python chat_agent.py --paper-id 4 --top-k 5 --max-steps 8
python chat_agent.py --paper-id 4 --no-verify-evidence   # 关掉引用回查
python chat_agent.py --paper-id 4 --enable-thinking      # 默认关闭，见下方「已知坑」
```

会话内命令：`/help` `/clear` `/paper` `/exit`。

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--top-k` | 3 | 向量检索返回条数 |
| `--max-steps` | 8（多篇 12） | 每问的工具调用轮上限 |
| `--max-rows` | 100 | SQL 返回行上限 |
| `--history-rounds` | 5 | 保留的历史问答对 |
| `--no-verify-evidence` | 关 | 跳过回答后的引用回查 |

### 写侧流水线

```bash
# 阶段 1：PDF → content_tree.json（已存在的会 SKIP）
# MinerU 把同一行的多个数值并进一个单元格时（71.533.9170.093），
# 会用 PDF 文本层拆回 71.53 3.917 0.093；扫描件没有文本层则原样保留。
# 关闭：--no-pdf-text-layer
python parse_pdf.py --pdf-dir ./pdfs --out-dir ./parsed

# 只解析一篇。Web worker 固定带 --only <任务 stem>，所以一个入库任务
# 不会顺手解析别人排队的 PDF；手动批量解析仍可省略它。
python parse_pdf.py --pdf-dir ./pdfs --out-dir ./parsed --only 1706.03762v7

# 已有的树也可以事后补拆（默认只预览，加 --write 才改文件）
python pdf_text_layer.py --pdf pdfs/2012.09740v2.pdf \
    --tree parsed/2012.09740v2/content_tree.json

# 预览：不发 API、不连库、不写文件，只看会发出去什么
python extract_pipeline.py parsed/1706.03762v7/content_tree.json --dry-run

# 抽取 + 打印结果（不写库）
python extract_pipeline.py parsed/1706.03762v7/content_tree.json --print-rows 0

# 抽取并写库（单事务）
python extract_pipeline.py parsed/1706.03762v7/content_tree.json --write-db

# 大表（一格多指标）输出会超过默认 8,192 token；Web 上传/补全默认传
# 16384（EXTRACT_MAX_TOKENS 可覆盖），CLI 手动跑这类表也要加，否则可能
# 只读到一部分：
python extract_pipeline.py parsed/2012.09740v2/content_tree.json \
    --write-db --max-tokens 16384

# 批量：扫描 parsed/ 下所有论文，跳过库里已有的
python extract_pipeline.py --scan --write-db

# 断点续跑：按 evidence_path 跳过已入库/已落盘 journal 的表/块/公式，只补缺
python extract_pipeline.py --scan --write-db --resume

# 每次抽取的每张表/每批文本都会追加到 runs/<论文>/journal.jsonl（fsync 落盘）
# 崩溃后不重跑已完成的部分，直接从 journal 续：
python extract_pipeline.py parsed/<stem>/content_tree.json --write-db --resume

# 不再调 chat 模型，直接用 journal 里的结果入库（embedding 会重算）
python extract_pipeline.py parsed/<stem>/content_tree.json \
  --import-journal runs/<stem>/journal.jsonl

# journal 默认开启；换成别的目录或关掉：
python extract_pipeline.py <tree> --write-db --journal-dir ./my_runs
python extract_pipeline.py <tree> --write-db --no-journal

# 重新抽取：删掉同标题论文（级联删子行）后重导
python extract_pipeline.py parsed/1706.03762v7/content_tree.json --write-db --replace

# 零成本审计：不发任何 API 调用，只把「库里缺哪些单元」写进 papers.extraction_report
python extract_pipeline.py parsed/1706.03762v7/content_tree.json --audit-db
```

写库三种模式语义严格互斥：

| 模式 | 行为 | 用在什么时候 |
|---|---|---|
| 默认 | 同标题论文已存在 → 报错中止 | 防止意外重复导入 |
| `--replace` | 删除同标题论文后重导 | 重新抽取 |
| `--resume` | 复用已有 paper 行，按 `evidence_path` 只补缺 | 网络中断后接着跑 |

`--replace` 优先于 `--resume`。

常用调参：`--batch-size`（文本块/批，默认 5）、`--max-chars`（单表字符上限，默认 14000）、`--text-max-chars`（单块上限，默认 6000）、`--llm-sleep`（批间隔，默认 0.5 s）、`--stages paper experiments text`（只跑部分阶段）、`--no-embed`（跳过嵌入）。

### 完整性：partial、报告与修复

一次导入可以写完它抽到的每一行，同时漏掉几个单元——某张表的调用重试后仍然失败，某个文本批模型没答上来，某个块没拿到可用的标签。行是有效的，所以不会回滚；但论文**不能**因此声称完成，否则缺口对下游完全不可见。

`papers.status` 因此有三个取值：`done`（全部单元入库）、`partial`（有单元没进去，缺什么都记在 `papers.extraction_report`）、以及写库失败时根本不产生行。报告只记录出问题的单元，每个带 `evidence_path` 和原因：表用 `call_failed` / `rows_unusable` / `rows_lost` / `values_lost`，正文块用 `batch_failed` / `unanswered` / `unlabeled`，历史审计用 `not_in_db`。

判定"表是否算丢失"用的是流水线自己的 `check_table_rows`：它数表格自身印出多少数据行，并豁免理论表（复杂度、checklist 这类本来就没有可测量数值的表）。所以样例续写、摘要样例、NeurIPS checklist 这些表**不算**丢失——把它们算进去只会把真正的缺口淹掉。

行覆盖之外还有一层：一张表把多个指标并进一个单元格（`accuracy uniformity tolerance` + `79.75 3.86 0.04`）时，行级计数只能看到 4 行，看不到 120 个值；`table_rows` 会按标签单元格和每个结果格里的小数个数算出 `value_count`，记录数不够就记 `values_lost`。这正是文本层辅助要配合的检查。

**`--resume` 修两类缺口，各有各的判据。** 整块没进去的单元（表调用失败、批没答上来、没标签）靠"数据表里有没有这个 `evidence_path`"就能认出来，直接补齐；而**存了一半的表**（`rows_unusable` / `rows_lost` / `values_lost`）有行，任何基于路径的检查都会当它已完成——只有上一次的报告知道它缺行。所以 `--resume` 会读报告，把这些表**再读一遍，并先删掉它们的旧行再插新行**（同一个事务，不可能出现新旧并存）。这是报告唯一被修复路径读取的地方。

**每个单元最多读两次。** 每条缺口记录都带 `attempts`（第一次导入算第 1 次；审计不是模型读取，它的条目从 0 起算），读到第 2 次还没结果就不再重试——模型对某个单元没辙时每次都失败得一模一样，而每次重试都是一次付费调用。到顶的单元**留在报告里**（缺口依旧可见），只是不再被重抽，日志和 `notes.units_exhausted` 都会说明。要重来只能 `--replace` 整篇重抽。

**补全不必再读元数据。** 论文行已经存在，标题从库里查得到，所以 `--resume --stages experiments text` 是允许的（`--write-db` 对 paper 阶段的硬要求只在没有 `--resume` 时成立）。批量补 6 篇就省 6 次调用。Web 上的补全按钮走的就是这条路。

报告本身也是**继承式**的，不是每个 run 各写一份就完事：一次运行只对它看过的单元有发言权，对没看的（比如 `--stages paper text` 跳过了表格阶段；`--audit-db` 看不见有行的单元）会把旧报告的条目**继承下来**。否则一次没跑全的 resume 会把"这篇论文缺东西"记录悄悄抹成"完整"，而那正是这套机制存在的理由。

```bash
# 修复：补上缺的单元，并把上次存了一半的表重读一遍（不碰其它已入库的行）
python extract_pipeline.py parsed/1706.03762v7/content_tree.json --write-db --resume

# 只补缺、不重读元数据（省一次调用）
python extract_pipeline.py parsed/1706.03762v7/content_tree.json --write-db --resume \
    --stages experiments text

# 交叉验证：独立重算一遍缺失单元，再和报告对账（报告若漏报会打印 SILENT）
python check_completeness.py
```

Web 层读同一个状态：文献库里 `partial` 的论文带一个「缺 N 项 · 补全」徽章，**点它就后台重抽那些缺失单元**（`POST /api/repair/{id}`；没有缺口的论文返回 400，不会白花钱）；上传卡片在 partial 时标黄且不会自动消失。重复上传一篇已存在的论文不会触发重抽（去重按标题），卡片会说明它是 partial 以及怎么修。

---

## 数据模型

四张业务表 + 三张服务表 + `users`（`init.sql`，旧库由 `qgent/migrations` 增量补齐）。`papers/tasks/chat_messages` 都带 `user_id`，默认指向引导 owner（id=1）：

| 表 | 关键字段 |
|---|---|
| `users` | `email` / `password_hash`（PBKDF2）/ `storage_prefix`（owner 为空，新用户 `u<id>`）/ `is_active` |
| `papers` | `title` / `authors` / `abstract` / `domain` / `method_tags` / `content_tree` (JSONB，整篇解析结果) / **`status`**（done / partial）/ **`extraction_report`** (JSONB，上次抽取没能入库的单元) / `pdf_sha256`（上传去重） |
| `experiments` | `exp_group_id`(UUID，一张表一个) / `task` / `dataset` / `model_name` / `metric` / `value` / `hyperparams`(JSONB) / **`is_ours`** / `domain_specific` / `evidence_path` |
| `claims` | `claim_type`(contribution / limitation / assumption / position / plan) / `content` / `embedding` VECTOR(1024) / `evidence_path` |
| `text_chunks` | `sec_title` / `content` / `embedding` VECTOR(1024) / `chunk_types` TEXT[] / `evidence_path` |
| `tasks` | 持久队列：`id` / `kind`(ingest / repair) / `state`(queued / running / done / failed) / `stage` / `paper_id` / `log_tail` / `payload` |
| `chat_messages` | 会话历史：`thread_key`（`paper:<id>` 或 `multi`）/ `role` / `content` / `citations` |
| `qgent_state` | `data_version`：入库/补全后自增，跨进程让旧会话失效 |

**`evidence_path` 是整个系统的幂等键与溯源键**：格式固定为 `Section: <章节名>, Block Index: <该章节内第 n 个块>`，`Block Index` 统计该章节内**所有**块（含表和图），所以表阶段与文本阶段的口径一致。resume 去重、引用校验、双写一致性三处都用它。

**`is_ours`** 是实验表里最重要的字段：`true` 是作者自己提出的模型，`false` 是 baseline。问「这个对比公平吗」时模型靠它区分主角和配角。

`chunk_types` 词表在 `chunk_types_vocab.json` 里，**运行时会自增长**：模型遇到词表里没有的内容类型时，符合命名规范（英文小写下划线）的新词会被追加进去，下一批就能用上。当前 12 个标签 + 57 条别名（`code_link → source_code` 这类）。

---

## 项目结构

| 文件 | 行数 | 职责 |
|---|---|---|
| `chat_agent.py` | 2233 | **读侧 Agent**：SQL guard、三个工具、ReAct 循环、引用校验。框架无关 |
| `extract_pipeline.py` | 6730 | **写侧一体化抽取**：metadata + 表 + 文本 + 公式 → DB，含完整性报告与补全 |
| `main.py` | ~30 | 入口：`create_app()` + `uvicorn`；服务实现都在 `qgent/` |
| `qgent/` | — | 服务层：配置、连接池、日志/request_id、鉴权（单密码 / 多用户）、限流、指标、持久任务、worker、会话历史、用户管理、迁移、HTTP 路由 |
| `tests/` | — | pytest：鉴权 Cookie、限流、任务形状、上传校验、数据库故障降级 |
| `web/` | — | React 18 + TypeScript + Vite 前端：TanStack Query 管服务端状态，Zustand 管会话状态，PDF 虚拟滚动原样保留 |
| `index.html` | 2488 | 旧版单文件前端；`web/dist` 不存在时由 `main.py` 回退托管 |
| `build_content_tree.py` | 286 | MinerU Markdown → `content_tree.json`（正则逐行状态机） |
| `parse_pdf.py` | 330 | 调用 MinerU（`mineru-kit parse -p all`），并按需调用文本层辅助 |
| `pdf_text_layer.py` | 352 | 用 PDF 文本层把 MinerU 并进一个单元格的多个数值拆回去 |
| `table_rows.py` | 418 | 行/值台账：data 行身份、multi-metric 单元格的值计数 |
| `reclassify_rows.py` | 282 | L5 重分类：用台账重算已入库论文的表格缺口 |
| `test_pipeline_e2e.py` | 871 | 端到端回归测试（stub 掉 LLM，真数据库，14 个场景） |
| `test_sql_guard.py` | 453 | SQL guard 回归测试（20 个用例，不需要数据库、不发 API） |
| `test_pdf_text_layer.py` | 267 | 文本层拆分 + 值级完整性回归（真 PDF，不需要数据库） |
| `check_completeness.py` | 189 | 完整性对账：独立重算缺失单元，与 `extraction_report` 交叉验证（只读） |
| `init.sql` | — | schema + 索引 + 服务状态表（`tasks` / `chat_messages` / `qgent_state`） |
| `migrate_claims_plan.sql` | 30 | 放宽 `claim_type` 以接纳 `plan`（仅旧库需要） |
| `migrate_extraction_report.sql` | 25 | 给旧库加 `papers.extraction_report`（仅旧库需要） |
| `embed_claims.py` | 315 | 唯一能回填历史 `claims.embedding IS NULL` 行的工具 |
| `requirements.txt` | — | 运行时直接依赖 + 版本 pin（含服务层） |
| `requirements-dev.txt` / `requirements-ci.txt` | — | pytest / ruff；CI 版本不含 MinerU，避免几 GB 的推理栈 |
| `docker-compose.yml` / `Dockerfile` | — | PostgreSQL + API + worker；多阶段镜像（Node 构建前端 → Python 运行时） |

`embed_claims.py` 是第一代拆分式实现的**唯一遗存**——同代的 `extract_to_db.py` / `save_to_db.py` / `extract_text_chunks.py`（共 3187 行）已于 2026-11-05 删除，`ab_test_row_coverage.py`（一次性的 A/B 实验脚本）同时删除。

保留 `embed_claims.py` 的理由是它仍有独占能力：它是**唯一**能独立回填历史 `claims.embedding IS NULL` 行的工具。`extract_pipeline.py --resume` 对已入库的行是整行跳过，不会补 embedding，所以这个回填缺口不能靠主流水线补上。

---

## 前端（web/）

`web/` 是 React 18 + TypeScript + Vite 的单页应用，行为与旧版单文件前端一致：

- **服务端状态**（论文库、任务轮询、聊天请求）交给 TanStack Query；**客户端状态**（模式、当前论文、各线程消息、pending）放在 Zustand，并用 `sessionStorage` 持久化线程和当前论文——刷新不丢对话。
- **PDF 窗口化渲染原样保留**：每页先占位，只渲染视口附近的页，离屏释放 canvas。这部分是从 `index.html` 移植的，不是重写。
- **不依赖 CDN**：`pdfjs-dist` 打包进按需 chunk，cMap 和标准字体在构建时复制到 `dist/pdfjs/`；`PdfViewer` 与 Markdown/KaTeX 都是懒加载，首屏只加载 React/Query/侧边栏。
- **流式回答**：聊天走 `fetch` + `ReadableStream` 解析 `/api/chat/stream`（`EventSource` 不支持 POST body），工具调用以轨迹形式先于答案出现；文本按 token 追加，并且**边流边按 Markdown 渲染**——表格、公式、引用徽章在最终事件之前就会出现（未闭合的标记会短暂显示为原文，闭合后立即成形；delta 以 16ms 合并一次（约一个显示帧），避免逐 token 重新排版）。工具调用前的叙述会保留到下一段思考返回，`final` 到达后以权威结果替换草稿，并把所有叙述与工具调用折叠成一张默认收起的「思考过程」卡片。若首字节前就失败，回退到阻塞式 `/api/chat`。
- `main.py` 在 `web/dist/index.html` 存在时托管构建产物，否则回退到旧版 `index.html`。

---

## 服务层（qgent/）

`qgent/` 把原先在 `main.py` 里的进程内状态换成了可以重启、可以多进程的版本：

- **持久任务**：上传/补全写入 Postgres `tasks` 表；worker 用 `SELECT ... FOR UPDATE SKIP LOCKED` 领取。任务在重启后仍在，`uvicorn --workers N` 不再丢卡片。
- **跨进程会话**：对话历史写进 `chat_messages`，任意 API worker 都能重建；`qgent_state.data_version` 在入库/补全后自增，所有进程据此丢弃旧系统提示。
- **入库按用户串行**：ingest/repair 用 `qgent:user:<id>` advisory lock；同一用户一次只跑一个，不同用户可在多个 `qgent.worker` 进程上并行。`parse_pdf.py --only <stem>` 保证一次只碰自己的 PDF，不会重复解析。解析单篇约 6 GB 内存，32 GB 机器建议先跑 2 个 worker。
- **阶段并发槽**：`PARSE_CONCURRENCY`（默认 2）和 `EXTRACT_CONCURRENCY`（默认 2）用 Postgres advisory slot 限制全局同时解析/抽取的论文数量，worker 进程数再多也不会超过这个上限。抽取阶段受 API 限额约束，解析阶段受内存约束。
- **单篇内的调用并发**：`EXTRACT_CALL_CONCURRENCY`（默认 4）让同一篇论文的表调用和文本批次并发执行，答案仍按原顺序处理，行数与串行一致；全局 `LLM_REQUESTS_PER_MINUTE` 仍然逐调用限流。
- **抽取响应缓存**：`LLMClient.complete` 以 `model + system + user + max_tokens + thinking` 的 SHA-256 为键，把成功补全写到 `runs/llm_cache/`（Web worker 用每个用户自己的 `runs/u<id>/llm_cache`）。命中时零 API 调用、零 token、不占 RPM；`--replace`（目的就是重问模型）与 `--no-cache` 绕过缓存。缓存只存成功结果，空补全不落盘；prompt 或词表快照变了自然 miss，不会返回旧答案。
- **解析/抽取重叠**：`WORKER_TASK_CONCURRENCY`（默认 1，最大 4）允许一个 worker 进程同时跑多个任务。解析吃 CPU、抽取大部分时间在等模型，设成 2 就能让另一个用户的解析填上这段空闲；每用户 advisory lock 仍保证同一用户串行，`PARSE_CONCURRENCY`/`EXTRACT_CONCURRENCY` 仍是全局上限。默认 1 保持旧的严格串行语义。
- **流式问答**：`POST /api/chat/stream` 用 SSE 推送 `start`/`step`/`delta`/`tool`/`tool_result`/`final`/`error`。同步 Agent 跑在工作线程里，事件经 `queue.Queue` 交给 `StreamingResponse`；15 秒无事件时发 `: ping` 注释帧，配合 `X-Accel-Buffering: no` 防止代理积压。`final` 才是权威结果（含引用回查后的 citations 与工具返回的 `sources`），流式文本只是预览；前端解析事件流，若服务端不支持或代理缓冲导致失败，自动回退到阻塞式 `/api/chat`。工具调用前的叙述会在界面上保留到下一段思考出现，最终答案到达时连同工具轨迹折叠成一张「思考过程」卡片（默认收起）。
- **每用户配额**：`MAX_PAPERS_PER_USER`（默认 200 篇）/ `MAX_STORAGE_BYTES_PER_USER`（默认 2 GiB），上传时检查论文数和用户目录里的 PDF 总大小；设为 0 表示不限。
- **LLM 预算与台账**：`LLM_REQUESTS_PER_MINUTE` 是跨进程的全局 RPM 窗口（chat + 抽取共享）；每次成功调用把 prompt/completion/total tokens、按 `LLM_INPUT_COST_PER_MILLION` / `LLM_OUTPUT_COST_PER_MILLION` 估算的 cost 写进 `llm_calls`；`MAX_DAILY_TOKENS_PER_USER` 超限时聊天返回 429、抽取任务失败并带原因。`GET /api/usage` 返回当前用户今日 tokens/cost/calls/上限；`/metrics` 有 `qgent_llm_calls_total`、`qgent_llm_tokens_total`、`qgent_llm_cost_total`。
- **重试策略**：chat 与抽取都是指数退避 + jitter，并尊重 `Retry-After`（上限 30s）；`429/5xx` 才重试，`4xx` 立即失败。
- **读路径压测**：`python scripts/bench_api.py --url ... --requests 200 --concurrency 10`，输出 p50/p95/p99 和 RPS；不调用模型。
- **并发聊天压测**：`scripts/stub_llm.py` 提供固定模型响应，`scripts/load_chat.py` 并发打 `/api/chat`。stub + 独立 API 实例的实测（60 请求、8 并发、stub 延迟 20ms）：**0 错误、16.6 RPS、p50 441ms、p95 562ms、p99 778ms**。测试实例要把 `CHAT_RATE_LIMIT` 调高，否则默认 20/min 会在第 20 个请求后 429。
- **鉴权与限流**：默认单用户模式，设置 `APP_PASSWORD` 后 `/api/*` 需要签名 Cookie（`/api/login`）。`MULTI_TENANT=1` 时切换为邮箱+密码登录：`users` 表、签名 Cookie、`user_id` 行级隔离（论文/任务/会话/文件）。`/api/chat`、`/api/chat/stream`、`/api/upload`、`/api/repair`、`/api/login`、`/api/register` 按进程滑动窗口限流；设置 `RATE_LIMIT_BACKEND=postgres` 后改用 `rate_limits` 表计数，多 API worker 共享同一额度。
- **多租户**：`MULTI_TENANT=1` 后，`papers/tasks/chat_messages.user_id` 把数据按用户隔离；`guard_sql` 在多篇模式注入 `user_id`，目标表通过 `paper_id IN (SELECT id FROM papers WHERE user_id = …)` 收口。引导账号 `owner@local`，密码取 `ADMIN_PASSWORD`/`APP_PASSWORD`，都没有则启动时生成一次并打到日志。用户管理用 CLI：`python -m qgent.users add/list/set-password`。自助注册有两种入口：`REGISTRATION_INVITE_CODE` 是可用无限次的总码；更细粒度的邀请（一次性、绑定邮箱、带有效期）用 `python -m qgent.users invite add [--email x] [--uses N] [--days N]` 生成，`invite list` 查看用量。注册接口 `POST /api/register` 在同一事务里消耗邀请并创建用户，邮箱唯一冲突会回滚邀请次数；留空且没有可用邀请时只能由管理员开户。owner（id=1）继续使用仓库根下的旧文件目录，新用户使用 `pdfs/u<id>/`、`parsed/u<id>/`、`runs/u<id>/`。
- **上传校验**：大小上限、`%PDF-` magic bytes、SHA-256 去重；重复文件直接生成一条 `done` 任务，不再重抽。旧库升级后跑一次 `python -m qgent.backfill` 回填历史论文的哈希，否则第一次重复上传仍会解析一次。
- **可终止的入库**：卡片在 `queued` / `parsing` / `extracting` 阶段点叉号会弹确认；确认后杀掉 MinerU/抽取子进程树，删除本次上传的 PDF、`parsed/<stem>/`、`runs/<stem>/` 和任务行。抽取是最后一次性提交，杀在中途不会留下半篇论文；如果提交刚好赢了竞态，数据会保留、任务标 `done`（「取消来迟」）。已入库的论文不受影响；补全任务不可终止。
- **迁移与索引**：启动时按 `qgent/migrations/*.sql` 增量执行（`schema_migrations` 记录版本），补上 `paper_id`、`papers(created_at)`、`papers(lower(title))` 等索引。
- **可观测**：每个请求带 `X-Request-ID`，访问日志一行；`/healthz`、`/readyz`、`/metrics`（Prometheus）；[deploy/prometheus-alerts.yml](deploy/prometheus-alerts.yml) 提供 5xx/429 率、队列深度、日 token、日成本的告警规则，[deploy/prometheus.yml](deploy/prometheus.yml) 是 scrape 示例。
- **中间件取舍**：没有 Redis，也没有 Celery。任务队列用 Postgres 就能满足单机/少量 worker；需要跨机 pub/sub 或全局精确限流时再加。

`python main.py` 默认在进程内启动 worker（`EMBED_WORKER=1`），一条命令仍然能跑完整链路。生产上建议拆开：

```bash
EMBED_WORKER=0 uvicorn main:app --host 127.0.0.1 --port 8000 --workers 2
.venv/Scripts/python.exe -m qgent.worker
```

`/metrics` 默认公开，配 nginx 时限制来源。

---

## 测试

```bash
# SQL guard：不需要数据库，也不需要 key，20 个用例
.venv/Scripts/python.exe test_sql_guard.py

# 文本层拆分：不需要数据库，也不需要 key；ImageNet100 十个单元格 + 真树集成
.venv/Scripts/python.exe test_pdf_text_layer.py

# 端到端写库路径：需要 .env 里的 DATABASE_URL 指向一个可用的 PostgreSQL
.venv/Scripts/python.exe test_pipeline_e2e.py

# 完整性对账：只读，独立重算缺失单元并与 extraction_report 比对
.venv/Scripts/python.exe check_completeness.py

# 服务层：鉴权/限流/任务形状/上传校验；不需要数据库，不需要 key
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m ruff check qgent tests main.py

# 前端：类型检查、lint、单测、构建
cd web
npm run typecheck
npm run lint
npm test
npm run build

# 前端 e2e：需要 PostgreSQL；用本机 Chrome，不调用模型（聊天接口被 stub）
npm run test:e2e
```

这个测试**不需要 LLM key**：它把 `LLMClient` 和 `embed_all` 猴子补丁掉，返回固定形状的假响应和常量向量，所以零 API 调用、零费用，但会真的建一个 `pipeline_check` schema 并跑完整个写库路径。

覆盖 14 个场景：三种写库模式、`--resume` 系列（完整 no-op / 挖洞后精确恢复 / 与 `--replace` 的优先级）、`--scan` 批量、公式旁路不变量、块数守恒、标签归一与词表自增长、LaTeX 破坏 JSON 后的修复、`1.2K steps` 类脏值归约、Win/Lose/Tie 数值化、单表/单批失败隔离、全部失败时 exit 3 且零写入。

必须在**仓库根目录**运行（依赖相对路径的 `init.sql` / `content_tree.json`），并且数据库里要有名为 **`qgent` 的角色**——测试脚本会 `GRANT ALL ON SCHEMA pipeline_check TO qgent`，角色名是硬编码的。如果你的 `POSTGRES_USER` 不是 `qgent`，改一下 `test_pipeline_e2e.py:262` 或建一个同名角色。

> 注意：`chat_agent.py` 的 ReAct 循环、引用校验与相似度地板仍没有回归护栏。guard 有自己的 20 个用例（`test_sql_guard.py`），但它的测试自己就写着「这不等于网关绝对安全：场景三、四的漏洞当初也是全绿通过」；`tests/test_chat_stream.py` 覆盖的是 SSE 事件顺序与错误映射，用的是假 Session，并不执行真实 Agent。

前端另有 Vitest 单测（引用解析、任务阶段、Markdown/引用徽章渲染、SSE 事件流解析、PDF 页码定位）和 Playwright e2e（文献库、PDF 渲染、stub 聊天的表格/公式/引用、模式切换），命令见上。

后端 CI（`.github/workflows/backend.yml`）带一个 pgvector 服务，跑 ruff、`pytest`（含 `tests/test_tenant_api.py`：真实 Postgres 上验证登录、跨用户 404、scratch schema 清理）和 `test_sql_guard.py`。`test_pipeline_e2e.py` 需要仓库根目录的 `content_tree.json`，仍在本地跑。

---

## 设计取舍

**任务队列用 Postgres，不用 Redis/Celery。** `tasks` 表 + `FOR UPDATE SKIP LOCKED` 已经具备持久化、原子认领和崩溃重排；任务状态和论文数据在同一个事务域里，不需要维护两套一致性。代价是吞吐上限低于专用队列——当前规模是每天几十篇，离上限很远。触发迁移的信号：队列延迟持续到分钟级，或 worker 需要扩到十位数。

**每用户串行、全局有界并行。** 解析吃内存（单篇约 6 GB），抽取吃 API；同一用户的 ingest 用 advisory lock 串行，不同用户之间由 `PARSE_CONCURRENCY` / `EXTRACT_CONCURRENCY` 限制总并发。`WORKER_TASK_CONCURRENCY` 只决定一个 worker 进程内能同时跑几个任务（默认 1），不改变这两道上限，所以它只能填满空闲，不会把内存或 RPM 翻倍。

**多租户隔离分三层。** 数据库行（`user_id` + 每用户查询条件）、文件目录（`pdfs/u<id>/`）、模型写的 SQL（`guard_sql` 注入 `user_id` 和 `paper_id IN (...)` 兜底）。跨用户访问在 API 层直接 404，集成测试覆盖。

**同一篇论文不在用户之间共享。** 技术上可以复制或硬链接已解析结果省一次解析，但论文库是私人数据，默认不共享。

**LLM 限额放在 Postgres。** 全局 RPM 用 `llm_budget` 行锁，token 账本用 `llm_calls`；多进程共享，重启不丢。等 Redis 确实进入架构再考虑迁移。

**限流默认进程内，可切 Postgres。** 单进程部署零依赖；`RATE_LIMIT_BACKEND=postgres` 时用 `rate_limits` 表，多 API worker 共享同一额度。

**没有上 K8s / 微服务。** 单机 + Docker Compose 足够当前规模；拆服务会把“一次解析一个事务”变成分布式事务问题，收益为负。具体触发条件写在《规模化改造方案》里。

---

## 已知坑

**MinerU 必须用 `mineru-kit parse`，不能用 `mineru parse`。**

两个原因：`mineru parse` 的 `-p` 是**页码范围**而不是输入路径，不传 `-p all` 会静默只取前 10 页；而且它只输出 `![Image block]` 占位、**丢掉所有图**，只有 `mineru-kit` 会把图片内联成 base64。`parse_pdf.py` 已经封装好了这一点。

**`enable_thinking` 默认关闭是硬约束，不是偏好。** 混合推理模型在**非流式** tool call 下不开思考——读侧用的是非流式，所以打开就会失败。

**`LLM_BASE_URL` 的 `/v1` 前缀不能省。** 裸主机名对 `/chat/completions` 返回 404。

**相似度地板 `0.35` 是标定值。** 它是在实测分布的空隙里取的（真实命中落在 0.45–0.55，论文没写这个主题的问题最高约 0.33），所以它**绑定当前的嵌入模型**——换 embedding 模型必须重新标定，否则「未找到相关信息」要么失效、要么频繁误报。

**写侧的单次调用仍是 25–35 秒。** 一篇文章有 17–51 次 LLM 调用，串行时单篇约 11 分钟、20 篇约 3.8 小时，95% 是等待。现在表调用与文本批次会并发（`EXTRACT_CALL_CONCURRENCY` 默认 4），墙钟时间随调用批次下降，但单次调用的延迟和 `LLM_REQUESTS_PER_MINUTE` 的全局速率仍决定下限；把并发开大不会突破 RPM。

**并发上传会在全局锁上排队。** `parse_pdf.py` 扫描整个 `./pdfs` 目录，而 Web 上传不传具体文件；如果不串行，同一篇 PDF 会被两个 MinerU 实例各解析一遍，还互相 CPU 争用（实测单篇从 2 分 41 秒涨到 24–30 分钟）。现在 ingest/repair 用 Postgres advisory lock 串行化，第二个任务显示 `queued`，不会重复解析。

**`web/dist` 是静态构建产物，不会自动更新。** 改完 `web/src` 必须重新 `npm run build`，否则 `main.py` 仍然托管旧代码；`npm run dev` 的热更新只存在于 5173，不经过 FastAPI。

**开启 `APP_PASSWORD` 需要先构建 `web/dist`。** 旧版 `index.html` 没有登录页；没有前端构建产物时，API 会返回 401，而页面没有地方输入密码。

**多 worker 的 `/metrics` 是单进程的。** 每个 API worker 暴露自己的计数，worker 进程的指标不在 API 里。要聚合用 `prometheus_client` 的 multiprocess 模式，或按进程分别抓取。

**启用 `MULTI_TENANT=1` 前先设置 `ADMIN_PASSWORD`。** 首次启动会把 `owner@local` 的密码设成它；如果没设，会生成一个一次性密码打到日志。之后用 `python -m qgent.users set-password owner@local` 修改。`MULTI_TENANT=0` 时仍是原来的单用户/单密码模式。

---

## 延伸阅读

- [部署说明.md](部署说明.md) —— 长期运行、systemd / nginx 配置、备份与迁移、公网前的安全清单、故障排查
- [项目分析报告.md](项目分析报告.md) —— 完整的架构、Agent 链路、异常处理与成本性能分析，含实测数据、SQL guard 的五步拆解、10 项优化方向与 11 条技术债
- [规模化改造方案.md](规模化改造方案.md) —— 从单用户到多租户的分阶段方案：租户隔离、每用户串行 + 全局有界并行、公平调度、Redis/K8s 的触发条件
