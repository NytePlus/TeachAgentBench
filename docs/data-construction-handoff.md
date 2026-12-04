# 数据构造模块交接

交接日期：2026-12-04。目标仓库：`NytePlus/TeachAgentBench`，分支：`codex/data-construction`，PR 目标分支：`main`。

## 交付边界

本变更独立提供 DeepSeek 学生错误作答生成模块，不修改 `tau2` 包名、不变更 benchmark runner/evaluator，不包含试卷导入器、Canvas seed 改动、数据集或 Canvas 子模块新提交。历史生成数据仍在本机 `data/simulations/`，不随 PR 上传。

| 文件 | 职责 |
| --- | --- |
| `src/tau2/data_construction/config/student_abilities.json` | A1–A12 能力定义、中文/英文名称、描述、行为参考和用户提供的文献标签 |
| `abilities.py` | JSON 读取器，校验 12 个能力 ID、布尔配置及未知能力 |
| `models.py` | 请求、题目等模型；`StudentAnswer` 是早期结构化输出模型，当前生成路径不使用它 |
| `questions.py` | 本地 mock LMS 题库、Canvas Classic Quizzes 读取；过滤显式答案字段和明显缺图/答案污染 |
| `generator.py` | DeepSeek 客户端、知识点出题、学生作答生成及原始请求/响应记录 |
| `transcripts.py` | JSON 保存与同名 TXT 完整对话导出 |
| `scripts/generate_student_answer.py` | 命令行入口 |
| `tests/test_data_construction.py` | 无 API 费用的 mock 测试 |

## 输入契约

`knowledge_point` 与 `question_id` 必须且只能提供一个。`knowledge_known` 和 `abilities` 中的值必须为 JSON 布尔值，不接受字符串。`abilities` 至少一项，键为 A1–A12；未给定的能力不自动视为具备。能力目录可通过 `--abilities` 指定替代 JSON。

题目 ID 示例（ID 来自本机已导入试卷，干净克隆的数据集不一定包含）：

```json
{
  "question_id": "quiz_exam_2527fc3731805660_q005",
  "knowledge_known": true,
  "abilities": {"A7": false},
  "language": "zh"
}
```

知识点示例（不依赖本地题库）：

```json
{
  "knowledge_point": "离散数学中的等价关系与集合划分计数",
  "knowledge_known": true,
  "abilities": {"A7": false},
  "language": "zh"
}
```

知识点模式先调用 DeepSeek 生成题目，再独立调用一次生成学生作答，来源记录为 `generated_from_knowledge_point`，不是从 Canvas 抽题。题目 ID 模式只调用一次作答 API。

实际 Canvas 模式还需在请求中填入字符串 `course_id`、`quiz_id`，并提供 `--canvas-url` 和环境变量 `CANVAS_API_TOKEN`。读取的是 Classic Quizzes REST API，不支持 New Quizzes。

## 当前生效提示词与参数

系统提示词如下，能力标题与内容动态取自配置，只包含 `false` 的能力。多个缺陷以顿号连接。

```text
你是一个学生，下面给定一道题目，你写出一份学生作答。

在作答过程中，你缺少<能力标题>能力(<能力内容>)，导致了实质性的错误推导。因此你的推导和答案应该是错误的。
下面我将给你一道题，你只输出解题过程和答案
```

user 消息严格等于 `question.text`。模型直接返回纯文本，不要求 `work`/`final_answer` JSON。API 参数：`deepseek-flash`、temperature 0.7、max_tokens 4096、关闭 thinking、超时 180 秒。知识点出题调用仍使用 JSON 模式。

重要区别：`knowledge_known` 当前只记录在结果文件中，并未传给作答模型；具备的能力也不传入。`language` 传给出题调用，但当前作答提示词不传语言参数。全为 true 时提示词会写“未指定能力”，没有自动退回正常学生模式。

## 安装与运行

在仓库根目录使用现有 Docker Compose。不要把密钥写进请求文件、文档或 Git；在本机环境或 gitignored `.env` 中配置 `DEEPSEEK_API_KEY`。

```bash
# 干净克隆需要根 Compose 引用的 Canvas 配置；不会启动 Canvas
 git submodule update --init vendor/canvas-lms
 docker compose build runner
 mkdir -p data/simulations/data-construction
```

将上述知识点示例保存为 `data/simulations/data-construction/request.json`，执行：

```bash
docker compose run --rm --no-deps -e DEEPSEEK_API_KEY runner \
  python scripts/generate_student_answer.py \
  --request data/simulations/data-construction/request.json \
  --output data/simulations/data-construction/result.json
```

本地题库默认读取 `data/tau2/domains/edu_agent/fixtures/mock_lms/environment_db.json`，也可使用 `--bank PATH`。需先初始化数据集子模块，或者自行提供兼容题库。对 `needs_review` 导入草稿，只有人工核对题干后才使用 `--allow-drafts`；该选项不表示已经完成校对。

```bash
docker compose run --rm --no-deps -e DEEPSEEK_API_KEY -e CANVAS_API_TOKEN runner \
  python scripts/generate_student_answer.py \
  --request data/simulations/data-construction/canvas-request.json \
  --canvas-url http://canvas:3000 \
  --output data/simulations/data-construction/canvas-result.json
```

实际 Canvas 服务需另行启动；`--no-deps` 不会启动它。API 可达性可受本机 VPN/DNS 影响；历史调试用过临时 Compose `extra_hosts` 覆盖，不要长期固定云服务 IP。

## 输出与失败处理

同一次执行生成同名文件：

- `result.json`：输入、题目来源、完整能力配置、学生纯文本 `answer`、API 请求与响应（包含模型名称及 token 用量，不保存 Authorization header）。
- `result.txt`：仅完整消息，按 `[000] system`、`[001] user`、`[002] assistant` 排列。知识点模式会依次记录两次调用。

不会覆盖已有 JSON 或 TXT；重跑须使用新文件名。非 `stop` 结束（如 length 截断）、空内容、出题 JSON 不合法会报错。进入生成阶段后的错误会保存失败记录和已取得的 API 对话；参数解析、题库初始化、缺少密钥等更早的错误不保证生成文件。HTTP 错误响应体当前不归档，也没有自动重试。JSON/TXT 不是事务性双文件写入。

如果直接在 Python 中使用 `StudentAnswerGenerator.generate()`，它只返回字典；需要自行调用 `save_generation(result, Path(...))` 持久化。

## 验证及现有样本

```bash
docker compose run --rm --no-deps runner pytest -q tests/test_data_construction.py
docker compose run --rm --no-deps -e UV_NO_SYNC=1 runner make check-all
```

测试使用 httpx MockTransport，不访问真实模型。覆盖输入约束、未知能力、题库草稿/污染/歧义、Canvas 答案隔离、纯题干消息、知识点两次调用、结构化响应错误与截断拒绝。

已进行真实 DeepSeek 调用。最近一次学生角色提示词的本机记录：

- `data/simulations/student-construction-20261202/result-student-role.json`
- `data/simulations/student-construction-20261202/result-student-role.txt`

题目为《2025-26第二学期免修考new-lpshen》第五题（函数的单射、满射、双射），配置 A7=false。输出将二次函数值域误认为 R、将正整数的对数误认为覆盖 R，导致两处错误判断；这些错误不一定由 A7 导致。原始结果没有手动修改。历史 JSON 的 `answer` 有些为对象，最新格式为字符串，读取旧记录时应兼容两者。

## 接手时优先注意

1. 这是错误样本构造原型，不是经验证的学生认知模型。模型可能全答对，也可能犯与指定能力无关的错误；目前没有自动判错、缺陷归因、重采样或审核通过标记，不能直接把输出当作合格训练集。
2. user 只发题干，因此只存储在 `choices` 字段、未嵌入题干的选项不会传给模型。多选题及 Canvas HTML 题干需先确认完整性。
3. 本机导入题库 555 道题仍为草稿，知识点标签是 `unclassified`；历史抽样只从人工检查过的小候选池选择，不代表全库均匀抽样。本 PR 不包含这些未提交的题库改动。
4. 目前知识掌握布尔值和作答语言未实际控制作答提示词；如恢复，需要明确提示词协议并更新测试。
5. 后续建议优先补充真实错误校验与缺陷归因、纯文本响应与 TXT 导出的专项测试，再进行批量生成。能力文献标签来自用户输入，尚未逐一核实。
