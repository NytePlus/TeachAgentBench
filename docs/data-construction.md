# 数据构造

## 输出格式
```text
data/constructions/
├── manifest.json
├── schemas/
├── tasks/ # 可进入数据集的候选任务
│   ├── student_queries.json
│   ├── student_answers.json
│   └── teacher_queries.json
├── fixtures/
│   └── mock_lms/
│       ├── environment_db.json
│       └── conversion-report.json
└── artifacts/ # 保存原始请求、模型调用、响应和审核证据
    ├── generations/<task-id>/
    │   ├── result.json
    │   ├── conversation.txt
    │   └── critics.txt        # 仅在该次生成运行 critic 时存在
    └── failures/<attempt-id>/
        ├── result.json
        └── conversation.txt
```

## 准备环境

在仓库根目录执行：

```bash
git submodule update --init --recursive
docker compose build runner
```

真实模型生成需要在`.env` 中设置 `DEEPSEEK_API_KEY`。默认构造模型为 `deepseek-v4-pro`。

## 构建 Mock LMS 题库
```bash
docker compose run --rm --no-deps runner \
  python scripts/build_shanghai_algebra_mock_canvas.py \
  --curriculum shanghai \
  --semester 高一上
```

默认输入为 `data/上海高考数学考纲调研与代数题库/02_高考数学代数题库（12898题）/algebra_questions_full.jsonl`，默认输出为：

```text
data/constructions/fixtures/mock_lms/environment_db.json
data/constructions/fixtures/mock_lms/conversion-report.json
```

转换器不会覆盖已有文件。已有 fixture 需要保留时，应使用 `--output` 和 `--report` 写入新路径，审核差异后再决定是否替换。

## 构造学生

学生构造使用确定性规则随机分配全部题库知识点的 ZPD 等级、A1–A12 能力等级和学习与思维特质，并直接更新指定的 `environment_db.json`：

```bash
docker compose run --rm --no-deps runner \
  python scripts/construct_students.py \
  --environment data/constructions/fixtures/mock_lms/environment_db.json \
  --count 3 \
  --seed 20261208
```

知识点内部使用 1–3 级 ZPD 状态，能力内部使用 1–5 级评分；特质使用四维结构：概念习得倾向、问题表征倾向优先级、解题搜索路径优先级、教学交互预期。

## 单条生成

所有请求文件均为严格 JSON：多余字段、错误类型或越界评分会在调用模型前失败。统一入口 `generate_education_data.py` 支持三种学生 query 场景和六种教师 query 场景：

```text
student_task_query          teacher_assessment
student_knowledge_query     teacher_lesson_plan
student_ppt_query           teacher_grading
                            teacher_personalized_plan
                            teacher_risk_assessment
                            teacher_learning_gain
```

### 生成学生或教师开场 query

学生与教师开场 query 使用同一个脚本。请求中的 `scenario` 决定具体场景及其字段约束：学生请求提供知识点 ZPD 评分、能力评分、完整学习与思维特质，以及题目、知识点或 PPT 内容；教师请求根据场景使用 `learners`、`learner`，或同一学生的 `before` 和 `after`。完整字段约束以 `src/tau2/data_construction/modules/education_models.py` 为准。

生成并保存一条候选任务：

```bash
docker compose run --rm --no-deps \
  -e DEEPSEEK_API_KEY runner \
  python scripts/generate_education_data.py \
  --request REQUEST.json \
  --record-id UNIQUE_ID
```

生成学生 query 时，脚本会先从学生画像中选择与任务相关的知识点和能力，学生特质始终保留；随后生成 query 并运行 query critics。存在 critic 结果时会写出 `critics.txt`。

生成教师 query 时，学生画像是构造输入。数据构造阶段只生成教师发给 agent 的开场 query，不调用环境工具，也不生成教师参考产物。

### 学生作答

学生作答与学生/教师开场 query 是并列构造路径。请求必须且只能提供 `knowledge_point` 或 `question_id` 之一；`knowledge_known` 和 `abilities` 的值必须是 JSON 布尔值。

```json
{
  "question_id": "quiz_example_q001",
  "knowledge_known": false,
  "abilities": {"A7": false},
  "language": "zh"
}
```

```bash
docker compose run --rm --no-deps \
  -e DEEPSEEK_API_KEY runner \
  python scripts/generate_student_answer.py \
  --request student-answer-request.json \
  --record-id student-answer-001 \
  --bank data/constructions/fixtures/mock_lms/environment_db.json
```

使用 `knowledge_point` 时先生成题目，再独立生成学生作答；使用 `question_id` 时从 `--bank` 读取题目并只调用作答模型。`--allow-drafts` 只允许读取 `needs_review` 草稿，不代表题目已经人工校对。

## 生成正式场景矩阵

正式批量脚本从 Mock LMS 环境中随机选取学生和题目，为三种学生任务与六种教师任务各生成一条候选数据，共九个场景：

```bash
docker compose run --rm --no-deps \
  -e DEEPSEEK_API_KEY runner \
  python scripts/generate_formal_education_dataset.py \
  --environment data/constructions/fixtures/mock_lms/environment_db.json \
  --output-root data/constructions \
  --record-prefix formal-20261209 \
  --seed 20261208
```

默认不运行 critics。传入 `--with-critics` 后，仅学生 query 会运行并要求 critic 总结论为 `aligned`；教师构造仍只生成开场 query。`--max-attempts` 控制每个场景的最大尝试次数，失败调用保存在 `artifacts/failures/`。中断后可用完全相同的参数加 `--resume`，跳过已经存在的场景 ID。
