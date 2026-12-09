# DATA/

本文件定义 `data/` 区域的目录职责、所有权和提交规则。修改 `data/` 下的路径、加载器或生成脚本时，必须同时遵守根目录 `AGENTS.md`。

## 1. TeachAgentBench Hugging Face 数据集

发布在 Hugging Face 的 `NytePlus/TeachAgentBench` 数据集固定放在`data/tau2/domains/edu_agent/`，不得把本地生成结果直接写入该 submodule。

该数据集的**规范结构**为：

```text
edu_agent/
├── manifest.json
├── README.md
├── schemas/
├── tasks/
├── policies/
├── skills/
└── fixtures/
    ├── mock_lms/
    │   └── environment_db.json
    ├── canvas/
    │   └── seed_manifest.json
    └── exams/
```

## 2. 数据构造产物

数据构造模块形成的“候选数据集”固定放在 `data/constructions/`，它采用与
`edu_agent/` 相同的数据集包规范结构。`artifacts/` 是数据构造专用扩展，用于
保存生成和审核过程的完整证据，不得放入 `data/simulations/`。

```text
constructions/
├── manifest.json
├── README.md
├── schemas/
├── tasks/
│   ├── student_queries.json
│   ├── student_answers.json
│   └── teacher_artifacts.json
├── policies/
├── skills/
├── fixtures/
│   ├── mock_lms/
│   │   └── environment_db.json
│   ├── canvas/
│   │   └── seed_manifest.json
│   └── exams/
└── artifacts/
    ├── generations/
    ├── failures/
    ├── canvas-runtime/
    └── legacy/
```

`tasks/` 中的每条候选数据必须使用与 Stage 2 相同的 tau2 `Task` schema，且不得
显式保存值为 `null` 的可选字段。学生状态、生成结果、critic 结论和完整 API
对话保存在 `artifacts/`；任务 ID 与 `artifacts/generations/<task-id>/` 对应。
manifest 必须记录各 task collection 的数量和 SHA-256。

Canvas 相关的可移植数据必须位于对应数据集根目录的 `fixtures/` 中：

- Mock Canvas/LMS 的 JSON 数据库：`fixtures/mock_lms/environment_db.json`；
- 用于初始化真实 Canvas 的版本化入口：`fixtures/canvas/seed_manifest.json`；
- seed manifest 引用的试卷、附件或快照必须位于该数据集包内，并使用相对路径；

## 3. 运行产物

`data/simulations/`只保存 benchmark 批量运行的输出，必须完全按照tau的规定。命名为`live-*`

## 4. 测试产物
