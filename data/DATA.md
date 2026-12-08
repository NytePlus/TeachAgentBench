# Data directory contract

本文件定义 `data/` 区域的目录职责、所有权和提交规则。修改 `data/` 下的
路径、加载器或生成脚本时，必须同时遵守根目录 `AGENTS.md`。

## 1. τ-bench 原始数据

上游 τ-bench 的仓库数据位于 `data/tau2/`。这里保存运行 benchmark 所需的
版本化输入，而不是临时生成日志，主要包括：

- `benchmarks/`：发布 benchmark 的 manifest 和固定版本信息；
- `domains/<domain>/`：各领域的任务、policy、数据库或 fixture；
- `multilingual/` 与 `multilingual_extensions/`：语言包、翻译和区域数据；
- `task_subsets/`：冻结的任务子集；
- `judge_catalog/`：经过评审的 judge 配置；
- `voice_design/`：版本化的语音 persona 设计；
- `results/`：仓库随附的固定分析结果，不等同于本地运行输出。

`data/voice/` 保存仓库随附的语音资源。不得把一次 benchmark 运行产生的文件
混入上述版本化输入目录。

## 2. TeachAgentBench Hugging Face 数据集

发布在 Hugging Face 的 `NytePlus/TeachAgentBench` 数据集固定放在：

```text
data/tau2/domains/edu_agent/
```

该目录是独立、固定 revision 的 Git submodule，也是教育领域加载器的默认数据
来源。不得把本地生成结果直接写入该 submodule，不得在父仓库中复制一份未固定
版本的 Hugging Face 快照。

该数据集的规范结构为：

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

目录可以按 manifest 声明增减可选内容，但 loader 所需的文件必须由 manifest
校验，任务 ID 必须唯一，发布文件必须具有可追踪的来源和校验信息。

## 3. 数据构造产物

数据构造模块形成的“候选数据集”固定放在 Hugging Face 数据集旁边：

```text
data/tau2/domains/edu_agent_construction/
```

它必须采用与 `edu_agent/` 相同的数据集包结构，而不是继续使用松散的
`request.json`、`result.json` 作为最终交付结构：

```text
edu_agent_construction/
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

生成器应把可发布的 query、answer、学生状态及必要的评审结论转换为该数据集
schema 下的记录。进入候选数据集前必须完成 schema 校验、ID 去重、来源记录和
敏感信息检查。原始模型请求、响应、critic 对话、失败记录和调试文件属于运行
证据，不属于候选数据集。

## 4. Canvas 与 Mock Canvas 数据

Canvas 相关的可移植数据必须位于对应数据集根目录的 `fixtures/` 中：

- Mock Canvas/LMS 的 JSON 数据库：`fixtures/mock_lms/environment_db.json`；
- 用于初始化真实 Canvas 的版本化入口：`fixtures/canvas/seed_manifest.json`；
- seed manifest 引用的试卷、附件或快照必须位于该数据集包内，并使用相对路径；
- 实际 Canvas PostgreSQL 数据目录、Docker volume、运行日志和密钥不得提交 Git。

因此，已发布 Canvas fixture 属于 `edu_agent/fixtures/`；数据构造产生的 Canvas
fixture 属于 `edu_agent_construction/fixtures/`。两套数据不得通过绝对路径或
未固定的外部状态相互依赖。

## 5. 运行产物

```text
data/simulations/
```

只保存 benchmark 批量运行、数据构造调用和评测过程的本地输出，包括 checkpoint、
对话导出、原始 API 记录、critic 记录和失败诊断。该目录不是数据集发布目录，默认
不得提交 Git，也不得作为 loader 的稳定输入。

数据构造工作流可以先在 `data/simulations/data-construction/` 保存过程证据，但
最终候选数据必须经过显式的打包与校验步骤写入
`data/tau2/domains/edu_agent_construction/`。

## 6. 提交与安全规则

- 可以提交：数据目录规则、schema、manifest、小型且经过审查的版本化 fixture，
  以及父仓库记录的 submodule gitlink 更新；
- 不得提交：API key、token、Authorization header、`.env`、Canvas 密码、真实学生
  隐私数据和未经审查的模型原始响应；
- 不得把 `data/simulations/`、Canvas 数据库 volume 或临时下载缓存加入 Git；
- Hugging Face 数据集和 Canvas 源码分别维护各自的版本边界；更新时必须记录固定
  commit/revision，不得跟随移动分支；
- 删除、覆盖或迁移数据前必须先解析精确目标并保留可恢复来源；
- 修改目录契约时，应同步更新加载器、生成脚本、测试和本文件。
