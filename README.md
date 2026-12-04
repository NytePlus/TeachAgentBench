# TeachAgentBench

基于 [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) 的直接 fork，面向教学智能体的数据集与评测框架。Python 包、import 和 CLI 保留 `tau2`，产品与仓库名称为 TeachAgentBench。

初始数据来自 [CinderD/TeachArena](https://huggingface.co/datasets/CinderD/TeachArena) 的固定版本：100 道情境辅导题、117 道教学判断题、137 道教学工作流题，共 354 道。保留原作者署名和 CC BY 4.0 授权；这次迁移不宣称新增了独立测试题。

## 初始化

```bash
git clone --recurse-submodules https://github.com/NytePlus/TeachAgentBench.git
cd TeachAgentBench
git remote add upstream https://github.com/sierra-research/tau2-bench.git
git -C vendor/canvas-lms remote add upstream https://github.com/instructure/canvas-lms.git
cp .env.example .env
docker compose build runner
docker compose run --rm runner python scripts/run_benchmark.py --validate-only
```

`git submodule update --init --recursive` 恢复父仓库固定的数据与 Canvas commit。`upstream` 是本机 Git 配置，不随 clone 传播，需要按上面的命令添加。

## 评测

```bash
# 离线检查，不调用模型
docker compose run --rm runner python scripts/run_benchmark.py --validate-only

# Stage 0 数据与接口检查
docker compose run --rm runner python scripts/run_benchmark.py --stage 0 --validate-only

# 配置 .env 的模型密钥后运行单个阶段（会调用模型）

docker compose run --rm runner python scripts/run_benchmark.py --stage 1 --num-tasks 1

docker compose run --rm runner python scripts/run_benchmark.py --stage 2 --num-tasks 1

# 集成与命令行系统测试
docker compose run --rm runner pytest tests/test_integration tests/test_system -q
```

Stage 0 的完整评分仍待迁移学生状态更新和课后测验协议；缺少协议时会在模型调用前报错。Stage 0 默认使用 `teachagent_student`（`dashscope/qwen-max`）学生模拟器；Stage 1/2 使用标准用户模拟器。可用 `--agent-llm`、`--user-llm` 覆盖模型。评测按单并发运行，结果保留在 `data/simulations/teachagentbench/`。

当前评分路径使用 Mock LMS。真实 Canvas 的完整初始化、seed/export 和运行说明见 [Canvas 部署](docs/canvas.md)。真实 Canvas 写操作的自动评分仍需不可变快照适配；目前会明确拒绝，避免重放评测再次修改 LMS。

## 目录与说明

- `src/tau2/`：上游包，以及 `tutoring`、`canvas_tutoring`、`edu_agent` 扩展。
- `data/tau2/domains/edu_agent/`：Hugging Face 数据集 submodule。
- `vendor/canvas-lms/`：官方 `instructure/canvas-lms` submodule；seed/export 适配位于 `vendor/canvas_docker/`。
- `docker-compose.yml`：runner、Canvas、jobs、PostgreSQL、Redis 编排。
- [迁移与兼容性说明](docs/teachagentbench.md)
- [测试条件覆盖与证据](docs/teachagentbench-testing.md)
- [保留的 tau2 上游说明](docs/upstream/tau2-README.md)

主框架沿用 MIT；移植的 TeachArena 代码与数据适用 CC BY 4.0；Canvas 子模块保留其 AGPLv3 授权，详见各自 LICENSE。
