# 边缘盒混合计算图推理服务（FastAPI + NumPy + Docker Compose）

边缘盒上的模型图包含加速器不支持的算子（本例为 **clamp 限幅**）时，服务把
**CPU** 与**模拟加速端**组成混合执行后端：接收带分支的小型一维计算图和一维
张量，支持逐元素 **add / mul / relu / clamp**；clamp 固定由 CPU 执行，其邻近
算子按邻域亲和策略留在 CPU 以减少跨端复制；模拟加速端在某节点**只写了部分
输出就报错**时，故障节点及其下游分支自动改用 CPU 完成，而**无关分支已经算好
的结果原样保留**。最终输出与全程 CPU 执行**逐位一致**；响应中给出两端实际执行
的算子清单和跨端复制字节数。

- 技术栈：FastAPI 0.165 · Uvicorn · NumPy 2.4 · Pydantic v2 · pytest
- 启动方式：`docker compose up --build`，然后打开 <http://localhost:8000/docs>
- 本地实测：41 个 pytest 用例全部通过；对真实 uvicorn 进程的 25 项 HTTP 端到端
  检查 + 18 项长链内存演示全部通过（记录见 `verification/`）。
- **内存修复（2026-12-05）**：只取末端结果的算子链不再把用完的中间张量留到
  结果组装——中间缓冲按存活期即时释放，混合执行 / 故障回退 / CPU 对照三条
  路径的峰值均不随链长增长（详见第 9 节）。

---

## 1. 需求对照

| 需求 | 落地位置 | 说明 |
| --- | --- | --- |
| FastAPI + NumPy 接收带分支小图与一维张量 | `app/main.py`、`app/schemas.py`、`app/graph.py` | Pydantic 校验请求；图引用、arity、形状、环、输出均校验 |
| 逐元素 add / mul / relu / clamp | `app/ops.py` | CPU 与模拟加速端、CPU 参考共用同一套 NumPy 语义 |
| 内置 CPU 与模拟加速端，样例让两端都实际计算 | `app/backends.py`、`app/samples.py`、`samples/*.json` | `mixed` 样例：CPU 执行 clamp+邻接 ReLU（2 算子），加速端执行 ReLU→Mul→Add（3 算子） |
| clamp 由 CPU 执行，邻近算子可留 CPU 减复制 | `app/planner.py` | clamp 硬钉 CPU；与 clamp 直接相邻的 auto 节点邻域亲和到 CPU；其余节点成本枚举择优 |
| 加速端部分输出后报错 → CPU 完成，保留无关分支 | `app/backends.py`（故障）、`app/engine.py`（回退） | 部分写入异常携带已写元素数；故障节点+全部下游进入 CPU 回退集；故障前完成的节点结果缓存复用、不重算 |
| 最终输出与全程 CPU 一致 | `app/engine.py::run_cpu_reference` | 每次请求独立跑一遍全 CPU 参考，响应 `cpu_reference` 给出 `exact_match` 与 `max_abs_diff` |
| API 附上两端实际执行算子及跨端复制字节数 | `app/schemas.py::ExecutionReport` | `cpu_ops` / `accel_ops` / `failed_accel_attempts` / `copies` / `copy_bytes`，每笔复制含方向、张量、字节、是否回退触发 |
| 中间张量按存活期释放，峰值不随链长增长 | `app/graph.py::tensor_use_counts`、`app/engine.py`（`_release_tensor`）、`app/backends.py::release_buffer` | 最后一个消费者算完即释放规范结果+镜像+设备缓冲；outputs 点名与分支未用完的张量保留；故障部分缓冲立即释放 |
| Docker Compose 启动，`/docs` 演示 | `Dockerfile`、`docker-compose.yml` | 含 healthcheck；`/docs` 为 FastAPI Swagger，请求体下拉内置 mixed/fault/cpu 三个示例 |
| 收尾核对、实测混合与中途回退、写明实现/验证/余项 | `tests/`、`scripts/`、`verification/`、本文件第 7–9 节 | 所有结论均有实际运行输出支撑 |

## 2. 架构与执行流程

```
HTTP POST /api/v1/infer (InferRequest)
        │
        ▼
 prepare_graph()        校验输入/引用/arity/clamp 参数/等长/环/输出，稳定拓扑序
        │
        ▼
 plan_placement()       clamp→CPU 硬约束；clamp 邻域→CPU 亲和；
        │                其余自由节点枚举成本模型（计算代价 + 复制代价）
        ▼
 HybridEngine.run()      按拓扑序执行：
        │  · 每个逻辑张量有规范持有者（CPU/accel）+ 按设备镜像缓存
        │  · ensure(tid, device) 缺镜像时复制并记一笔 CopyRecord（字节=n*itemsize）
        │  · 存活期管理：张量最后一个消费者算完即释放（规范结果+镜像+设备缓冲），
        │    outputs 点名的张量保留到结果组装 → 中间缓冲峰值不随链长增长
        │  · CPU 后端：NumPy 直接计算（clamp 的唯一执行端 / 回退端）
        │  · 模拟加速端：NumPy“设备缓冲”，支持 add/mul/relu；
        │      命中 fault 配置时只写前 k 个元素 → 抛 PartialWriteError
        │  · 捕获故障：记录 failed_partial；没写完的部分缓冲立即释放；
        │      故障节点+下游标记 CPU 回退；
        │      故障节点立即 CPU 补算（输入按需 D2H/H2D，复制标 due_to_fault）；
        │      无关分支已完成结果保留，主循环继续
        ▼
 run_cpu_reference()    全新数组、全 CPU、同算子同 dtype → 逐位比对
        │
        ▼
 InferResponse          results + execution（算子/复制/故障/放置）+ cpu_reference
```

关键文件：

```
/workspace
├── app/
│   ├── main.py        # FastAPI 路由、异常处理、/docs 与 OpenAPI 示例、demo 端点
│   ├── schemas.py     # 请求/响应模型（算子记录、复制记录、故障事件、报告）
│   ├── graph.py       # 图校验、拓扑排序、长度推导、下游集合
│   ├── ops.py         # add/mul/relu/clamp 的 NumPy 语义（三端共用）
│   ├── backends.py    # CpuBackend 与 SimulatedAccelerator（含部分写入故障）
│   ├── planner.py     # 放置策略：硬约束 + 邻域亲和 + 成本枚举/坐标下降
│   ├── engine.py      # 混合执行、镜像缓存、复制记账、故障回退、CPU 参考比对
│   └── samples.py      # 内置 mixed / fault / cpu 样例
├── samples/           # 与内置样例一致的 JSON 请求体，供 curl / 脚本使用
│   ├── mixed.json  fault.json  cpu.json
├── tests/             # 41 个 pytest 用例（图校验 / 引擎场景 / HTTP API / 内存存活期）
├── scripts/
│   ├── verify.sh          # 一键：pytest + 启动 uvicorn + 25 项 HTTP 校验 + 内存演示
│   ├── verify_http.py     # 对运行中服务做端到端断言（纯 stdlib）
│   ├── demo_memory.py     # 内存修复演示：长链峰值不随链长增长（纯 stdlib）
│   └── show_response.py   # 响应摘要工具
├── verification/      # 实测存档：verify-run.log、curl-demo.log、
│                      # memory-demo-before.log（修复前对照）、memory-demo-after.log
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pytest.ini
└── README.md
```

## 3. 快速开始

### 3.1 Docker Compose（题目要求的启动方式）

```bash
cd /workspace
docker compose up --build          # 首次构建约 1–3 分钟（拉 python:3.11-slim + 装依赖）
# 看到 "Uvicorn running on http://0.0.0.0:8000" 后：
#   交互文档： http://localhost:8000/docs
#   健康检查： http://localhost:8000/health
```

在 `/docs` 页面：

1. 找到 **`POST /api/v1/demo/{name}`**，点 **Try it out**，把 `name` 填成
   `mixed` → **Execute**，即可看到两端都实际计算的混合执行报告；再试 `fault`
   可看中途回退。该端点不需要请求体。
2. 或展开 **`POST /api/v1/infer`**，请求体下拉中有三个预置示例：
   `mixed`（正常混合）、`fault`（部分写入回退）、`cpu`（全程 CPU 对照），
   直接 **Execute**。
3. 也可以用 curl：

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/api/v1/infer \
  -H 'Content-Type: application/json' \
  --data @samples/mixed.json | python3 -m json.tool
curl -s -X POST http://localhost:8000/api/v1/infer \
  -H 'Content-Type: application/json' \
  --data @samples/fault.json | python3 -m json.tool

docker compose logs -f edge-infer   # 看日志
docker compose down                 # 停止
```

Compose 内置 healthcheck（每 5s 打 `/health`），端口映射 `8000:8000`。

### 3.2 本地直接运行（无 Docker 时的等价方式）

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

一键自测（会自动跑 pytest、拉起临时 uvicorn、执行 25 项 HTTP 断言与
18 项长链内存演示并关闭服务）：

```bash
bash scripts/verify.sh            # 默认 8000 端口
bash scripts/verify.sh 8001       # 指定端口
```

> 本交付沙箱本身没有 Docker 二进制/守护进程且非 root（见第 10 节“余项”），
> 因此 Docker 路径未能在沙箱内实际 build；但锁定依赖已在同一 Python 3.11
> （与 `python:3.11-slim` 同小版本）上安装并以 uvicorn 实测通过，
> `docker-compose.yml` 已通过 YAML 解析校验。

## 4. 请求图格式

```json
{
  "inputs": {
    "x":     [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, -0.5],
    "scale": [1.0, 2.0, 0.5, 3.0, 2.0, 1.0, 0.25, 4.0],
    "bias":  [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]
  },
  "graph": {
    "nodes": [
      {"id": "cpu_clamp", "op": "clamp", "inputs": ["x"], "min": -1.0, "max": 1.0, "device": "auto"},
      {"id": "cpu_relu",  "op": "relu",  "inputs": ["cpu_clamp"], "device": "auto"},
      {"id": "acc_relu",  "op": "relu",  "inputs": ["x"], "device": "auto"},
      {"id": "acc_mul",   "op": "mul",   "inputs": ["acc_relu", "scale"], "device": "auto"},
      {"id": "acc_add",   "op": "add",   "inputs": ["acc_mul", "bias"], "device": "auto"}
    ],
    "outputs": ["cpu_relu", "acc_add"]
  },
  "options": {
    "dtype": "float32",
    "placement": "auto",
    "fault": {"node": "acc_mul", "partial_elements": 4},
    "include_cpu_reference": true
  }
}
```

约定：

- `inputs` 是命名的**非空一维有限数值张量**，请求开始时位于 CPU 主机内存；
  节点 `inputs` 引用输入名或前置节点 `id`；节点 id 不得与输入同名。
- `add`/`mul` 必须恰好 2 个等长输入；`relu`/`clamp` 恰好 1 个；`clamp` 必须给
  `min`/`max` 且 `min <= max`。图必须无环，`outputs` 必须是已定义节点。
  非法图返回 **400 `graph_error`**；schema 不合法返回 **422**。
- `options.dtype`：`float32`（默认，复制按 4 字节/元素）或 `float64`（8 字节）。
- `options.placement`：`auto`（默认混合放置）或 `cpu`（全程 CPU）。
- 每个节点可选 `device: "auto"|"cpu"|"accel"` 显式提示；clamp 指定 accel 会被
  拒绝（400）。
- `options.fault`（可选）：`{node, partial_elements?}` 指定加速端故障节点与故障前
  实际写入元素数（缺省为 `ceil(n/2)`）。故障目标若被策略规划到 CPU，则故障不会
  触发，响应 `execution.notes` 会说明。

响应核心字段：

- `results`：输出节点的最终张量（JSON 数组；float32 值以其加宽后的 Python
  float 表示，如 `0.10000000149011612`，数值比较以 `cpu_reference` 为准）。
- `execution.placement`：每个节点的**计划设备**与可读原因、是否硬钉。
- `execution.cpu_ops` / `accel_ops`：两端**实际成功执行**的算子
  （节点、算子、元素数、输出字节、状态 `ok`/`recovered_cpu`）。
- `execution.failed_accel_attempts`：加速端失败尝试（`failed_partial`，含
  “写入 k/n”明细）。
- `execution.copies`：每笔跨端复制 `{seq, tensor, direction, bytes, elements,
  reason, due_to_fault}`；`copy_bytes` 汇总 H2D/D2H/total。
- `execution.fault`：故障事件（写入量、部分写入字节、重算节点、保留节点、
  回退复制序号）。
- `cpu_reference`：独立全 CPU 参考结果、`exact_match`（逐位）、`allclose`、
  `max_abs_diff`。

## 5. 放置与跨端复制口径

放置是确定性、可解释的三层策略（`app/planner.py`）：

1. **硬约束**：`clamp` → CPU（模拟加速端算子集仅 add/mul/relu）；显式
   `device` 提示被尊重。
2. **clamp 邻域亲和**：与 clamp 直接相邻（其输入生产者或直接消费者）的 auto
   节点放 CPU —— 对应“限幅由 CPU 执行，邻近算子也可以留在 CPU，减少跨端复制”。
3. **成本择优**：剩余自由节点枚举全部 `cpu/accel` 分配（≤16 个自由节点；
   更大图退化为确定性坐标下降），最小化
   `Σ 计算速率×元素数 + 0.5×Σ 复制元素数`（计算速率：CPU add/mul=1.0、
   relu=0.6、clamp=1.5；加速端 add/mul=0.18、relu=0.12）。同分时优先复制字节
   更少、再优先 CPU。

复制记账与引擎实际传输严格一致：每个逻辑张量有一个规范生产端，`ensure`
按 `(张量, 目标设备)` 缓存镜像，**同一镜像只复制一次**；字节数为
`ndarray.nbytes = 元素数 × itemsize`（不含驱动/协议开销）。故障回退中为把
加速端结果取回 CPU 而发生的复制带 `due_to_fault=true`。

内置 `mixed` 样例的实际放置与记账（n=8, float32）：

| 节点 | 算子 | 计划/实际设备 | 说明 |
| --- | --- | --- | --- |
| `cpu_clamp` | clamp | CPU（硬钉） | 加速端不支持限幅 |
| `cpu_relu` | relu | CPU（邻域亲和） | 紧邻 clamp，省去 clamp 输出跨端 |
| `acc_relu` | relu | 加速端 | 消费主机输入 `x`：H2D 32B（复制 #1） |
| `acc_mul` | mul | 加速端 | 消费 `acc_relu`(端内) 与 `scale`：H2D 32B（#2） |
| `acc_add` | add | 加速端 | 消费 `acc_mul`(端内) 与 `bias`：H2D 32B（#3） |

合计 **H2D 96B / D2H 0B / 共 96B**；CPU 实际 2 算子、加速端实际 3 算子。

## 6. 中途回退的实际行为（`fault` 样例）

请求在 `acc_mul` 注入“只写 4/8 个元素即报错”。实测时间线（存档于
`verification/curl-demo.log`）：

1. 拓扑序 `cpu_clamp → cpu_relu → acc_relu → acc_mul → acc_add`。
2. `cpu_clamp`、`cpu_relu` 在 CPU 正常完成（无关分支，结果缓存）。
3. `acc_relu` 在加速端成功（`x` H2D 32B，复制 #1）。
4. `acc_mul` 启动前把 `scale` 上载加速端（H2D 32B，复制 #2）；内核只写入
   前 4 个元素（部分写入 **16B**）后抛
   `AcceleratorPartialWriteError`，失败尝试记入 `failed_accel_attempts`。
5. 引擎把 `acc_mul` 及其全部下游 `{acc_add}` 标记为 CPU 回退分支；
   故障前已完成的 `[cpu_clamp, cpu_relu, acc_relu]` 列入
   `fault.preserved_nodes`，**不重算**。
6. `acc_mul` 立即在 CPU 补算：其输入 `acc_relu` 规范结果在加速端，触发
   **D2H 32B（复制 #3，`due_to_fault=true`，`fallback_copy_seqs=[3]`）**；
   `scale` 规范在主机，直接使用。随后 `acc_add` 在 CPU 补算（状态
   `recovered_cpu`）。
7. 最终记账：H2D 64B + D2H 32B = **96B**；CPU 成功 4 算子
   （`cpu_clamp/cpu_relu` 为 `ok`，`acc_mul/acc_add` 为 `recovered_cpu`），
   加速端成功 1 算子（`acc_relu`）。
8. 输出 `cpu_relu` 与 `acc_add` 与无故障 `mixed` 响应**完全相等**，并与独立
   全 CPU 参考**逐位一致**（`exact_match=true, max_abs_diff=0.0`）。

测试还覆盖了带汇合节点的图（故障分支下游 merge 一并回退、无关 clamp 分支
保留）、故障目标在 CPU 时不触发并给 note、float64 字节口径、显式设备提示等。

## 7. 验证结果（实测）

运行环境：Linux 6.8 / x86_64，Python 3.11.2；依赖按 `requirements.txt` 锁定版本
安装（FastAPI 0.165.1、Uvicorn 0.55.0、NumPy 2.4.6、Pydantic 2.14.4、
pytest 9.2.0、httpx 0.29.0）。

### 7.1 自动化测试

```bash
$ python3 -m pytest tests
.........................................                              [100%]
41 passed, 2 warnings in 1.22s
```

- `tests/test_graph_validation.py`（12 例）：样例拓扑、未知引用、未知输出、
  环、clamp 参数、arity、同名冲突、长度不一致、clamp 指定 accel 拒绝、
  空输入、故障节点不存在、样例 JSON 安全。
- `tests/test_engine_scenarios.py`（7 例）：混合样例两端算子集合与数值、
  96B 记账口径、故障回退全链路断言（事件/状态/保留/重算/回退复制/三方结果
  一致）、CPU 目标故障不触发、float64 字节、cpu 模式零复制、汇合图回退、
  显式 accel 提示下的 D2H。
- `tests/test_api.py`（11 例）：`/health`、`/docs`、`/openapi.json` 示例、
  样例端点、`/api/v1/infer` 经 HTTP 的 mixed/fault、demo 端点、400/422 映射、
  未知算子 422。
- `tests/test_memory_liveness.py`（11 例，本次新增）：混合/故障回退/全程 CPU/
  CPU 参考四条路径的长链（K=24/96/384）峰值缓冲恒定且相等、分支张量留到
  用完、outputs 点名的中间结果保留、故障部分缓冲释放、镜像复用只记一笔
  复制、死输入/死节点即时释放、响应字段与算子顺序不变。

### 7.2 真实服务端到端（uvicorn + HTTP，非 TestClient）

```bash
$ bash scripts/verify.sh 8001
== [1/4] pytest ==            41 passed
== [2/4] 启动 uvicorn ==       uvicorn 已就绪
== [3/4] 端到端 HTTP 校验 ==
[PASS] GET /health -> 200
[PASS] GET /docs -> 200 且为 Swagger 页面
[PASS] POST /api/v1/infer (mixed) -> 200
[PASS] mixed: CPU 实际执行 clamp 邻域分支            cpu_nodes == [cpu_clamp, cpu_relu]
[PASS] mixed: 加速端实际执行 acc 链三个算子
[PASS] mixed: 跨端复制 96B（3x32 H2D）
[PASS] mixed: 与全程 CPU 逐位一致
[PASS] fault: 记录 acc_mul 4/8 部分写入（partial_write_bytes=16）
[PASS] fault: 重算节点为 acc_mul, acc_add
[PASS] fault: 无关 CPU 分支已保留（cpu_clamp, cpu_relu）
[PASS] fault: 记账 H2D=64 / D2H=32 / total=96
[PASS] fault: 回退复制 seq #3 为 acc_relu D2H
[PASS] fault: 最终结果与无故障混合运行完全一致
[PASS] fault: 与全程 CPU 逐位一致
[PASS] cpu: 5 个算子全在 CPU、加速端 0、复制 0
[PASS] POST /api/v1/demo/fault -> 200 且含回退事件
[PASS] 非法图 -> 400 graph_error
== 25/25 项检查通过 ==
== [4/4] 内存修复演示（长链峰值不随链长增长）==
  mixed K=25/100/400：HWM 92.7M/93.4M/98.4M（+5.6M，响应组装临时对象）
  fault K=25/100/400：HWM 98.4M 持平；cpu K=25/100/400：HWM 98.4M 持平
  复制笔数恒定（mixed 1 笔 / fault 2 笔 / cpu 0 笔），exact_match 全 True
== 18/18 项检查通过 ==
```

完整输出：`verification/verify-run.log`；curl 实操存档：
`verification/curl-demo.log`（含 `/docs` HTTP 200、三个场景的完整响应摘要、
400 响应）；内存修复前后对照：`verification/memory-demo-before.log`（旧代码
HWM 随链长 +293M）与 `verification/memory-demo-after.log`（修复后持平）。

### 7.3 关键数值核对（样例，float32，n=8）

- CPU 分支输出 `cpu_relu = [0, 0, 0, 0.5, 1, 1, 1, 0]`（clamp 到 [-1,1] 后
  ReLU）。
- 加速/回退分支输出
  `acc_add = [0.1, -0.2, 0.3, 1.1, 2.5, 1.4, 1.45, -0.8]`
  （JSON 中为 float32 加宽表示，如 `1.399999976158142`）。
- 三条执行路径（混合无故障 / 混合带故障回退 / 全程 CPU）输出相同，
  `cpu_reference.exact_match=true`、`max_abs_diff=0.0`。

## 8. 改动核对（内存修复，2026-12-05）

本次在既有交付（`a11e536 initial: platform archive`）之上修复“算子链中间
张量滞留到结果组装”的内存累积问题，**未改动** `app/main.py`、
`app/schemas.py`、`app/ops.py`、`app/planner.py`、`app/samples.py` ——
请求格式、响应格式、算子顺序、放置策略与复制记账口径全部保持原样。
改动清单：

- `app/graph.py`：新增 `tensor_use_counts()` —— 每个逻辑张量的剩余消费
  次数（被 `graph.outputs` 点名的额外计一次），是存活分析的唯一依据。
- `app/engine.py`：
  - `HybridEngine` 新增 `remaining_uses` 与内部 `BufferLedger`（仅测试/
    诊断用，不进响应）；节点算完即递减其输入计数，归零张量经
    `_release_tensor()` 从规范结果、跨端镜像、加速端设备内存三处一并释放；
    无人消费的输入与死节点输出即时释放；
  - `_handle_partial_fault()` 捕获故障时立即 `release_buffer()` 释放加速端
    没写完的部分缓冲，再由 CPU 用完整输入补算；
  - `run_cpu_reference()` 按同一套存活规则释放中间张量（可选传入 ledger
    观测峰值），函数签名向后兼容。
- `app/backends.py`：`SimulatedAccelerator` 新增 `release_buffer()`。
- 新增 `tests/test_memory_liveness.py`（11 例）、`scripts/demo_memory.py`
  （API 级演示）；`scripts/verify.sh` 增加第 [4/4] 步内存演示。
- 存档：`verification/verify-run.log`（复跑全绿）、
  `verification/memory-demo-before.log` / `memory-demo-after.log`（前后对照）。

核对方式：`diff -r <(git archive HEAD app) app` 仅上述 3 个应用文件有差异；
`python3 -m pytest tests` 41 全绿；`bash scripts/verify.sh 8001` 全绿；
既有 30 个用例（含 96B 记账、回退事件、保留节点等断言）逐一通过，证明
行为契约未变。按约定**未自动创建 git commit**。

## 9. 中间张量内存修复详情

### 9.1 问题现象

边缘盒调用 `/api/v1/infer` 跑算子链时，即使 `outputs` 只取末端结果，
每个节点的中间张量也会一直留到结果组装才随引擎对象回收。实测（修复前，
等长 relu 链、只取末端 `cK`）：

| 链长 K | canon 持有 | 加速端设备缓冲 | 说明 |
| --- | --- | --- | --- |
| 8 | 9 | 8 | 全部中间张量滞留 |
| 64 | 65 | 64 | 随 K 线性增长 |
| 256 | 257 | 256 | 同上 |

三处累积点：`engine.canon`/`mirrors`（主机侧规范结果与跨端镜像）、
`SimulatedAccelerator.memory`（设备缓冲，含故障时没写完的部分缓冲）、
`run_cpu_reference()` 的 `values`（CPU 对照运行）。API 级表现：K=400、
N=100000（float32，单缓冲 400KB）的链，服务进程峰值 HWM 较 K=25
**高出 293MB**（`verification/memory-demo-before.log`）。

### 9.2 修复方案（存活期释放）

1. **存活分析**：`tensor_use_counts()` 统计每个张量被下游节点消费的
   次数；`graph.outputs` 点名的张量额外计一次（结果组装前必须保住）。
2. **用完即放**：节点算完即递减其输入的计数，归零张量从规范持有者、
   跨端镜像、加速端设备内存三处一并释放。拓扑序保证此后没有任何读者，
   因此不会触发重复跨端复制——**复制记账与修复前逐笔一致**。
3. **该留的留住**：仍被后续分支读取的张量计数未归零、自然留到用完；
   outputs 点名的中间结果保留到结果组装（均有专项测试）。
4. **故障路径**：加速端只写部分输出就报错时，没写完的缓冲立即从设备
   内存释放（台账中先计后销，峰值如实反映故障瞬间），故障节点及其下游
   由 CPU 用完整输入续算；无关分支已算好的结果保留不重算（原有行为）。
5. **CPU 对照**：`run_cpu_reference()` 同样按存活期释放。
6. **镜像复用与按实记账**：`ensure()` 的镜像缓存逻辑不变——存活期内
   同一 `(张量, 目标设备)` 只复制一次、有镜像即复用，每笔复制仍按
   `ndarray.nbytes` 实记。

### 9.3 实测结果（修复后）

- **引擎台账**（`tests/test_memory_liveness.py`，等长链只取末端）：
  混合执行峰值 3 个存活缓冲、故障回退 3、全程 CPU 2、CPU 参考 2，
  K=24/96/384 三档**完全相等**；运行结束只剩 outputs 点名的张量。
- **API 级**（`scripts/demo_memory.py`，N=100000、K=25/100/400，
  `verification/memory-demo-after.log`）：mixed 场景进程 HWM
  92.7M→93.4M→98.4M（+5.6M 为 K 越大越多的响应记录组装临时对象，
  非张量缓冲），fault/cpu 场景 HWM 持平；每请求结束后 RSS 回到基线。
  对照修复前同场景 **+293MB**。
- **行为不变**：41 个 pytest（含既有 30 例）与 25 项 HTTP 检查全绿；
  mixed/fault/cpu 三样例的算子清单、96B 记账、回退事件、保留节点、
  `exact_match=true` 与修复前完全一致；fault 与 mixed 结果相等。

### 9.4 未完成项 / 限制

1. **Docker 未能在本沙箱实跑**（同第 10.1 条）：沙箱无
   `docker`/`podman`、无 `/var/run/docker.sock` 且非 root，
   `docker compose up --build` 无法执行。已用与镜像相同的 Python 3.11 +
   锁定依赖以 uvicorn 实测全部通过；`Dockerfile`/`docker-compose.yml`
   未改动，仍请在具备 Docker 的环境做最终冒烟。
2. **响应中的执行报告**（算子/复制清单）本身随节点数增长——这是响应
   格式要求的内容，不属于张量缓冲；如需超长链可加分页/截断选项（未做，
   保持响应格式不变）。
3. **峰值台账 `BufferLedger` 仅内部可观测**（测试直读引擎），未暴露到
   API 响应，以遵守“保持原响应格式”的约束；API 级验证通过进程
   RSS/HWM 外部测量完成。
4. 内存释放在**单请求内**生效；服务本身无状态，请求间不共享张量缓冲，
   无需额外的跨请求回收。

## 10. 设计取舍与余项

1. **Docker 未在本沙箱实跑**：沙箱内没有 `docker`/`podman` 等运行时、
   无 `/var/run/docker.sock`，且当前用户非 root、无 sudo，因此无法执行
   `docker compose build/up`。已做的替代验证：`docker-compose.yml` 通过 YAML
   解析（服务 `edge-infer`）；`Dockerfile` 基于官方 `python:3.11-slim`，
   `requirements.txt` 锁定的全部版本已在本机 Python 3.11.2 + Linux x86_64
   上安装成功并跑通全部测试与 HTTP 实测（NumPy/Pydantic 均有 cp311  wheel）。
   **建议在具备 Docker 的环境执行 `docker compose up --build` 做最终冒烟**，
   并访问 `/docs` 点 `demo/mixed`、`demo/fault`。
2. **模拟加速端是进程内 NumPy 仿真**：它真实维护“设备缓冲”和部分写入语义，
   但不模拟真实加速器的内核时延、驱动调用、DMA 对齐与显存容量；复制字节按
   `ndarray.nbytes` 计，是逻辑传输字节（每元素 4/8 字节），不含协议开销。
   接入真实后端时只需实现与 `SimulatedAccelerator.run` 同构的接口并在跨设备
   处接入真实拷贝计数。
3. **放置成本模型是启发式**：速率/复制权重为可解释的相对常数，枚举最优只在
   本模型意义下成立；节点很多（>16 个自由节点）时使用坐标下降局部最优。
   对放置有确定要求的调用方可在节点上用 `device` 显式指定（样例策略本身已通过
   邻域规则保证 clamp 分支留 CPU、独立长链上加速端）。
4. **故障注入是请求级开关**：通过 `options.fault` 指定节点与写入量，便于
   `/docs` 演示和自动化测试；没有做随机故障/多节点连续故障。当前回退粒度为
   “故障节点 + 其全部下游”，粒度简单可证；更细的“仅重算故障节点、下游尽量
   留在加速端”可作为后续增强（引擎的镜像与记账已支持按节点动态选设备）。
5. **`/docs` 的 Swagger UI 静态资源默认从 jsDelivr CDN 加载**：若部署网络
   完全离线，Swagger 页面样式/脚本可能加载失败，但 `/openapi.json` 与所有
   API 本身不受影响；需要离线文档时可把 swagger-ui-dist 静态文件 vendoring
   进镜像并用自定义 `/docs` 路由挂载。
6. **范围限制**：仅支持一维张量与等长逐元素运算（不支持广播、二维/高维、
   其他算子如 matmul/conv）；服务无状态、无鉴权与持久化，面向边缘演示与
   验证场景。
