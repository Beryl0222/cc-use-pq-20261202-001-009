# 张量推理工作台

内容团队可以用合成字幕特征复核 CPU 图的计算结果，在登记执行计划前核对张量缓冲容量，并用原来的输入、图和计划回读过去的结果。

## 启动

需要 Node.js 22 或更新版本。开发依赖按 `package-lock.json` 安装，业务运行只使用 Node.js 内置模块。

```sh
npm run build
npm test
npm run acceptance
PORT=3000 npm start
```

服务监听本机 `127.0.0.1`。用 `GET /health` 查看引擎和记录目录状态。服务和 CLI 都用 `TENSOR_HOME` 指定记录目录，默认 `.tensor-workbench/`。记录写入需要支持原子硬链接和目录同步的本地文件系统。

## 办理接口

HTTP 使用 `POST /v1/<操作>` 和 `application/json`。CLI 使用 `npm run --silent workbench -- <操作> <JSON文件>`，文件为 `-` 或省略时读标准输入。除健康检查外，两者使用相同的 JSON 请求字段和返回值。程序内可从构建产物 `dist/src/workbench/workbench.js` 导入 `Workbench`，编译器同时生成类型声明。

| 操作 | 请求字段 | 返回 |
| --- | --- | --- |
| `register-graph` | `graph` | 图定义和 `graphHash` |
| `get-graph`、`describe-graph` | `id`、`version` | 原始图，或推导出的输入输出合同、固定符号、待绑定约束 |
| `list-versions` | `id` | 已登记的版本和摘要 |
| `register-input` | `graph`（含 `id` 和 `version`）、`feed` | 输入登记 `{id,value}` |
| `preview-plan`、`register-plan` | `inputId`、可选 `config` | 计划 `{id,value}`，登记后才可执行 |
| `explain-plan` | `inputId`、`planId` | 每一步的占用、释放及保留值 |
| `run` | `inputId`、`planId` | 输出及运行证据 `{id,value}` |
| `reference` | `inputId`、`planId` | 独立参考张量和摘要 |
| `calibrate` | `inputId`、`planId`、可选 `tolerance` | 校准证据 `{id,value}` |
| `compare-plans` | `inputId`、`baselinePlanId`、`candidatePlanId`、可选 `tolerance` | 同一输入上的内核、资源统计与输出差异 |
| `reserve-packs` | `inputId`、`planId` | 开跑前的投影制品承诺与额度核对：已承诺/待准备清单、驻留容量、访问节省 |
| `list-packs` | 无（请求体可为 `{}`） | 内容寻址制品目录、字节数与进程内驻留容量 |
| `get-input`、`get-plan`、`get-run`、`get-calibration` | 各自的 `inputId`、`planId`、`runId` 或 `calibrationId` | 对应归档 |

`reserve-packs` 另有等价别名 `reserve-pack`、`prepare-packs`、`prepare-run`、`pack-reserve`、`check-packs`；`list-packs` 另有 `list-pack-artifacts`、`pack-status`、`pack-catalog`。`preview-plan`、`register-plan` 与 `explain-plan` 的返回在启用制品复用时附带 `pack` 评估段。
| `inspect-run`、`audit-run`、`replay-run` | `runId` | 完整归属，保存的证据核对，或用原计划重新计算 |

请求失败使用 `{"error":{"code":"…","message":"…"}}`。任何预算拒绝都发生在计划登记之前。并发登记同一图版本时，相同内容可幂等重试。不同内容使用新版标识，旧记录仍按原来的图、输入和计划工作。执行数值失败不会保存成功证据。运行耗时是观测值，输出指纹仅依赖张量数据。

## 图与数值

图协议版本为 `schemaVersion: 1`。图和输入的完整示例见 `fixtures/subtitle.json`。每个张量使用 `{dtype, shape, data}`，按行主序铺平，支持 `f32`、`f64` 和形状为 `[]` 的标量。每轴至少有一个元素，最多六轴，每个张量最多 1,048,576 个元素。输入声明的形状可以包含符号，同一符号在同一次绑定中必须处处一致。图描述用 `null` 表示依赖广播结果、尚无法预定的维度。索引、名称和参数在登记或绑定时校验，每个输入均须提供。

`add` 与 `mul` 从末轴对齐广播。矩阵乘在末两轴执行，前缀批轴可广播。`relu`、`transpose`、`sum`、`mean` 和 `softmax` 保持输入类型。规约与 softmax 支持负轴，规约还可通过 `keepDims` 保留长度为一的轴。中间标量计算使用 JavaScript Number，逐节点写回时舍入至声明类型。求和和矩阵乘按收缩轴顺序进行，平均按顺序累积，溢出风险存在时先以切片绝对最大值缩放再还原，softmax 沿指定轴先减最大值再指数归一化。无限值和 NaN 会被拒绝，正负零统一写为零。

校准逐元素比较 `|实际-参考| <= absolute + relative * |参考|`。默认 `absolute=1e-7`，`relative=1e-6`，两者可显式设为零。无法以有限数字表示的最大误差字段返回 `null`。参考运行限于小图，最多 50 万个驻留张量元素和 200 万次元素访问单位。

## 预算与运行证据

`config` 可指定 `budgetBytes`（默认 32 MiB，上限 256 MiB）、`buffers`（`auto`、`fresh`、`reuse`）和 `kernels`（`auto`、`scalar`、`tiled`、`packed`）。自动缓冲策略先尝试为每个步骤分配独立槽，预算紧张时尝试复用。同精度的空闲槽按所需容量匹配，生产时仍被上游步骤或输出引用的槽保持占用。共享输出使用同一图值，各命名输出可以独立读取。自动内核按具体形状决定是否打包矩阵，打包暂存或工作量超出上限时尝试标量路径。显式选择的内核策略保留其资源承诺。

`config.packs` 控制投影预打包的跨运行复用（默认 `off`，保持原有每次运行重新打包的行为）：`auto` 对右参数是图常量的 `matmul-packed` 步骤启用内容寻址制品，命中则直接使用驻留/磁盘打包块，缺失则在本次运行准备并发布制品；`required` 要求登记时全部制品已存在，缺失即在计划登记前拒绝（`PACK_MISSING`）。也接受 `packReuse`、`packCache` 键以及 `reuse`、`on`、`true`、`strict` 等写法。`preview-plan`/`register-plan` 可在请求顶层直接给 `packs` 字符串，等价于放入 `config`。制品驻留缓存的进程上限可用环境变量 `TENSOR_PACK_RESIDENT_BYTES` 调整（默认 64 MiB，LRU 淘汰；超限单个制品走当次缓冲）。

预算计入本次实际物化的源张量、所有缓冲槽、内核复用暂存区，以及启用制品复用时本次运行涉及的去重投影制品底层字节（`stats.packBytes`、计划 `packBytes`；`requiredBytes = sourceBytes + slotBytes + scratchBytes + packBytes`）。JSON、Node.js 运行时开销和参考路径另有范围约束。物理容量与每步在用的张量容量分别记录，输出复制按导出元素上限约束。审计按照原计划重新数消费者和释放时机，逐步比对运行的数据访问次数、缓冲槽、暂存区、制品准备/复用账及引用关系。

## 投影预打包复用

打包矩阵乘把右侧 `k×n` 矩阵按每 16 列分块重排为 `packed[j*k+p]`。同一常量右矩阵常被连续多个投影节点、以及后续输入的多笔运行重复读取；`config.packs` 开启后，工作台把每个**物理右侧块**的完整打包结果作为内容寻址制品保留在记录目录的 `packs/` 下（`<packKey>.bin` 为不可变打包字节，`<packKey>.json` 记录身份与 blob 校验和），Workbench 进程内另设 LRU 驻留缓存。

复用凭据由以下要素共同决定，缺一不可，且与常量名、图 id、形状或同一图内的名字无关：

- 打包协议与列块宽度（`projection-pack-v1`、`cpu-v1`、16 列）；
- 实际精度（`f32`/`f64`）与收缩维 `k`、列维 `n`；
- 右侧物理块的**实际字节内容指纹**（按该块在常量存储中的起始偏移取 `k*n` 个类型化字节做 SHA-256）；
- 计划中保存的实际矩阵布局与批轴投影（`blocks`、左右步长、每个输出批到物理块的映射），审计会用当前绑定图重新推导并比对。

因此：两个不同名字但内容逐字节相同的块共享同一制品；同形状同名但模型更新后内容改变的常量得到新 key，运行必然使用新值；一份常量经不同广播形状被读取时，映射到同一物理偏移的块共用制品，映射到不同物理内容的块分别建制品；广播把多个输出批映到同一块时只打包一次。右参数是输入或上游节点产物（未登记为图常量）的步骤不进入制品计划，也绝不读取或继承任何别次运行的数据。制品路径的计算循环与原打包内核的计算段保持同一累加顺序和写回舍入，输出与标量/原打包路径逐元素一致。

登记与办理的承诺边界：`preview-plan`、`register-plan`、`explain-plan` 返回的 `pack` 评估段，以及 `reserve-packs`，把每个去重 key 分为 `committed`（制品库中已存在且长度/校验通过，可承诺复用）与 `pending`（缺失或损坏，只能在本次运行准备/重打包），并给出 `workspaceBytes`、`packBytes`、`requiredBytes`、预算是否 `fits`、驻留容量快照和按块的访问节省。任何预算拒绝仍发生在计划登记之前；`required` 策略下存在 `pending` 时登记即拒绝。调用方在开跑前可再次调用 `reserve-packs` 核对容量与制品实况；`run` 内部会重新核对额度并逐块用当前常量内容复验 key，制品损坏时安全地重新打包并记为 `repacked`，不会读错数据、不会临时超预算，也不会把重新准备计成节省。

每次运行的 `stats.pack`（及 `stats.steps[].pack`）如实记录本次 `reused`/`prepared`/`repacked` 的块数与 key、实际打包访问 `packVisits`、因复用省去的 `savedVisits` 和各类字节数；对账关系为 `步骤实际 visits + 该步 savedVisits = 计划名义 visits`。计划归档保存完整 `packs` 投影描述，运行证据保存实际制品账；`audit-run` 复核这些账目，`replay-run` 用原输入、原计划和同一内容寻址库重算，旧图版本的记录始终按其原输入与计划复核，旧制品 key 不会被新内容覆盖。`list-packs` 可查看全部制品与驻留状态，便于在多笔办理间用累计的真实访问减少衡量收益。
