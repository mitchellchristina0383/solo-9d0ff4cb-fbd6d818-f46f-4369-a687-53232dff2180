"""混合执行引擎。

执行模型：

- 拓扑序逐个节点执行；每个逻辑张量有一个“规范持有者”（产出它的后端），
  以及按目标设备缓存的镜像；``ensure`` 在需要时跨端复制并记账，
  同一 ``(张量, 目标设备)`` 只复制一次，存活期内有可用镜像即复用。
- **中间缓冲按存活期释放**：每个逻辑张量的剩余消费次数由
  :func:`app.graph.tensor_use_counts` 给出（被 ``graph.outputs`` 点名的
  张量额外计一次，结果组装前必须保住）。节点算完即递减其输入的计数，
  计数归零的张量不再有任何读者，立即从规范持有者、跨端镜像与加速端
  设备内存三处一并释放——因此只取末端结果的等长链上，中间缓冲峰值
  不随链长增长；仍被后续分支读取的张量会留到用完为止。
- 放置计划来自 :mod:`app.planner`；运行中若模拟加速端抛出
  :class:`AcceleratorPartialWriteError`，则把故障节点及其全部下游
  标记为 CPU 回退分支：故障节点立即在 CPU 上补算（输入按需从加速端
  取回，复制计入 ``due_to_fault``），下游节点在主循环中改走 CPU；
  故障前已完成的无关分支结果原样保留、绝不重算；加速端没写完的
  部分缓冲在捕获故障时立即释放。
- 另跑一遍独立的全程 CPU 参考实现并逐元素比对；参考运行同样按
  存活期释放中间张量。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np

from .backends import (
    AcceleratorPartialWriteError,
    CpuBackend,
    SimulatedAccelerator,
)
from .graph import GraphError, PreparedGraph, tensor_use_counts
from .ops import DTYPES, compute_op
from .planner import plan_placement
from .schemas import (
    CopyBytesSummary,
    CopyRecord,
    CpuReference,
    ExecutionReport,
    FaultEvent,
    InferRequest,
    InferResponse,
    OpRecord,
    PlacementDecision,
)


@dataclass
class DeviceTensor:
    device: str  # "cpu" | "accel"
    array: np.ndarray


@dataclass
class BufferLedger:
    """引擎内部缓冲台账：跟踪存活张量缓冲的数量/字节峰值。

    仅用于测试与诊断（不进入 API 响应，响应格式保持不变）。
    只统计引擎持有的张量缓冲（规范结果 + 跨端镜像，以及故障瞬间的
    部分写入缓冲）；报告记录（算子/复制清单）是响应内容本身，不在此列。
    """

    live_buffers: int = 0
    live_bytes: int = 0
    peak_buffers: int = 0
    peak_bytes: int = 0

    def alloc(self, arr: np.ndarray) -> None:
        self.live_buffers += 1
        self.live_bytes += int(arr.nbytes)
        self.peak_buffers = max(self.peak_buffers, self.live_buffers)
        self.peak_bytes = max(self.peak_bytes, self.live_bytes)

    def release(self, arr: np.ndarray) -> None:
        self.live_buffers -= 1
        self.live_bytes -= int(arr.nbytes)


class HybridEngine:
    def __init__(self, req: InferRequest, prepared: PreparedGraph):
        self.req = req
        self.prepared = prepared
        self.dtype = DTYPES[req.options.dtype]
        self.itemsize = self.dtype.itemsize

        if req.options.fault is not None and req.options.fault.node not in prepared.by_id:
            raise GraphError(
                f"options.fault.node 引用了不存在的节点 {req.options.fault.node!r}"
            )

        self.cpu_backend = CpuBackend()
        self.accel_backend = SimulatedAccelerator(
            dtype=self.dtype, fault=req.options.fault
        )
        self.plan = plan_placement(
            prepared, self.dtype, req.options.placement
        )

        # 逻辑张量 -> 规范结果（生产端）
        self.canon: dict[str, DeviceTensor] = {}
        # 逻辑张量 -> {目标设备: 镜像数组}
        self.mirrors: dict[str, dict[str, np.ndarray]] = {}

        # 存活分析：每个逻辑张量剩余的消费次数（outputs 点名的额外计一次），
        # 归零即释放；内部台账记录存活缓冲峰值，验证峰值不随链长增长
        self.remaining_uses: dict[str, int] = tensor_use_counts(prepared)
        self.ledger = BufferLedger()

        self.copies: list[CopyRecord] = []
        self.cpu_ops: list[OpRecord] = []
        self.accel_ops: list[OpRecord] = []
        self.failed_attempts: list[OpRecord] = []

        self.fallback_nodes: set[str] = set()
        self.fault_event: FaultEvent | None = None
        self.notes: list[str] = []
        self.completed: set[str] = set()

        # 请求自带张量初始位于 CPU 主机内存
        for name, values in req.inputs.items():
            arr = np.asarray(values, dtype=self.dtype)
            self.canon[name] = DeviceTensor("cpu", arr)
            self.ledger.alloc(arr)

        if req.options.fault is not None:
            fnode = req.options.fault.node
            if self.plan.assignment.get(fnode) != "accel":
                self.notes.append(
                    f"故障注入目标 {fnode} 的计划设备为 "
                    f"{self.plan.assignment.get(fnode)}（{self.plan.reasons.get(fnode)}）；"
                    "该节点不会在加速端执行，因此本次没有触发部分写入故障。"
                )

    # ---------------- 跨端复制与镜像 ----------------

    def ensure(
        self,
        tensor_id: str,
        target_device: str,
        reason: str,
        due_to_fault: bool = False,
    ) -> np.ndarray:
        mirrors = self.mirrors.setdefault(tensor_id, {})
        if target_device in mirrors:
            return mirrors[target_device]

        holder = self.canon[tensor_id]
        if holder.device == target_device:
            return holder.array

        # 真正发生一次跨端复制（NumPy 拷贝即模拟总线/驱动传输）
        dst = holder.array.copy()
        if holder.device == "cpu" and target_device == "accel":
            direction = "host_to_accel"
        else:
            direction = "accel_to_host"
        record = CopyRecord(
            seq=len(self.copies) + 1,
            tensor=tensor_id,
            direction=direction,
            bytes=int(dst.nbytes),
            elements=int(dst.shape[0]),
            reason=reason,
            due_to_fault=due_to_fault,
        )
        self.copies.append(record)
        mirrors[target_device] = dst
        self.ledger.alloc(dst)
        return dst

    # ---------------- 中间缓冲的存活期管理 ----------------

    def _release_tensor(self, tensor_id: str) -> None:
        """释放一个已死张量的全部缓冲：规范结果、各端镜像、加速端设备缓冲。

        只在 ``remaining_uses`` 归零后调用——此后没有任何节点或结果组装
        会再读它，因此不会触发重复跨端复制（记账口径不变）。
        """
        holder = self.canon.pop(tensor_id, None)
        if holder is not None:
            self.ledger.release(holder.array)
        for arr in self.mirrors.pop(tensor_id, {}).values():
            self.ledger.release(arr)
        # 加速端设备内存与 canon 中的加速端结果是同一对象，这里去掉设备侧引用
        self.accel_backend.release_buffer(tensor_id)

    def _release_dead_inputs(self, node) -> None:
        """节点算完后递减其输入的剩余消费次数，归零的张量立即释放。"""
        for ref in node.inputs:
            self.remaining_uses[ref] -= 1
            if self.remaining_uses[ref] == 0:
                self._release_tensor(ref)

    def _release_if_dead(self, tensor_id: str) -> None:
        """节点输出若无人消费也未被 outputs 点名，产出后即可释放。"""
        if self.remaining_uses.get(tensor_id, 0) == 0:
            self._release_tensor(tensor_id)

    # ---------------- 节点执行 ----------------

    def _op_record(
        self,
        node_id: str,
        op: str,
        device: str,
        status: str,
        recovered: bool,
        detail: str | None = None,
    ) -> OpRecord:
        n = self.prepared.output_len[node_id]
        return OpRecord(
            node=node_id,
            op=op,
            device=device,  # type: ignore[arg-type]
            elements=n,
            output_bytes=n * self.itemsize,
            status=status,  # type: ignore[arg-type]
            recovered_from_fault=recovered,
            detail=detail,
        )

    def run_cpu_node(self, node, recovered: bool = False) -> np.ndarray:
        due = node.id in self.fallback_nodes
        arrays = [
            self.ensure(
                ref,
                "cpu",
                reason=f"CPU 执行 {node.id}({node.op.value})，准备输入 {ref}",
                due_to_fault=due,
            )
            for ref in node.inputs
        ]
        out = self.cpu_backend.run(node, arrays)
        self.canon[node.id] = DeviceTensor("cpu", out)
        self.ledger.alloc(out)
        self.cpu_ops.append(
            self._op_record(
                node.id,
                node.op.value,
                "cpu",
                "recovered_cpu" if recovered else "ok",
                recovered,
                detail="加速端部分写入故障后，由 CPU 补算" if recovered else None,
            )
        )
        self.completed.add(node.id)
        self._release_dead_inputs(node)
        self._release_if_dead(node.id)
        return out

    def _handle_partial_fault(
        self, node, exc: AcceleratorPartialWriteError
    ) -> None:
        # 故障瞬间部分写入缓冲仍在设备上，先计入台账再立即释放：
        # 没写完的缓冲不得滞留在加速端内存中
        self.ledger.alloc(exc.partial_buffer)
        self.accel_backend.release_buffer(node.id)
        self.ledger.release(exc.partial_buffer)

        self.failed_attempts.append(
            self._op_record(
                node.id,
                node.op.value,
                "accel",
                "failed_partial",
                False,
                detail=(
                    f"仅写入 {exc.written_elements}/{exc.total_elements} 个元素后报错："
                    f"{exc}"
                ),
            )
        )

        # 故障节点 + 全部下游进入 CPU 回退分支
        self.fallback_nodes.add(node.id)
        self.fallback_nodes.update(self.prepared.descendants[node.id])

        # 故障前已成功完成的节点结果全部保留（含无关分支）
        preserved = [
            nid for nid in self.prepared.topo_order if nid in self.completed
        ]

        self.fault_event = FaultEvent(
            node=node.id,
            op=node.op.value,
            attempted_device="accel",
            written_elements=exc.written_elements,
            total_elements=exc.total_elements,
            partial_write_bytes=exc.written_elements * self.itemsize,
            error=str(exc),
            fallback_device="cpu",
            recomputed_nodes=[node.id],
            preserved_nodes=preserved,
            fallback_copy_seqs=[],
        )

        # 故障节点立即改用 CPU 完成（输入从各自所在端取回，复制记账）
        self.run_cpu_node(node, recovered=True)

    def run_accel_node(self, node) -> None:
        arrays = [
            self.ensure(
                ref,
                "accel",
                reason=f"加速端执行 {node.id}({node.op.value})，准备输入 {ref}",
            )
            for ref in node.inputs
        ]
        try:
            out = self.accel_backend.run(node, arrays, tensor_id=node.id)
        except AcceleratorPartialWriteError as exc:
            self._handle_partial_fault(node, exc)
            return
        self.canon[node.id] = DeviceTensor("accel", out)
        self.ledger.alloc(out)
        self.accel_ops.append(self._op_record(node.id, node.op.value, "accel", "ok", False))
        self.completed.add(node.id)
        self._release_dead_inputs(node)
        self._release_if_dead(node.id)

    # ---------------- 主流程 ----------------

    def run(self) -> dict[str, np.ndarray]:
        # 从未被任何节点引用、也未被 outputs 点名的输入张量立即释放
        for name in list(self.req.inputs):
            self._release_if_dead(name)

        for nid in self.prepared.topo_order:
            if nid in self.completed:
                continue  # 故障节点已在异常处理中由 CPU 补算
            node = self.prepared.by_id[nid]
            if nid in self.fallback_nodes:
                self.run_cpu_node(node, recovered=True)
            elif self.plan.assignment[nid] == "accel":
                self.run_accel_node(node)
            else:
                self.run_cpu_node(node, recovered=False)

        if self.fault_event is not None:
            self.fault_event.recomputed_nodes = [
                rec.node for rec in self.cpu_ops if rec.recovered_from_fault
            ]
            self.fault_event.fallback_copy_seqs = [
                c.seq for c in self.copies if c.due_to_fault
            ]

        return {out: self.canon[out].array for out in self.prepared.outputs}


def run_cpu_reference(
    req: InferRequest,
    prepared: PreparedGraph,
    ledger: BufferLedger | None = None,
) -> dict[str, np.ndarray]:
    """独立的全程 CPU 参考执行：全新数组，按拓扑序计算。

    与混合执行同一套存活规则：张量最后一个消费者算完即释放，
    被 outputs 点名的张量留到结果组装；因此 CPU 对照运行的中间
    缓冲峰值同样不随链长增长。传入 ``ledger`` 可观测存活缓冲峰值。
    """
    dtype = DTYPES[req.options.dtype]
    values: dict[str, np.ndarray] = {}
    for name, raw in req.inputs.items():
        arr = np.asarray(raw, dtype=dtype)
        values[name] = arr
        if ledger is not None:
            ledger.alloc(arr)

    remaining = tensor_use_counts(prepared)

    def release(tid: str) -> None:
        arr = values.pop(tid)
        if ledger is not None:
            ledger.release(arr)

    for name in req.inputs:
        if remaining.get(name, 0) == 0:
            release(name)

    for nid in prepared.topo_order:
        node = prepared.by_id[nid]
        arrays = [values[ref] for ref in node.inputs]
        values[nid] = compute_op(node.op.value, arrays, lo=node.min, hi=node.max)
        if ledger is not None:
            ledger.alloc(values[nid])
        for ref in node.inputs:
            remaining[ref] -= 1
            if remaining[ref] == 0:
                release(ref)
        if remaining.get(nid, 0) == 0:
            release(nid)
    return {out: values[out] for out in prepared.outputs}


def compare_results(
    actual: dict[str, np.ndarray], reference: dict[str, np.ndarray]
) -> tuple[bool, bool, float]:
    exact = True
    max_abs_diff = 0.0
    for key, ref_arr in reference.items():
        act_arr = actual[key]
        if act_arr.dtype != ref_arr.dtype or not np.array_equal(act_arr, ref_arr):
            exact = False
        diff = np.abs(
            act_arr.astype(np.float64) - ref_arr.astype(np.float64)
        )
        if diff.size:
            max_abs_diff = max(max_abs_diff, float(diff.max()))
    allclose = all(
        np.allclose(actual[k], reference[k], rtol=1e-6, atol=1e-7)
        for k in reference
    )
    return exact, allclose, max_abs_diff


def run_inference(req: InferRequest, prepared: PreparedGraph) -> InferResponse:
    engine = HybridEngine(req, prepared)
    actual_arrays = engine.run()

    cpu_reference: CpuReference | None = None
    if req.options.include_cpu_reference:
        ref_arrays = run_cpu_reference(req, prepared)
        exact, allclose, max_diff = compare_results(actual_arrays, ref_arrays)
        cpu_reference = CpuReference(
            results={k: v.tolist() for k, v in ref_arrays.items()},
            exact_match=exact,
            allclose=allclose,
            max_abs_diff=max_diff,
            dtype=req.options.dtype,
        )

    h2d = sum(c.bytes for c in engine.copies if c.direction == "host_to_accel")
    d2h = sum(c.bytes for c in engine.copies if c.direction == "accel_to_host")
    summary = CopyBytesSummary(
        host_to_accel=h2d, accel_to_host=d2h, total=h2d + d2h
    )

    placement = [
        PlacementDecision(
            node=nid,
            op=prepared.by_id[nid].op.value,
            planned_device=engine.plan.assignment[nid],  # type: ignore[arg-type]
            reason=engine.plan.reasons[nid],
            pinned=engine.plan.pinned.get(nid, False),
        )
        for nid in prepared.topo_order
    ]

    if engine.fault_event is not None:
        preserved_top = list(engine.fault_event.preserved_nodes)
        message = (
            f"混合执行完成并触发中途回退：加速端在节点 {engine.fault_event.node} "
            f"仅写入 {engine.fault_event.written_elements}/"
            f"{engine.fault_event.total_elements} 个元素后报错，"
            f"已将 {', '.join(engine.fault_event.recomputed_nodes)} 改由 CPU 完成；"
            f"保留分支结果 {len(engine.fault_event.preserved_nodes)} 个节点；"
            f"CPU 成功算子 {len(engine.cpu_ops)} 个、加速端成功算子 "
            f"{len(engine.accel_ops)} 个；跨端复制 {summary.total} 字节；"
            f"与全程 CPU 逐位一致={cpu_reference.exact_match if cpu_reference else 'n/a'}。"
        )
    else:
        message = (
            f"混合执行完成：CPU 实际执行 {len(engine.cpu_ops)} 个算子"
            f"（含 clamp），模拟加速端实际执行 {len(engine.accel_ops)} 个算子；"
            f"跨端复制合计 {summary.total} 字节"
            f"（H2D {h2d} / D2H {d2h}）；"
            f"与全程 CPU 逐位一致={cpu_reference.exact_match if cpu_reference else 'n/a'}。"
        )

    report = ExecutionReport(
        order=prepared.topo_order,
        placement=placement,
        cpu_ops=engine.cpu_ops,
        accel_ops=engine.accel_ops,
        failed_accel_attempts=engine.failed_attempts,
        copies=engine.copies,
        copy_bytes=summary,
        fault=engine.fault_event,
        preserved_nodes=preserved_top if engine.fault_event else [
            rec.node for rec in engine.cpu_ops + engine.accel_ops
        ],
        notes=engine.notes,
    )

    return InferResponse(
        request_id=uuid.uuid4().hex[:12],
        message=message,
        dtype=req.options.dtype,
        results={k: v.tolist() for k, v in actual_arrays.items()},
        execution=report,
        cpu_reference=cpu_reference,
    )
