"""中间张量缓冲的存活期管理测试。

修复目标：只取末端结果的等长张量链上，中间缓冲峰值不随链长增长——
混合执行、故障回退、全程 CPU、CPU 参考对照四种路径都成立；同时
分支仍要读的张量必须留到用完，outputs 点名的中间结果必须保住，
加速端故障后没写完的部分缓冲必须释放。
"""

import numpy as np
import pytest

from app.engine import BufferLedger, HybridEngine, run_cpu_reference, run_inference
from app.graph import prepare_graph, tensor_use_counts
from app.schemas import InferRequest

N = 32  # 每张量元素数（等长链）


def chain_nodes(k: int, device: str = "accel") -> list[dict]:
    """c1..cK 的 relu 等长链：c1 读 x，其余读前一节点。"""
    nodes = [{"id": "c1", "op": "relu", "inputs": ["x"], "device": device}]
    for i in range(2, k + 1):
        nodes.append(
            {"id": f"c{i}", "op": "relu", "inputs": [f"c{i-1}"], "device": device}
        )
    return nodes


def make_payload(
    k: int,
    *,
    placement: str = "auto",
    fault: dict | None = None,
    outputs: list[str] | None = None,
    with_cpu_branch: bool = True,
) -> dict:
    nodes: list[dict] = []
    if with_cpu_branch:
        # clamp 固定 CPU、邻接 relu 亲和 CPU：让两端都实际计算（混合执行）
        nodes += [
            {"id": "cpu_clamp", "op": "clamp", "inputs": ["x"], "min": -2.0, "max": 2.0},
            {"id": "cpu_relu", "op": "relu", "inputs": ["cpu_clamp"]},
        ]
    nodes += chain_nodes(k)
    options: dict = {"dtype": "float32", "placement": placement}
    if fault is not None:
        options["fault"] = fault
    return {
        "inputs": {"x": [float(i % 17) - 8.0 for i in range(N)]},
        "graph": {
            "nodes": nodes,
            "outputs": outputs if outputs is not None else (
                ["cpu_relu", f"c{k}"] if with_cpu_branch else [f"c{k}"]
            ),
        },
        "options": options,
    }


def run_engine(payload: dict) -> tuple[HybridEngine, dict]:
    req = InferRequest.model_validate(payload)
    engine = HybridEngine(req, prepare_graph(req))
    return engine, engine.run()


# ---------------- 峰值不随链长增长 ----------------


def test_long_chain_mixed_peak_constant():
    """混合执行（CPU clamp 分支 + 加速端长链），只取末端结果。"""
    peaks = []
    for k in (24, 96, 384):
        engine, _ = run_engine(make_payload(k))
        peaks.append(engine.ledger.peak_buffers)
        # 末端输出被 outputs 点名而保留；中间张量全部释放
        assert engine.ledger.live_buffers == 2  # cpu_relu + cK
        # 跨端复制按实记账：仅 x 上载一次，与链长无关
        assert [c.direction for c in engine.copies] == ["host_to_accel"]
        assert engine.copies[0].tensor == "x"
        assert engine.copies[0].bytes == N * 4
    assert peaks[0] == peaks[1] == peaks[2], f"峰值随链长增长: {peaks}"
    assert peaks[-1] <= 8


def test_long_chain_cpu_mode_peak_constant():
    """options.placement=cpu 的全程 CPU 对照。"""
    peaks = []
    for k in (24, 96, 384):
        engine, _ = run_engine(make_payload(k, placement="cpu"))
        peaks.append(engine.ledger.peak_buffers)
        assert engine.accel_ops == []
        assert engine.copies == []
        assert engine.ledger.live_buffers == 2
    assert peaks[0] == peaks[1] == peaks[2], f"峰值随链长增长: {peaks}"
    assert peaks[-1] <= 8


def test_long_chain_fault_fallback_peak_constant():
    """链中点注入部分写入故障：回退路径的峰值同样恒定。"""
    peaks = []
    results_by_k = {}
    for k in (24, 96, 384):
        mid = k // 2
        payload = make_payload(k, fault={"node": f"c{mid}", "partial_elements": 5})
        engine, results = run_engine(payload)
        peaks.append(engine.ledger.peak_buffers)
        results_by_k[k] = results

        # 没写完的部分缓冲已释放；故障分支下游全部改 CPU 补算
        assert f"c{mid}" not in engine.accel_backend.memory
        assert engine.accel_backend.memory == {}  # 加速端缓冲全部随存活期释放
        assert engine.fault_event is not None
        assert engine.fault_event.node == f"c{mid}"
        assert engine.fault_event.recomputed_nodes == [f"c{i}" for i in range(mid, k + 1)]
        # 回退只触发一次 D2H（故障节点的链上输入），与链长无关
        assert [c.direction for c in engine.copies] == ["host_to_accel", "accel_to_host"]
        assert engine.copies[1].due_to_fault is True
        assert engine.ledger.live_buffers == 2  # 两个 outputs

        # 与无故障运行结果一致
        clean_engine, clean_results = run_engine(make_payload(k))
        for out, arr in results.items():
            np.testing.assert_array_equal(arr, clean_results[out])
    assert peaks[0] == peaks[1] == peaks[2], f"峰值随链长增长: {peaks}"
    assert peaks[-1] <= 8


def test_cpu_reference_peak_constant():
    """独立的全程 CPU 参考实现同样按存活期释放。"""
    peaks = []
    for k in (24, 96, 384):
        payload = make_payload(k)
        req = InferRequest.model_validate(payload)
        ledger = BufferLedger()
        ref = run_cpu_reference(req, prepare_graph(req), ledger=ledger)
        peaks.append(ledger.peak_buffers)
        assert set(ref) == {"cpu_relu", f"c{k}"}
        assert ledger.live_buffers == 2
    assert peaks[0] == peaks[1] == peaks[2], f"峰值随链长增长: {peaks}"
    assert peaks[-1] <= 8


def test_long_chain_end_to_end_exact_match():
    """长链经完整 API 管线：结果与全程 CPU 参考逐位一致。"""
    payload = make_payload(200, fault={"node": "c100", "partial_elements": 7})
    req = InferRequest.model_validate(payload)
    resp = run_inference(req, prepare_graph(req))
    assert resp.cpu_reference is not None
    assert resp.cpu_reference.exact_match is True
    assert resp.cpu_reference.max_abs_diff == 0.0
    assert set(resp.results) == {"cpu_relu", "c200"}


# ---------------- 该留的张量必须留住 ----------------


def test_branch_tensor_kept_until_last_use():
    """链头张量 t 同时被链尾汇合节点读取：必须留到用完，结果才正确。"""
    k = 64
    nodes = [{"id": "t", "op": "relu", "inputs": ["x"], "device": "accel"}]
    nodes += [
        {"id": "c1", "op": "relu", "inputs": ["t"], "device": "accel"},
    ]
    for i in range(2, k + 1):
        nodes.append({"id": f"c{i}", "op": "relu", "inputs": [f"c{i-1}"], "device": "accel"})
    nodes.append({"id": "m", "op": "add", "inputs": [f"c{k}", "t"], "device": "accel"})
    payload = {
        "inputs": {"x": [float(i % 11) - 5.0 for i in range(N)]},
        "graph": {"nodes": nodes, "outputs": ["m"]},
        "options": {"dtype": "float32"},
    }
    req = InferRequest.model_validate(payload)
    prep = prepare_graph(req)
    # t 被 c1 与 m 两处消费
    assert tensor_use_counts(prep)["t"] == 2

    engine = HybridEngine(req, prep)
    results = engine.run()
    # t 用完即释放，最终只剩输出 m
    assert set(engine.canon) == {"m"}
    assert engine.ledger.live_buffers == 1

    x = np.asarray(payload["inputs"]["x"], dtype=np.float32)
    expected = np.maximum(x, np.float32(0.0)) + np.maximum(x, np.float32(0.0))
    np.testing.assert_array_equal(results["m"], expected)


def test_named_intermediate_output_preserved():
    """outputs 点名的中间节点结果必须保住，与末端结果一起返回。"""
    k = 64
    payload = make_payload(k, outputs=["c8", f"c{k}"], with_cpu_branch=False)
    engine, results = run_engine(payload)
    assert set(results) == {"c8", f"c{k}"}
    # 两个点名结果都保留到结果组装
    assert engine.ledger.live_buffers == 2
    assert set(engine.canon) == {"c8", f"c{k}"}

    x = np.asarray(payload["inputs"]["x"], dtype=np.float32)
    expected = np.maximum(x, np.float32(0.0))
    np.testing.assert_array_equal(results["c8"], expected)
    np.testing.assert_array_equal(results[f"c{k}"], expected)


def test_unreferenced_tensors_released_promptly():
    """无人消费的输入与死节点输出不占用存活缓冲。"""
    payload = make_payload(16, with_cpu_branch=False)
    payload["inputs"]["ghost"] = [1.0] * N  # 从未被引用的输入
    payload["graph"]["nodes"].append(
        {"id": "dead", "op": "relu", "inputs": ["c4"], "device": "accel"}
    )  # 输出无人读、未点名
    engine, results = run_engine(payload)
    assert set(results) == {"c16"}
    assert "ghost" not in engine.canon
    assert "dead" not in engine.canon
    assert engine.ledger.live_buffers == 1


# ---------------- 故障部分缓冲释放 / 镜像复用 ----------------


def test_partial_write_buffer_released_on_fault():
    """加速端只写部分输出就报错：没写完的缓冲立即释放，CPU 用完整输入续算。"""
    payload = make_payload(32, fault={"node": "c16", "partial_elements": 10})
    engine, results = run_engine(payload)

    # 故障节点的部分缓冲不在设备内存中；设备内存最终清空
    assert "c16" not in engine.accel_backend.memory
    assert engine.accel_backend.memory == {}
    # 故障事件仍完整记录（响应格式不变）
    f = engine.fault_event
    assert f is not None
    assert f.written_elements == 10
    assert f.partial_write_bytes == 10 * 4
    # CPU 用完整输入续算：结果与无故障运行逐位一致
    _, clean_results = run_engine(make_payload(32))
    np.testing.assert_array_equal(results["c32"], clean_results["c32"])


def test_mirror_reused_within_lifetime_and_accounted_once():
    """同一逻辑张量被多个加速端节点消费：镜像复用，只记一笔跨端复制。"""
    payload = {
        "inputs": {
            "x": [1.0] * N,
            "a": [2.0] * N,
            "b": [3.0] * N,
            "c": [4.0] * N,
        },
        "graph": {
            "nodes": [
                {"id": "n1", "op": "add", "inputs": ["x", "a"], "device": "accel"},
                {"id": "n2", "op": "add", "inputs": ["x", "b"], "device": "accel"},
                {"id": "n3", "op": "add", "inputs": ["x", "c"], "device": "accel"},
            ],
            "outputs": ["n1", "n2", "n3"],
        },
        "options": {"dtype": "float32"},
    }
    engine, results = run_engine(payload)
    # x 只上载一次（存活期内镜像复用），a/b/c 各一次：按实记账共 4 笔
    assert [c.tensor for c in engine.copies] == ["x", "a", "b", "c"]
    assert sum(c.bytes for c in engine.copies) == 4 * N * 4
    x = np.asarray(payload["inputs"]["x"], dtype=np.float32)
    np.testing.assert_array_equal(results["n3"], x + np.float32(4.0))


def test_response_format_unchanged_fields_present():
    """响应仍包含原有全部字段（修复不改请求/响应格式与算子顺序）。"""
    payload = make_payload(8, fault={"node": "c4", "partial_elements": 3})
    req = InferRequest.model_validate(payload)
    resp = run_inference(req, prepare_graph(req))
    body = resp.model_dump()
    assert set(body) == {
        "request_id", "message", "dtype", "results", "execution", "cpu_reference",
    }
    ex = body["execution"]
    assert set(ex) == {
        "order", "placement", "cpu_ops", "accel_ops", "failed_accel_attempts",
        "copies", "copy_bytes", "fault", "preserved_nodes", "notes",
    }
    # 算子顺序仍为稳定拓扑序
    assert ex["order"] == ["cpu_clamp", "cpu_relu"] + [f"c{i}" for i in range(1, 9)]
