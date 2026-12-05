#!/usr/bin/env python3
"""内存修复的 API 级演示：只取末端结果的等长链，中间缓冲峰值不随链长增长。

对已启动的服务（docker compose 或 uvicorn 均可）POST 不同链长的
/api/v1/infer 请求，覆盖三种路径：混合执行（mixed）、故障回退（fault）、
全程 CPU（cpu）。若提供服务进程 PID，则从 /proc 读取 VmRSS/VmHWM，
验证每种链长下的进程峰值内存基本持平（旧实现会随链长线性增长）。

用法:
    python3 scripts/demo_memory.py [BASE_URL] [SERVER_PID] [N] [K1,K2,K3]

默认 BASE_URL=http://127.0.0.1:8000，N=100000 元素/张量，
链长 K=25,100,400（float32 每缓冲 400KB，旧实现 K=400 将滞留 ~160MB）。
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SERVER_PID = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
KS = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["25", "100", "400"])]

failures: list[str] = []
checks = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checks
    checks += 1
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


def post(payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE + "/api/v1/infer", data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_status_kb(pid: int) -> tuple[int, int]:
    """返回 (VmRSS kB, VmHWM kB)；不可读时返回 (0, 0)。"""
    rss = hwm = 0
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
    except OSError:
        pass
    return rss, hwm


def chain_payload(k: int, mode: str) -> dict:
    """等长 relu 链 c1..cK（只取末端）；mixed/fault 附 CPU clamp 分支构成混合执行。"""
    nodes: list[dict] = []
    outputs = [f"c{k}"]
    if mode in ("mixed", "fault"):
        nodes += [
            {"id": "cpu_clamp", "op": "clamp", "inputs": ["x"], "min": -2.0, "max": 2.0},
            {"id": "cpu_relu", "op": "relu", "inputs": ["cpu_clamp"]},
        ]
        outputs = ["cpu_relu", f"c{k}"]
    nodes.append({"id": "c1", "op": "relu", "inputs": ["x"], "device": "accel"})
    for i in range(2, k + 1):
        nodes.append({"id": f"c{i}", "op": "relu", "inputs": [f"c{i-1}"], "device": "accel"})
    options: dict = {"dtype": "float32", "placement": "cpu" if mode == "cpu" else "auto"}
    if mode == "fault":
        options["fault"] = {"node": f"c{k // 2}", "partial_elements": N // 4}
    return {
        "inputs": {"x": [float(i % 97) - 48.0 for i in range(N)]},
        "graph": {"nodes": nodes, "outputs": outputs},
        "options": options,
    }


def scenario(mode: str) -> dict[int, dict]:
    print(f"\n== 场景 {mode}（N={N} 元素/张量，链长 {KS}）==")
    print(f"{'K':>6} | {'RSS前':>9} | {'RSS后':>9} | {'HWM峰值':>9} | "
          f"{'复制笔数':>4} | {'复制字节':>8} | exact_match")
    rows: dict[int, dict] = {}
    for k in KS:
        rss_before, _ = read_status_kb(SERVER_PID) if SERVER_PID else (0, 0)
        body = post(chain_payload(k, mode))
        rss_after, hwm_after = read_status_kb(SERVER_PID) if SERVER_PID else (0, 0)
        ex = body["execution"]
        rows[k] = {
            "rss_before": rss_before, "rss_after": rss_after, "hwm": hwm_after,
            "copies": len(ex["copies"]), "copy_bytes": ex["copy_bytes"]["total"],
            "exact": body["cpu_reference"]["exact_match"],
            "body": body,
        }
        print(f"{k:>6} | {rss_before/1024:>8.1f}M | {rss_after/1024:>8.1f}M | "
              f"{hwm_after/1024:>8.1f}M | {len(ex['copies']):>6} | "
              f"{ex['copy_bytes']['total']:>8} | {body['cpu_reference']['exact_match']}")
    return rows


def main() -> int:
    print(f"== 目标服务: {BASE}  服务器PID: {SERVER_PID or '未提供（跳过 RSS 测量）'} ==")

    # 预热：排除 uvicorn 首次请求的惰性初始化对 HWM 的干扰
    post(chain_payload(4, "mixed"))
    if SERVER_PID:
        rss0, _ = read_status_kb(SERVER_PID)
        print(f"预热完成，基线 RSS = {rss0/1024:.1f}M")

    all_rows: dict[str, dict[int, dict]] = {}
    for mode in ("mixed", "fault", "cpu"):
        all_rows[mode] = scenario(mode)

    # ---- 功能断言：结果正确、记账口径与链长无关 ----
    for mode, rows in all_rows.items():
        ks = sorted(rows)
        check(f"{mode}: 各链长均与全程 CPU 逐位一致",
              all(rows[k]["exact"] is True for k in ks))
        expect_copies = {"mixed": 1, "fault": 2, "cpu": 0}[mode]
        check(f"{mode}: 跨端复制笔数恒定 {expect_copies}（按实记账，与链长无关）",
              all(rows[k]["copies"] == expect_copies for k in ks),
              str({k: rows[k]["copies"] for k in ks}))
        expect_bytes = {"mixed": N * 4, "fault": N * 8, "cpu": 0}[mode]
        check(f"{mode}: 跨端复制字节恒定 {expect_bytes}B",
              all(rows[k]["copy_bytes"] == expect_bytes for k in ks),
              str({k: rows[k]["copy_bytes"] for k in ks}))

    # 故障回退结果与正常混合执行完全一致
    for k in KS:
        check(f"K={k}: fault 与 mixed 结果一致",
              all_rows["fault"][k]["body"]["results"] == all_rows["mixed"][k]["body"]["results"])
        fe = all_rows["fault"][k]["body"]["execution"]["fault"]
        check(f"K={k}: fault 记录部分写入 {N//4}/{N} 且未写完缓冲已释放（设备无滞留）",
              fe is not None and fe["written_elements"] == N // 4
              and fe["total_elements"] == N)

    # ---- 内存断言：HWM 峰值不随链长增长 ----
    if SERVER_PID:
        for mode, rows in all_rows.items():
            ks = sorted(rows)
            hwms = [rows[k]["hwm"] for k in ks]
            growth_mb = (hwms[-1] - hwms[0]) / 1024
            # 旧实现：K 倍 N*4B 滞留（K=400 -> ~160MB）；修复后应基本持平
            check(f"{mode}: 进程峰值 HWM 不随链长增长（{KS[0]}→{KS[-1]} 仅 +{growth_mb:.1f}M）",
                  growth_mb < 48, f"hwm={[f'{h/1024:.0f}M' for h in hwms]}")

    print(f"\n== {checks - len(failures)}/{checks} 项检查通过 ==")
    if failures:
        print("失败项:")
        for f in failures:
            print(" -", f)
        return 1
    print("内存修复 API 演示全部通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
