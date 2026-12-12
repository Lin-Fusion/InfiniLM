"""Validate native InfiniOps calls and independent greedy mcTracer captures."""

import argparse
import json
from collections import Counter
from pathlib import Path


def audit_calls(path):
    devices = Counter()
    ops = Counter()
    marker = "[INFINI_OPS_TRACE_CALLS] "
    with path.open() as log:
        for line in log:
            if marker in line:
                event = json.loads(line.split(marker, 1)[1])
                devices[event["device_type"]] += 1
                ops[event["operator_name"]] += 1
    print(path, dict(devices), "argmax", ops["Argmax"])
    if set(devices) != {"metax"} or not ops["Argmax"] or not ops["Gemm"]:
        raise ValueError("Expected a complete MetaX generation trace")


def audit_reads(path, tokens):
    events = json.loads(path.read_text())["traceEvents"]
    copies = []
    indices = 0
    previous = ""
    for event in sorted(events, key=lambda e: e.get("ts", 0)):
        name = event.get("name", "")
        args = event.get("args", {})
        if "cuda_argmax_detail::StoreIndex" in name:
            indices += 1
        if "DTOH" in name.upper() or "D2H" in name.upper():
            copies.append(args["bytes"])
            if "cuda_argmax_detail::StoreIndex" not in previous:
                raise ValueError(f"Unexpected D2H after {previous}")
        if "stream_id" in args and not name.startswith("mc"):
            previous = name
    print(path, "argmax", indices, "D2H bytes", copies)
    if indices != tokens or copies != [8] * tokens:
        raise ValueError("Expected one 8-byte index read per generated token")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=Path, nargs="+", required=True)
    parser.add_argument("--captures", type=Path, nargs="+", required=True)
    parser.add_argument("--tokens", type=int, required=True)
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("tokens must be positive")
    for path in args.calls:
        audit_calls(path)
    for path in args.captures:
        audit_reads(path, args.tokens)
