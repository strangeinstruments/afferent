#!/usr/bin/env python3
"""Run Afferent across 5 real/controlled Kilburn recordings and compare against
conventional aggregate page-fault / write-rate statistics."""
import json
import os
from dataclasses import asdict
from afferent import process_tape, load_kbtape

KILBURN = "/home/brack/.gemini/antigravity/scratch/kilburn"
WORKLOADS = [
    ("Constant/Repetitive", f"{KILBURN}/docs/reality/cf_tapes/constant.kbtape"),
    ("Controlled (4-phase)", f"{KILBURN}/docs/reality/workloads/controlled.kbtape"),
    ("Editor (nvim)", f"{KILBURN}/docs/reality/workloads/editor.kbtape"),
    ("Compiler (cc1plus)", f"{KILBURN}/docs/reality/workloads/compiler.kbtape"),
    ("LLM (SmolLM2-135M)", f"{KILBURN}/docs/release/llm_smollm2.kbtape"),
]

print(f"{'WORKLOAD':<22} {'FRAMES':>6} {'EVENTS':>6} {'REDUC%':>7} {'PROC_ms':>7}  EVENT BREAKDOWN")
print("-" * 98)

all_out = {}
for label, path in WORKLOADS:
    summary, events = process_tape(path)
    all_out[label] = {"summary": summary, "events": [asdict(e) for e in events]}
    bd = ", ".join(f"{k}:{v}" for k, v in sorted(summary["event_counts"].items()))
    print(f"{label:<22} {summary['frames']:>6} {summary['events']:>6} {summary['reduction_pct']:>6.1f}% "
          f"{summary['process_ms']:>7.2f}  {bd}")

# Print the key qualitative distinction on Controlled (Phase 1 -> Phase 2 -> Phase 3 -> Idle)
print("\n=== Controlled 4-Phase Event Stream (compare flat dirty_pages ~96 vs real regime shifts!) ===")
for e in all_out["Controlled (4-phase)"]["events"]:
    print(f"  f={e['frame']:>3} t={e['t_sec']:>5.2f}s  {e['kind']:<14} sal={e['salience']:.2f} unc={e['uncertainty']:.2f}  "
          f"ev={json.dumps(e['evidence'])}")

print("\n=== SmolLM2-135M Event Stream (idle -> load -> idle -> prefill -> token-gen -> idle) ===")
for e in all_out["LLM (SmolLM2-135M)"]["events"]:
    print(f"  f={e['frame']:>3} t={e['t_sec']:>5.2f}s  {e['kind']:<14} sal={e['salience']:.2f} unc={e['uncertainty']:.2f}  "
          f"ev={json.dumps(e['evidence'])}")

with open("demo_events.json", "w") as f:
    json.dump(all_out, f, indent=2)
