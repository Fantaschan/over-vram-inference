"""Audit eight public paper tables offline. Usage: python -B public_check.py tables

Only the exported aggregates are available here. This checks arithmetic and
reported consistency, not the underlying tensors or the experiment hardware.
Times include only the stages identified by the experiment, as detailed in the
paper. Compare storage types only within the same input and GPU residency.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean


def require(test, message):
    if not test:
        raise ValueError(message)


def close(value, expected, label):
    # Export uses twelve significant figures.
    require(math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-8),
            f"{label} differs from the recomputed result ({value} vs {expected})")


def parse(value):
    if value in ("True", "False", ""):
        return {"True": True, "False": False, "": None}[value]
    try:
        n = float(value)
    except ValueError:
        return value
    require(math.isfinite(n) and n >= 0, "Invalid numeric field")
    return int(n) if n.is_integer() else n


def table(folder, name, keys, expected):
    rows = {}
    with (folder/(name+".csv")).open(encoding="utf-8-sig", newline="") as stream:
        for source in csv.DictReader(stream):
            row = {k: parse(v) for k, v in source.items()}
            key = tuple(row[k] for k in keys.split())
            require(key not in rows, f"Duplicate row in {name}")
            rows[key] = row
    require(len(rows) == expected, f"Incomplete table {name}")
    return rows


def kv(model, tokens):
    head_dim = {"Phi": 96, "Llama": 128}[model]
    return tokens * 32 * 2 * 32 * head_dim * 2 / 2**30


def prefill(folder):
    base = table(folder, "prefill_baselines", "model control", 7)
    primary = table(folder, "prefill_ssd", "model release hash_timing segments", 16)
    host = table(folder, "prefill_host", "model tokens segments store", 24)
    lengths = {"Phi": 46080, "Llama": 24576}
    hashes = {"Phi": 64, "Llama": 256}
    print("PREFILL | SSD medians, with inline hashing except for rows marked after")
    for (model, control), row in base.items():
        total = kv(model, lengths[model])
        require(row["tokens"] == lengths[model], "Unexpected baseline length")
        close(row["kv_gib"], total, "KV GiB")
        close(row["layer_mib"], total*1024/32, "Layer MiB")
        require(total + row["weights_gib"] > 16, "Weight and KV capacity")
        failed = control in {"native_cache", "tiled_cache"} or (model,control)==("Llama","native_no_cache")
        if failed:
            require(row["status"] == "oom" and 1 <= row["failed_layer"] <= 32 and row["seconds"] is None,
                    "Failed controls must not be counted as successful timings")
        else:
            require(row["status"] == "ok" and row["p1_top1_match"] is True, "Full attention control")
    for (model, release, timing, n), row in primary.items():
        total = kv(model, lengths[model])
        require(row["tokens"] == lengths[model] and row["method"] == ("P1" if n == 1 else "P2"),
                "Unexpected SSD method")
        require(release in ("layer", "pressure") and timing in ("inline", "after"), "SSD timing class")
        require((row["median_digest_s"] == 0) == (timing == "after"), "Hash timing")
        runs = 3 if (model,release,timing)==("Llama","pressure","inline") else 1
        require(row["runs"] == runs and row["matched_parts_per_run"] == hashes[model], "SSD coverage")
        require(row["min_s"] <= row["median_seconds"] <= row["max_s"], "Median outside range")
        if release == "layer":
            require(row["median_releases"] == n*32, "Layer release count")
        close(row["write_gib"], total, "SSD writes")
        close(row["read_gib"], total*(n-1)/2, "SSD reads")
    for model in lengths:
        for release in ("layer","pressure"):
            one, two = (primary[model,release,"inline",s] for s in (1,2))
            delta = two["median_alloc_mib"] - one["median_alloc_mib"]
            cost = 100*(two["median_seconds"]/one["median_seconds"] - 1)
            print(f"{model:5} {release:8} P2 two segments vs P1   {delta:+.1f} MiB   {cost:+.2f}% time")
    print("PREFILL | 16 GiB retest means, verification outside the timed interval")
    count = verified = exclusions = 0
    for (model, tokens, n, medium), row in host.items():
        total = kv(model, tokens)
        close(row["kv_gib"], total, "Host KV")
        require(row["method"] == ("P1" if n == 1 else "P2") and row["release"] == "pressure"
                and row["hash_timing"] == "after", "Host variant")
        if medium == "ram" and total > 16:
            require(row["status"] == "capacity_exclusion" and row["runs"] == 0 and
                    row["mean_prefill_s"] is None, "Capacity must be excluded before timing")
            exclusions += 1
            continue
        require(row["status"] == "ok" and row["runs"] == (1 if medium=="pool" else 2), "Host coverage")
        require(row["keep_layers"] == (8 if medium=="mixed" else 0), "Host residency")
        require(row["host_peak_gib"] <= row["host_after_verify_gib"] <= 16, "Host cap")
        require(row["matched_parts_per_run"] == hashes[model], "Host hash count")
        close(row["read_gib"], total*(n-1)/2, "Prefix reads")
        setup = row["mean_pool_setup_s"]
        require((setup > 0) == (medium=="pool"), "Pool setup")
        close(row["mean_including_setup_s"], row["mean_prefill_s"]+setup, "Setup plus prefill")
        count += row["runs"]
        verified += row["runs"]*row["matched_parts_per_run"]
        if medium == "ssd":
            alt = "mixed" if total>16 else "ram"
            disk = row["mean_prefill_s"]
            cpu = host[model,tokens,n,alt]["mean_prefill_s"]
            comparison = f"{model:5} {tokens} segments={n}  SSD {disk:.3f}s  {alt} {cpu:.3f}s"
            if total <= 16:
                pool = host[model,tokens,n,"pool"]["mean_including_setup_s"]
                comparison += f"  pool incl. setup {pool:.3f}s"
            print(comparison)
    require(sum(r["runs"] for r in primary.values())==24, "SSD run count")
    require((count, verified, exclusions)==(38, 6272, 2), "Host retest count")
    peak = max(r["host_after_verify_gib"] or 0 for r in host.values())
    print(f"24 original SSD trials, {count} host trials, {exclusions} exclusions, {verified} matched parts, {peak:.3f} GiB peak")


def decode(folder):
    perf = table(folder,"decode_performance","tokens store keep_layers method",10)
    numeric = table(folder,"decode_numerics","tokens comparison",6)
    controls = table(folder,"decode_controls","tokens",2)
    conditions = [(46080,"ssd",0),(46080,"ssd",8),(46080,"ram",8),(33792,"ssd",0),(33792,"ram",0)]
    print("P1 DECODE | single-step means, excluding prefill and slot setup")
    for n, medium, keep in conditions:
        a, b = (perf[n,medium,keep,m] for m in ("D1","D2"))
        total = kv("Phi", n)
        for row in (a,b):
            require(row["runs"]==2 and row["steps"]==row["greedy_matches"]==16, "Decode coverage")
            require(row["paired_host_peak_after_verify_gib"] <= 16, "Decode host cap")
            times = row["run1_mean_s"],row["run2_mean_s"]
            close(row["mean_s"], mean(times), "Mean step time")
            close(row["mean_s"], (row["first_s"]+7*row["following_s"])/8, "First plus following steps")
            close(row["mean_runs_steps_per_s"], mean(1/v for v in times), "Average of per-run speeds")
            close(row["mean_h2d_gib"], total*(32-keep)/32, "CPU to GPU transfer")
            close(row["mean_d2d_gib"], total*keep/32, "GPU copy")
            close(row["mean_ssd_gib"], row["mean_h2d_gib"] if medium=="ssd" else 0, "SSD transfer")
            close(row["history_workspace_mib"], total*1024/(32 if row["method"]=="D1" else 64), "History workspace")
            require(row["mean_s"] >= row["mean_read_s"]+row["mean_h2d_s"]+row["mean_d2d_s"], "Transfer times")
        close(a["paired_host_peak_after_verify_gib"], b["paired_host_peak_after_verify_gib"], "Pair host peak")
        saved = a["peak_alloc_mib"]-b["peak_alloc_mib"]
        difference = 100*(b["mean_s"]/a["mean_s"]-1)
        print(f"{n} {medium} GPU layers={keep}   D1 {a['mean_s']:.4f}s   D2 {b['mean_s']:.4f}s   "
              f"D2 time change {difference:+.3f}%   peak saving {saved:.1f} MiB")
        if medium=="ram":
            ratios = [perf[n,medium,keep,m]["mean_runs_steps_per_s"] /
                      perf[n,"ssd",keep,m]["mean_runs_steps_per_s"] for m in ("D1","D2")]
            print(f"  RAM / SSD speed, identical residency    D1 {ratios[0]:.3f}x   D2 {ratios[1]:.3f}x")
    for column in ("mean_ssd_gib","mean_h2d_gib"):
        print(f"  Total {column[5:]}    {sum(r[column]*r['steps'] for r in perf.values()):.3f}")
    print("P1 NUMERICS | repeated score elements vs native SDPA")
    comparisons = []
    for n in (46080,33792):
        ctrl = controls[n,]
        require(ctrl["layer_steps"] == 32*8 and ctrl["compared_elements"] == 32*8*32*96, "Control coverage")
        require(ctrl["matched_kernels"] == 3 and ctrl["matched_logits_and_tail"] is True, "Fixed-kernel control")
        require(ctrl["diagnostic_limit"] == 1e-4 and
                max(ctrl[k] for k in ("d1_d2_attn_max","d1_fp64_max","d2_fp64_max","log_z_max"))
                <= ctrl["diagnostic_limit"], "Local attention diagnostic")
        for label in ("D1_vs_SDPA","D2_vs_SDPA","D2_vs_D1"):
            row = numeric[n,label]
            runs = sum(r["runs"] for r in perf.values() if r["tokens"]==n and r["method"]==label[:2])
            require(runs==row["repeated_runs"] and row["steps_per_run"]==8, "Numerical weighting")
            require(row["abs_tol"]==0.125 and row["rel_tol"]==1/64, "Tolerance")
            require(row["greedy_equal"] is True and row["exact_tail"] is False, "Greedy and tail evidence")
            require(row["elements_per_run"]==8*32064 and row["over_per_run"]<=row["elements_per_run"], "Score count")
            for k in ("over","elements"):
                require(row[k+"_all_repeats"]==runs*row[k+"_per_run"], "Weighted score count")
            close(row["exceed_percent"],100*row["over_per_run"]/row["elements_per_run"],"Exceedance percent")
            if label.endswith("SDPA"):
                require(ctrl["min_reference_margin"] > 2*row["max_abs"], "Reference margin bound")
                comparisons.append(row)
    for suffix, caption in (("all_repeats","All observations"),("per_run","One copy per length and method")):
        over = sum(r["over_"+suffix] for r in comparisons)
        elements = sum(r["elements_"+suffix] for r in comparisons)
        print(f"  {caption}   {over:,} / {elements:,}   {100*over/elements:.2f}% above tolerance")
    matches = sum(r["greedy_matches"] for r in perf.values())
    checks = sum(r["layer_steps"] for r in controls.values())
    print(f"  {matches} greedy matches, {checks} local checks. Full score tolerance was not met.")



def combinations(folder):
    """Check paired aggregates. Each handoff supports two independent decoders."""
    h = table(folder, "prefill_handoff", "tokens backend keep", 5)
    paths = table(folder, "decode_combinations", "tokens backend keep mode", 10)
    perf = table(folder, "decode_performance", "tokens store keep_layers method", 10)
    errors = table(folder, "decode_numerics", "tokens comparison", 6)
    changes = []
    print("PAIRED | Mean prefill plus eight synchronized steps, peak allocated MiB")
    for (n, medium, keep), row in h.items():
        full = kv("Phi", n)
        outside = full*(32-keep)/32
        require(row["pairs"] == row["matched_first_scores"] == 2, "Prefill pairs")
        require(row["matched_kv_blocks"] == row["pairs"]*64, "Matched KV blocks")
        require(row["p2_prefix_reads"] == row["pairs"]*32, "P2 prefix fetch count")
        close(row["p2_pre_h2d_gib"], outside/2, "P2 external prefix")
        close(row["p2_pre_d2d_gib"], (full-outside)/2, "P2 resident prefix")
        close(row["p2_pre_ssd_read_gib"], outside/2 if medium=="ssd" else 0, "P2 disk prefix")
        close(row["p2_prefill_s"], row["p2_through_a_s"]+row["p2_after_a_s"], "P2 phase times")
        require(row["p2_after_a_s"] >= sum(row["p2_pre_"+f+"_s"] for f in ("read","h2d","d2d")),
                "P2 prefix transfer time")
        require(row["p2_pre_peak_mib"] >= row["p2_a_peak_mib"], "P2 prefill peak")
        peaks = [row[f"p2_round{i}_host_peak_gib"] for i in (1,2)]
        counts = [row[f"p2_round{i}_limit_events"] for i in (1,2)]
        require(0 < min(peaks) <= max(peaks) == row["p2_host_peak_gib"] <= 16, "P2 host cap")
        require(row["p2_final_limit_events"] == sum(counts) >= row["p2_pre_limit_events"],
                "Cumulative limit event counts")
        require(row["p2_swap_peak_bytes"] == row["p2_oom"] == row["p2_oom_kill"] ==
                row["p2_cuda_warnings"] == 0, "P2 operational checks")
        if (n, medium, keep) == (46080, "ram", 8):
            require(peaks[0] == 16 and peaks[1] < 16 and counts == [5591,0] and
                    row["p2_pre_limit_events"] == 4284, "Measured pressure at the 16 GiB limit")
        else:
            require(counts == [0,0], "Unexpected host pressure")
        for mode in ("d1","d2"):
            r = paths[n,medium,keep,mode]
            p1 = perf[n,medium,keep,mode.upper()]
            diag = errors[n,mode.upper()+"_vs_SDPA"]
            require(r["pairs"] == row["pairs"] == r["matched_tail_pairs"], "Paired histories")
            require(r["matched_score_steps"] == r["greedy_matches_per_schedule"] == r["pairs"]*8,
                    "Byte-identical score steps and greedy agreement per schedule")
            for field in ("over","elements"):
                require(r[field+"_per_schedule"] == r["pairs"]*diag[field+"_per_run"],
                        "Paired error counts")
            close(row["p1_host_peak_gib"], p1["paired_host_peak_after_verify_gib"], "P1 host peak")
            close(r["p1_step_s"], p1["mean_s"], "P1 mean time")
            close(r["p1_decode_peak_mib"], p1["peak_alloc_mib"], "P1 decode allocation")
            close(r["p2_decode_peak_mib"], r["p1_decode_peak_mib"], "Unchanged decode peak")
            for p in ("p1_", "p2_"):
                close(r[p+"prefill_s"], row[p+"prefill_s"], "Shared prefill")
                times = [r[p+f"round{i}_step_s"] for i in (1,2)]
                require(min(times) > 0, "Step duration")
                close(r[p+"step_s"], mean(times), "Two-round mean")
                close(r[p+"tps"], mean(1/t for t in times), "Mean of both rates")
                close(r[p+"decode_s"], 8*r[p+"step_s"], "Decode time")
                close(r[p+"decode_s"], r[p+"first_s"]+7*r[p+"following_s"], "First plus seven steps")
                close(r[p+"combined_s"], r[p+"prefill_s"]+r[p+"decode_s"], "Combined time")
                close(r[p+"combined_peak_mib"], max(row[p+"pre_peak_mib"],r[p+"decode_peak_mib"]),
                      "Peak across sequential stages")
                close(r[p+"step_h2d_gib"], outside, "Step host transfer")
                close(r[p+"step_d2d_gib"], full-outside, "Step device copy")
                close(r[p+"step_ssd_gib"], outside if medium=="ssd" else 0, "Step file read")
                require(r[p+"step_s"] >= sum(r[p+"step_"+f+"_s"] for f in ("read","h2d","d2d")),
                        "Step transfer time")
            changes.append(100*(r["p2_combined_s"]/r["p1_combined_s"]-1))
            print(f"{n} {medium} GPU layers={keep} {mode}  P1 / P2 "
                  f"{r['p1_combined_s']:.2f} / {r['p2_combined_s']:.2f} s  "
                  f"{r['p1_combined_peak_mib']:.1f} / {r['p2_combined_peak_mib']:.1f} MiB")
    print(f"Combined time change {min(changes):+.2f}% to {max(changes):+.2f}%")
    print("P2 host peaks reached 16 GiB once. Limit events are not OOM kills.")
    print("Matched KV blocks", sum(row["matched_kv_blocks"] for row in h.values()),
          "matching tail pairs", sum(r["matched_tail_pairs"] for r in paths.values()),
          "matching score steps", sum(r["matched_score_steps"] for r in paths.values()))
    for route, field in (("ssd", "ssd_read"), ("h2d","h2d"), ("d2d","d2d")):
        extra = sum(r["pairs"]*r["p2_pre_"+field+"_gib"] for r in h.values())
        total = sum(r["pairs"]*8*r["p2_step_"+route+"_gib"] for r in paths.values())
        print(f"  {route} GiB   P2 prefix {extra:.9g}   decode per schedule {total:g}")
    matches, over, elements = [2*sum(r[k+"_per_schedule"] for r in paths.values())
                               for k in ("greedy_matches","over","elements")]
    print(f"P1 + P2 totals   {matches} greedy matches   {over:,} / {elements:,} "
          f"({100*over/elements:.2f}%) above tolerance, including repeated scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    prefill(args.tables)
    decode(args.tables)
    combinations(args.tables)
    print("Public aggregate checks passed. These checks do not rerun the models.")
