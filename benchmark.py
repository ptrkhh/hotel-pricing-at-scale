"""
Load-testing tool for the pricing service.

Two modes:

  closed-loop (original, unchanged behaviour) -- N in-flight threads, each firing
  the next request as soon as the previous one returns:

      python benchmark.py --url http://localhost:5001/price --concurrency 10 --requests 50 --items 250

  open-loop (--rate) -- arrivals on an absolute monotonic schedule, so a slow
  server produces queue growth instead of silently throttling the client. This is
  the mode that can support a target-load claim:

      python benchmark.py --url http://localhost:5001/price --rate 300 --duration 300 --deadline-ms 30

Open-loop models what the search caller actually does: start a monotonic deadline
at the scheduled arrival, make ONE attempt (no retry inside the budget), validate
the body before trusting it, and price locally at the default markup on any
failure. Latency is reported from the scheduled arrival, not from send time, and
client scheduling lag is reported separately so client saturation cannot be
mistaken for server latency.
"""
import argparse
import asyncio
import concurrent.futures
import json
import math
import random
import time

import httpx

MARKUP_MIN, MARKUP_MAX = 0.08, 0.25
JSON_HEADERS = {"content-type": "application/json"}
MAX_CONNECTIONS = 100   # open-loop client pool; pool wait counts against the deadline
FALLBACK_MARKUP = 0.15  # markup the caller applies locally when pricing fails


def build_payload(n_items):
    """The original script's payload, byte for byte: 250 items over 4 star ratings."""
    random.seed(0)
    items = [
        {
            "inventory_id": f"INV{i:05d}",
            "star_rating": random.choice([2, 3, 4, 5]),
            "base_fare_usd": round(random.uniform(60, 250), 2),
        }
        for i in range(n_items)
    ]
    return {
        "context": {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 5},
        "items": items,
    }


def one_request(client, url, payload, timeout):
    t0 = time.perf_counter()
    try:
        r = client.post(url, json=payload, timeout=timeout)
        ok = r.status_code == 200
    except Exception:
        ok = False
    return (time.perf_counter() - t0) * 1000, ok


def percentile(sorted_list, p):
    if not sorted_list:
        return float("nan")
    idx = min(int(len(sorted_list) * p), len(sorted_list) - 1)
    return sorted_list[idx]


# --- open-loop client policy -------------------------------------------------

def validate_prices(data, items):
    """Reason string if the body is not trustworthy, else None.

    A 200 is not enough to trust a pricing response: the caller puts these numbers
    in front of a customer, so shape, cardinality, ID order (duplicates included),
    finiteness and markup bounds are all checked before use.
    """
    if not isinstance(data, dict):
        return "not_object"
    prices = data.get("prices")
    if not isinstance(prices, list):
        return "no_prices"
    if len(prices) != len(items):
        return "wrong_count"
    for got, item in zip(prices, items):
        if not isinstance(got, dict) or got.get("inventory_id") != item["inventory_id"]:
            return "id_mismatch"
        values = (got.get("markup"), got.get("price_usd"), got.get("expected_revenue"))
        for v in values:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                return "non_numeric"
        # never show a customer a markup outside policy, whatever the server says
        if not MARKUP_MIN <= values[0] <= MARKUP_MAX:
            return "markup_out_of_range"
    return None


def local_fallback(items, markup):
    """What the caller shows when pricing is late, broken, or untrustworthy.

    The service has no fallback of its own -- it 500s and the caller decides. This
    deliberately does not import numpy to reproduce the server's half-cent rounding:
    an approximate price now beats an exact one after the deadline.
    """
    return [
        {
            "inventory_id": i["inventory_id"],
            "markup": markup,
            "price_usd": round(i["base_fare_usd"] * (1 + markup), 2),
            "expected_revenue": 0.0,
        }
        for i in items
    ]


def arrival_schedule(rate, duration):
    """Offsets from t0. Absolute, so a slow tick never shifts every later arrival."""
    return [i / rate for i in range(int(round(rate * duration)))]


async def attempt(client, url, body, items, due, deadline_s, markup, out):
    """One search's pricing step: single try, hard deadline, local fallback on failure."""
    sent = time.monotonic()
    lag = sent - due
    remaining = due + deadline_s - sent
    reason = None

    if remaining <= 0:
        reason = "client_lag"  # generator fell behind; not a server verdict
    else:
        try:
            r = await client.post(url, content=body, headers=JSON_HEADERS, timeout=remaining)
            if r.status_code != 200:
                reason = f"http_{r.status_code}"  # incl. the 500 a scoring failure now returns
            else:
                try:
                    data = r.json()
                except ValueError:
                    reason = "bad_json"
                else:
                    reason = validate_prices(data, items)
        except httpx.TimeoutException:
            reason = "timeout"
        except Exception:
            reason = "transport"

    if reason:
        local_fallback(items, markup)  # measured: the caller pays this before responding
    out.append(((time.monotonic() - due) * 1000, lag * 1000, reason))


async def open_loop(args, payload):
    body = json.dumps(payload).encode()
    items = payload["items"]
    deadline_s = args.deadline_ms / 1000
    limits = httpx.Limits(max_connections=MAX_CONNECTIONS,
                          max_keepalive_connections=MAX_CONNECTIONS)
    results, tasks = [], []

    async with httpx.AsyncClient(limits=limits, timeout=None) as client:
        # One discarded request first. httpx builds its SSL context and transport
        # lazily, which blocks the event loop for ~200 ms on first use; without this
        # the opening arrivals queue behind it and the lag is charged to the server.
        try:
            await client.post(args.url, content=body, headers=JSON_HEADERS, timeout=30.0)
        except Exception:
            pass  # a dead server is the measured run's problem to report, not warm-up's

        t0 = time.monotonic()
        for offset in arrival_schedule(args.rate, args.duration):
            delay = t0 + offset - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(
                attempt(client, args.url, body, items, t0 + offset, deadline_s,
                        FALLBACK_MARKUP, results)))
        await asyncio.gather(*tasks)
        elapsed = time.monotonic() - t0
    return results, elapsed


def merge_runs(paths):
    """Combine per-arrival records from parallel client processes.

    Percentiles are recomputed over the pooled records; the reported target rate
    is the sum of the shards, since each shard drove part of one arrival stream.
    """
    cfg, results, elapsed = None, [], 0.0
    for path in paths:
        with open(path) as fh:
            header = json.loads(fh.readline())
            shard = header["config"]
            if cfg is None:
                cfg = dict(shard)
            else:
                cfg["rate"] += shard["rate"]
            elapsed = max(elapsed, header["elapsed"])
            results.extend(json.loads(line) for line in fh)
    return cfg, results, elapsed


def report_open_loop(cfg, results, elapsed):
    n = len(results)
    e2e = sorted(r[0] for r in results)
    lag = sorted(r[1] for r in results)
    failures = [r[2] for r in results if r[2]]

    print(f"Open-loop: target {cfg['rate']:.1f} req/s for {cfg['duration']:.0f}s "
          f"({n} arrivals)  Items/request: {cfg['items']}  "
          f"Caller deadline: {cfg['deadline_ms']:.0f} ms")
    print(f"Wall time: {elapsed:.2f}s  Arrival rate achieved: {n / elapsed:.2f} req/s")
    print(f"Served by model: {n - len(failures)} ({(n - len(failures)) / n:.2%})  "
          f"Local fallback: {len(failures)} ({len(failures) / n:.2%})")
    if failures:
        print(f"Local fallback reasons: {json.dumps({r: failures.count(r) for r in sorted(set(failures))})}")
    print(f"E2E from scheduled arrival (ms), p50: {percentile(e2e, 0.50):.1f}  "
          f"p95: {percentile(e2e, 0.95):.1f}  p99: {percentile(e2e, 0.99):.1f}  max: {e2e[-1]:.1f}")
    print(f"Client scheduling lag (ms), p50: {percentile(lag, 0.50):.1f}  "
          f"p95: {percentile(lag, 0.95):.1f}  p99: {percentile(lag, 0.99):.1f}  max: {lag[-1]:.1f}")


def report_closed_loop(args, results, elapsed):
    latencies = sorted(r[0] for r in results)
    errors = sum(1 for r in results if not r[1])
    print(f"Requests: {args.requests}  Concurrency: {args.concurrency}  Items/request: {args.items}")
    print(f"Wall time: {elapsed:.2f}s  Throughput: {args.requests / elapsed:.2f} req/s")
    print(f"Errors: {errors}")
    print(f"Latency (ms), p50: {percentile(latencies, 0.50):.1f}  "
          f"p95: {percentile(latencies, 0.95):.1f}  "
          f"p99: {percentile(latencies, 0.99):.1f}  "
          f"max: {latencies[-1]:.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:5001/price")
    parser.add_argument("--concurrency", type=int, default=25,
                        help="closed-loop only: in-flight requests. NOTE: this is a threaded "
                             "Python client, past a few dozen it can bottleneck on the client "
                             "itself (GIL), so for heavy load testing prefer --rate or a "
                             "dedicated tool (locust/wrk/k6).")
    parser.add_argument("--requests", type=int, default=200,
                        help="closed-loop only: total requests. Keep this in the hundreds, with "
                             "only ~50 the p99 reading is essentially the single worst sample.")
    parser.add_argument("--items", type=int, default=250, help="inventory items priced per request (25 hotels x 10 inventories)")
    parser.add_argument("--timeout", type=float, default=30.0, help="closed-loop only: request timeout (s)")
    parser.add_argument("--rate", type=float, default=None,
                        help="switch to open-loop: arrivals per second on a fixed schedule")
    parser.add_argument("--duration", type=float, default=60.0, help="open-loop only: seconds of arrivals")
    parser.add_argument("--deadline-ms", type=float, default=30.0,
                        help="open-loop only: caller budget per search, measured from the "
                             "scheduled arrival. One attempt, no retry.")
    parser.add_argument("--out", help="open-loop only: write raw per-arrival records as JSONL")
    parser.add_argument("--merge", nargs="+", metavar="JSONL",
                        help="merge --out files from parallel client processes into one report. "
                             "One Python client saturates well below the target rate, so a "
                             "single-process p99 measures the client, not the service.")
    args = parser.parse_args()

    if args.merge:
        cfg, results, elapsed = merge_runs(args.merge)
        report_open_loop(cfg, results, elapsed)
        return

    payload = build_payload(args.items)

    if args.rate:
        results, elapsed = asyncio.run(open_loop(args, payload))
        cfg = {"rate": args.rate, "duration": args.duration, "items": args.items,
               "deadline_ms": args.deadline_ms}
        if args.out:
            with open(args.out, "w") as fh:
                fh.write(json.dumps({"config": cfg, "elapsed": elapsed}) + "\n")
                for r in results:
                    fh.write(json.dumps(r) + "\n")
        report_open_loop(cfg, results, elapsed)
        return

    t_start = time.perf_counter()
    # One shared client: httpx builds its transport per Client, and a fresh one per
    # request costs ~50x the handler time it is supposed to be measuring.
    with httpx.Client() as client, \
            concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(
            ex.map(lambda _: one_request(client, args.url, payload, args.timeout),
                   range(args.requests))
        )
    report_closed_loop(args, results, time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
