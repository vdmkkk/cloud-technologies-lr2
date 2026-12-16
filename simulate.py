from bisect import bisect_right
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import jpype
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import simpy


ROOT = Path(__file__).resolve().parent
SEED = 74
SCENARIOS = ("stable", "churn", "mass")


def rng(stream):
    return np.random.default_rng(np.random.SeedSequence([SEED, stream]))


def ids(category, size):
    return [hashlib.sha1(f"{SEED}/{category}/{i}".encode()).hexdigest() for i in range(size)]


def topology(n, random):
    edges = {}
    for node in range(n):
        peers = [(node + step) % n for step in (1, 17)]
        peers.extend(random.integers(n, size=2))
        for peer in peers:
            if peer != node:
                edge = tuple(sorted((node, int(peer))))
                if edge not in edges:
                    edges[edge] = float(random.uniform(0.001, 0.004))
    a, b = np.array(list(edges)).T
    weights = list(edges.values())
    graph = csr_matrix((weights + weights, (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    distances = shortest_path(graph, method="D", directed=False)
    if not np.allclose(distances, distances.T) or not np.isfinite(distances).all():
        raise ValueError("The underlay must be connected and undirected")
    return distances, edges


class Availability:
    def __init__(self, cfg, scenario):
        n = cfg["nodes"]
        end = cfg["duration_s"] + cfg["timeout_s"]
        self.off = [[] for _ in range(n)]
        random = rng(2 + SCENARIOS.index(scenario))
        fraction = cfg["outage_fraction"]
        if scenario == "churn":
            mean_up = cfg["churn_mean_up_s"]
            mean_down = mean_up * fraction / (1 - fraction)
            for intervals in self.off:
                if random.random() < fraction:
                    t = 0.0
                else:
                    t = float(random.exponential(mean_up))
                while t <= end:
                    resume = t + float(random.exponential(mean_down))
                    intervals.append((t, resume))
                    t = resume + float(random.exponential(mean_up))
        if scenario != "stable":
            t = cfg["mass_start_s"] if scenario == "mass" else cfg["churn_shock_s"]
            active = [node for node, intervals in enumerate(self.off)
                      if all(not (a <= t < b) for a, b in intervals)]
            participants = random.choice(active, size=round(n * fraction), replace=False)
            for node in participants:
                duration = random.uniform(cfg["mass_min_down_s"], cfg["mass_max_down_s"])
                merged = []
                for start, finish in sorted([*self.off[node], (t, t + float(duration))]):
                    if merged and start <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(finish, merged[-1][1]))
                    else:
                        merged.append((start, finish))
                self.off[node] = merged
        self.changes = [tuple(x for interval in intervals for x in interval) for intervals in self.off]
        width = max(map(len, self.changes))
        self.matrix = np.full((n, width), np.inf)
        for node, change in enumerate(self.changes):
            self.matrix[node, :len(change)] = change

    def up(self, node, t):
        return bisect_right(self.changes[node], t) % 2 == 0

    def next_down(self, node, t):
        switch = self.changes[node]
        index = bisect_right(switch, t)
        if index % 2:
            return t
        return switch[index] if index < len(switch) else np.inf

    def up_many(self, nodes, times):
        passed = np.count_nonzero(self.matrix[nodes] <= np.asarray(times)[..., None], axis=-1)
        return passed % 2 == 0

    def exposure(self, left, right):
        offline = sum(max(0, min(b, right) - max(a, left)) for intervals in self.off for a, b in intervals)
        return len(self.off) * (right - left) - offline


def adapter_type():
    build = ROOT / ".build"
    build.mkdir(exist_ok=True)
    jar = ROOT / "overlayweaver.jar"
    compiler = shutil.which("javac")
    if compiler is None:
        raise RuntimeError("JDK 17+ is required on PATH")
    java = Path(compiler).with_name("java.exe" if os.name == "nt" else "java")
    properties = subprocess.run([str(java), "-XshowSettings:properties", "-version"],
                                capture_output=True, text=True, check=True).stderr
    home = re.search(r"(?m)^\s*java\.home\s*=\s*(.+)$", properties)
    if home is None:
        raise RuntimeError(f"Unable to locate the JVM for {compiler}")
    os.environ["JAVA_HOME"] = home.group(1).strip()
    subprocess.run([compiler, "--release", "17", "-encoding", "UTF-8", "-cp", str(jar), "-d", str(build),
                    str(ROOT / "TapestryAdapter.java")], check=True)
    logging_config = build / "logging.properties"
    logging_config.write_text("handlers=java.util.logging.ConsoleHandler\n.level=SEVERE\n", encoding="ascii")
    jpype.startJVM("--add-exports=java.xml/com.sun.org.apache.bcel.internal.classfile=ALL-UNNAMED",
                   f"-Djava.util.logging.config.file={logging_config}", classpath=[str(jar), str(build)])
    return jpype.JClass("TapestryAdapter")


def new_overlay(adapter, cfg, order):
    overlay = adapter(ids("node", cfg["nodes"]), ids("key", cfg["keys"]))
    for node, peers in enumerate(order):
        overlay.learn(node, peers.tolist())
    return overlay


def query_schedule(cfg, source_choices, keys, jitter, availability):
    active_sources = []
    for index, candidates in enumerate(source_choices):
        t = float((index + jitter[index]) * cfg["duration_s"] / len(keys))
        for node in candidates:
            if availability.up(int(node), t):
                active_sources.append(int(node))
                break
        else:
            for node in range(cfg["nodes"]):
                if availability.up(node, t):
                    active_sources.append(node)
                    break
            else:
                raise ValueError(f"No live sources at t={t}")
    return [((index + float(jitter[index])) * cfg["duration_s"] / len(keys), src, int(key))
            for index, (src, key) in enumerate(zip(active_sources, keys))]


class Run:
    def __init__(self, cfg, scenario, algorithm, d, trace, roots, overlay=None):
        self.cfg, self.scenario, self.algorithm = cfg, scenario, algorithm
        self.d, self.trace, self.roots, self.overlay = d, trace, roots, overlay
        self.env = simpy.Environment()
        self.rows, self.samples = [], []
        width = cfg["sample_s"]
        self.maintenance = np.zeros(cfg["duration_s"] // width, dtype=np.int64)
        self.offsets = np.arange(1, cfg["nodes"])
        self.slots = np.arange(cfg["nodes"] - 1) * cfg["probe_slot_s"]

    def maintain(self, node, phase, random):
        yield self.env.timeout(phase)
        period = self.cfg["maintenance_period_s"]
        duration = self.cfg["duration_s"]
        while self.env.now < duration:
            t = self.env.now
            if self.trace.up(node, t):
                contacts = self.overlay.entries(node)
                if len(contacts):
                    peer = int(contacts[random.integers(len(contacts))])
                    self.count_service(t)
                    delay = self.d[node, peer]
                    yield self.env.timeout(delay)
                    if self.trace.up(peer, self.env.now):
                        self.overlay.learn(peer, [node])
                        shared = self.overlay.entries(peer)
                        self.count_service(self.env.now)
                        yield self.env.timeout(delay)
                        if self.env.now < self.trace.next_down(node, t):
                            self.overlay.learn(node, shared)
                    elif self.env.now < self.trace.next_down(node, t):
                        yield self.env.timeout(self.cfg["tapestry_retry_s"] - delay)
                        if self.env.now < self.trace.next_down(node, t):
                            self.overlay.forget(node, peer)
            yield self.env.timeout(t + period - self.env.now)

    def count_service(self, t):
        if t < self.cfg["duration_s"]:
            self.maintenance[int(t // self.cfg["sample_s"])] += 1

    def sample(self):
        width = self.cfg["sample_s"]
        for t in range(0, self.cfg["duration_s"], width):
            yield self.env.timeout(t - self.env.now)
            live = self.trace.up_many(np.arange(self.cfg["nodes"]), t)
            sizes = np.asarray(self.overlay.sizes()) if self.overlay is not None else np.zeros(len(live))
            self.samples.append((t, int(live.sum()), int(sizes[live].sum())))

    def ping(self, source, owner, start):
        if source == owner:
            return True, 0, 0, 0.0, "ok"
        n = self.cfg["nodes"]
        destination_slot = (owner - source - 1) % n
        slot = self.cfg["probe_slot_s"]
        cutoff = min(start + self.cfg["timeout_s"], self.trace.next_down(source, start))
        send_at = start + self.slots
        steps = int(np.searchsorted(send_at, cutoff, side="left"))
        receive_at = start + self.slots[destination_slot] + self.d[source, owner]
        answer_at = receive_at + self.d[source, owner]
        success = destination_slot < steps and self.trace.up(owner, receive_at) and answer_at < cutoff
        if success:
            steps = destination_slot + 1
        peers = (source + self.offsets[:steps]) % n
        replies = np.count_nonzero(self.trace.up_many(peers, send_at[:steps] + self.d[source, peers]))
        elapsed = (answer_at - start if success else min(cutoff - start, slot * (n - 1)))
        failure = "source_offline" if cutoff < start + min(self.cfg["timeout_s"], slot * (n - 1)) else "no_pong"
        return success, int(success), steps + int(replies), elapsed, "ok" if success else failure

    def tapestry(self, source, key, owner, start):
        current = source
        visited = {source}
        hops = messages = 0
        cutoff = min(start + self.cfg["timeout_s"], self.trace.next_down(source, start))
        for _ in range(self.cfg["tapestry_hop_limit"] + 1):
            if current == owner:
                if current != source:
                    messages += 1
                    yield self.env.timeout(min(self.d[current, source], cutoff - self.env.now))
                ok = self.env.now < cutoff
                return ok, hops, messages, self.env.now - start, "ok" if ok else "source_offline"
            if hops == self.cfg["tapestry_hop_limit"]:
                break
            candidates = self.overlay.candidates(current, key, self.cfg["tapestry_candidate_limit"])
            forwarded = False
            for candidate in candidates:
                peer = int(candidate)
                if peer == current:
                    break
                if peer in visited:
                    continue
                sent_at = self.env.now
                messages += 1
                delay = self.d[current, peer]
                local_cutoff = min(cutoff, self.trace.next_down(current, sent_at))
                arrived = sent_at + delay
                if arrived >= cutoff:
                    yield self.env.timeout(cutoff - sent_at)
                    return False, hops, messages, self.env.now - start, "source_offline"
                yield self.env.timeout(delay)
                if self.trace.up(peer, arrived):
                    current = peer
                    visited.add(peer)
                    hops += 1
                    forwarded = True
                    break
                retry_at = min(local_cutoff, sent_at + self.cfg["tapestry_retry_s"])
                if retry_at <= self.env.now:
                    return False, hops, messages, self.env.now - start, "relay_offline"
                yield self.env.timeout(retry_at - self.env.now)
                if self.env.now >= local_cutoff:
                    return False, hops, messages, self.env.now - start, "relay_offline"
                self.overlay.forget(current, peer)
            if not forwarded:
                return False, hops, messages, self.env.now - start, "no_route"
        return False, hops, messages, self.env.now - start, "hop_limit"

    def lookup(self, number, t, source, key):
        yield self.env.timeout(t)
        owner = self.roots[key]
        if self.overlay is None:
            success, hops, messages, elapsed, reason = self.ping(source, owner, t)
            yield self.env.timeout(elapsed)
        else:
            success, hops, messages, elapsed, reason = yield from self.tapestry(source, key, owner, t)
        self.rows.append((self.scenario, self.algorithm, number, f"{t:.9f}", source, key, owner,
                          int(success), hops, f"{elapsed * 1000:.6f}", messages, reason))

    def execute(self, schedule):
        self.env.process(self.sample())
        if self.overlay is not None and self.scenario != "stable":
            random = rng(22 + SCENARIOS.index(self.scenario))
            for node in range(self.cfg["nodes"]):
                phase = float(random.uniform(0, self.cfg["maintenance_period_s"]))
                self.env.process(self.maintain(node, phase, rng(1000 + node)))
        for ix, (t, src, key) in enumerate(schedule):
            self.env.process(self.lookup(ix, t, src, key))
        self.env.run()
        if len(self.rows) != len(schedule):
            raise RuntimeError("Incomplete simulation")
        self.rows.sort(key=lambda row: row[2])
        windows = []
        for i, (t, live, size) in enumerate(self.samples):
            active_time = self.trace.exposure(t, t + self.cfg["sample_s"])
            windows.append((self.scenario, self.algorithm, t, live, size, self.maintenance[i], active_time))
        return self.rows, windows


def write_rows(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns.split())
        writer.writerows(rows)


def main():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    output = ROOT / "results"
    output.mkdir(parents=True, exist_ok=True)
    (output / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    n = cfg["nodes"]
    d, edges = topology(n, rng(0))
    if 2 * d.max() >= cfg["probe_slot_s"] or d.max() >= cfg["tapestry_retry_s"]:
        raise ValueError("Probe slot or retry interval is shorter than the network delay")
    write_rows(output / "links.csv", "node_a node_b delay_ms",
               ((a, b, weight * 1000) for (a, b), weight in edges.items()))
    order = np.argsort(d, axis=1, kind="stable")[:, 1:]
    adapter = adapter_type()
    initial = new_overlay(adapter, cfg, order)
    roots = [int(initial.root(key % n, key)) for key in range(cfg["keys"])]
    for key, owner in enumerate(roots):
        for start in ((key + n // 3) % n, (key + 2 * n // 3) % n):
            if int(initial.root(start, key)) != owner:
                raise ValueError(f"Inconsistent surrogate mapping for key {key}")
    write_rows(output / "keys.csv", "key owner", enumerate(roots))
    random = rng(1)
    keys = random.integers(cfg["keys"], size=cfg["lookups"])
    jitter = random.random(cfg["lookups"])
    sources = random.integers(n, size=(cfg["lookups"], 16))
    all_rows, all_windows, all_outages = [], [], []
    for scenario in SCENARIOS:
        trace = Availability(cfg, scenario)
        schedule = query_schedule(cfg, sources, keys, jitter, trace)
        all_outages.extend((scenario, node, a, b) for node, intervals in enumerate(trace.off) for a, b in intervals)
        for algorithm in ("tapestry", "ping-pong"):
            overlay = None
            if algorithm == "tapestry":
                overlay = initial if scenario == "stable" else new_overlay(adapter, cfg, order)
            run = Run(cfg, scenario, algorithm, d, trace, roots, overlay)
            rows, windows = run.execute(schedule)
            all_rows.extend(rows)
            all_windows.extend(windows)
    write_rows(output / "lookups.csv",
               "scenario algorithm lookup started_s source key owner success hops latency_ms messages reason", all_rows)
    write_rows(output / "windows.csv",
               "scenario algorithm t_s active_nodes routing_entries maintenance_messages active_node_s", all_windows)
    write_rows(output / "outages.csv", "scenario node down_s up_s", all_outages)


if __name__ == "__main__":
    main()
