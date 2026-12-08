import argparse
import bisect
import json
import math
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import chain
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent
SCENARIOS = ("stable", "churn", "shock")
ALGORITHMS = ("pastry", "pingpong")
ALG_NAMES = {"pastry": "Pastry", "pingpong": "Ping-pong"}
SHORT_NAMES = {"stable": "Стабильная", "churn": "Смена узлов", "shock": "Массовый отказ"}
ALG_COLORS = {"pastry": "#087B77", "pingpong": "#A94E2C"}
EXPERIMENT_TITLES = {
    "stable": "Эксперимент 1. Стабильная сеть без отказов",
    "churn": "Эксперимент 2. Сеть с периодическими отказами",
    "shock": "Эксперимент 3. Массовый отказ в середине моделирования"}
GROUPS = ["scenario", "algorithm"]
LOOKUP_FIELDS = ("scenario", "seed", "algorithm", "request_id", "t_s", "source",
                 "key", "owner", "success", "hops", "latency_ms", "messages", "reason",
                 "owner_up_start", "owner_up_end")
INTERVAL_FIELDS = ("scenario", "seed", "algorithm", "t_s", "duration_s", "online_nodes",
                   "state_per_node", "maintenance_messages", "state_sq_per_node", "online_node_seconds")
EVENT_FIELDS = ("scenario", "seed", "t_s", "action", "count", "node_indices")

PLOT_METRICS = (
    ("hops_mean", "Хопы на успешный поиск", "Среднее число хопов на успешный поиск"),
    ("latency_ms_mean", "Задержка успешного поиска, мс", "Средняя задержка успешного поиска, мс"),
    ("messages_mean", "Сообщения на успешный поиск", "Среднее число сообщений на успешный поиск"),
    ("state_mean", "Записи на активный узел", "Размер таблицы, записей на активный узел"),
    ("success_pct", "Успешные поиски, %", "Успешные запросы, %"),
    ("maintenance_per_node_min", "Поддержка, сообщ./(узел·мин)", "Служебные сообщения на активный узел в минуту"),
    ("recovery_s_mean", "Среднее время восстановления, с", "Время восстановления после ухода, с"),
)

STATUS_MARKERS = (("right_censored", "^", "Порог не достигнут"), ("no_detected_drop", "x", "Без падения успешности"))
TICK_STEPS = [1, 2, 2.5, 5, 10]

def random_stream(seed, channel):
    return np.random.default_rng(np.random.SeedSequence([seed, channel]))

class Network:
    def __init__(self, cfg, seed, scenario):
        self.n = cfg["nodes"]
        self.bits, self.digit = cfg["id_bits"],cfg["digit_bits"]
        self.space = 1 << self.bits
        self.timeout_ms, self.deadline_ms = cfg["peer_timeout_ms"], cfg["lookup_deadline_ms"]
        rng = random_stream(seed, 1)
        self.ids = np.sort(rng.choice(self.space,self.n, replace=False)).astype(np.int64)
        self.id_list = self.ids.tolist()
        self.left_gap = (self.ids - np.roll(self.ids, 1)) % self.space
        self.right_gap = (np.roll(self.ids, -1) - self.ids)% self.space
        coords = rng.random((self.n, 2))
        dif = coords[:, None, :] - coords[None, :, :]
        self.delay_ms = cfg["base_link_ms"] + cfg["euclidean_link_ms"]*np.sqrt((dif ** 2).sum(axis=2))
        np.fill_diagonal(self.delay_ms, 0)
        self.build_routes(cfg["leaf_per_side"])
        self.schedule_outages(cfg, seed, scenario)
        self.schedule_heartbeats(cfg)

    def build_routes(self, width):
        self.leaves, self.table, self.peers = [], [], []
        for node, node_id in enumerate(self.id_list):
            leaf = [(node + offset) % self.n for offset in range(-width,width+1) if (offset!=0)]
            entries = {}
            for peer in np.argsort(self.delay_ms[node], kind="stable").tolist():
                if (peer != node):
                    peer_id = self.id_list[peer]
                    row = self.shared(node_id, peer_id)
                    entries.setdefault((row, self.at_digit(peer_id, row)), peer)
            self.leaves.append(leaf)
            self.table.append(entries)
            self.peers.append(sorted(set(leaf).union(entries.values())))
        self.peer_sizes = np.array([len(peers) for peers in self.peers])

    def schedule_outages(self, cfg, seed, scenario):
        periods = []
        if (scenario == "churn"):
            starts = range(cfg["churn_period_s"], cfg["duration_s"], cfg["churn_period_s"])
            periods = [(start, start + cfg["churn_downtime_s"]) for start in starts]
        elif (scenario == "shock"):
            start = cfg["shock_start_s"]
            periods = [(start, start + cfg["shock_downtime_s"])]
        rng = random_stream(seed, 10 + SCENARIOS.index(scenario))
        group_size = round(self.n*cfg["failure_fraction"])
        self.times,self.online, self.events = [0], [np.ones(self.n, dtype=bool)], []
        for start, end in periods:
            members = np.sort(rng.choice(self.n, group_size, replace=False))
            for time, action in ((start, "down"),(end, "up")):
                live = self.online[-1].copy()
                live[members] = action == "up"
                self.events.append((time, action, members))
                self.times.append(time)
                self.online.append(live)
        self.active = [np.flatnonzero(live) for live in self.online]

    def schedule_heartbeats(self, cfg):
        self.scans = np.arange(cfg["first_heartbeat_s"],cfg["duration_s"]+self.deadline_ms/1000,cfg["heartbeat_s"])
        senders = np.repeat(np.arange(self.n), self.peer_sizes)
        receivers = np.concatenate(self.peers)
        counts = [int(live[senders].sum() + (live[senders] & live[receivers]).sum()) for live in self.online]
        self.service, self.known_epoch = [], [np.zeros(self.n, dtype=int)]
        for time in self.scans:
            epoch = self.epoch(time)
            seen = self.known_epoch[-1].copy()
            seen[self.online[epoch]] = epoch
            self.known_epoch.append(seen)
            self.service.append(counts[epoch])

    def epoch(self, time):
        return bisect.bisect_right(self.times, time)-1

    def next_loss(self, node, time):
        for epoch in range(self.epoch(time)+ 1,len(self.times)):
            if (not self.online[epoch][node]):
                return self.times[epoch]
        return math.inf

    def shared(self, first, second):
        return (self.bits-(first^second).bit_length())//self.digit

    def at_digit(self, key, row):
        return (key>>(self.bits-self.digit*(row + 1)))&((1 << self.digit) - 1)

    def owns(self, nodes, key):
        half = self.space // 2
        offset = 2 * ((key - self.ids[nodes] + half) % self.space - half)
        return (-self.left_gap[nodes] <= offset) & (offset < self.right_gap[nodes])

    def reference_owner(self, key):
        right = bisect.bisect_left(self.id_list, key) %self.n
        left = (right - 1) % self.n
        if ((self.id_list[right] - key)% self.space <= (key - self.id_list[left]) % self.space):
            return right
        return left

    def next_peer(self, node, key, time, excluded):
        scan = bisect.bisect_right(self.scans, time)
        live = self.online[self.known_epoch[scan][node]]
        leaves = self.leaves[node]
        left, right = self.id_list[leaves[0]], self.id_list[leaves[-1]]

        def priority(peer):
            clockwise = (self.id_list[peer] - key) % self.space
            return min(clockwise, self.space - clockwise), clockwise

        if ((key - left) % self.space <= (right - left) % self.space):
            candidates = [peer for peer in leaves if (live[peer] and peer not in excluded)]
            best = min([node] + candidates, key=priority)
            return best if (best != node) else None
        row = self.shared(self.id_list[node], key)
        preferred = self.table[node].get((row, self.at_digit(key, row)))
        if (preferred is not None and live[preferred] and preferred not in excluded):
            return preferred
        distance = priority(node)[0]
        candidates = [p for p in self.peers[node] if (live[p] and p not in excluded
                      and self.shared(self.id_list[p], key) >= row and priority(p)[0] < distance)]
        return min(candidates, key=priority, default=None)

def pastry_search(net, start, src, key):
    node, now, excluded = src, start, {src}
    messages = hops = 0
    loss = net.next_loss(src, start)
    limit = min(start + net.deadline_ms / 1000, loss)
    reason = "source_down" if (loss == limit) else "deadline"

    def expired(time):
        return time > limit or (time == limit and reason == "source_down")

    while (True):
        found = net.owns(node, key)
        peer = None if (found) else net.next_peer(node, key, now, excluded)
        if (peer is None):
            if (node != src):
                messages += 1
                now += net.delay_ms[node, src]/1000
            if (expired(now)):
                break
            return int(found), hops, (now - start)*1000, messages, "hit" if (found) else "no_route"
        messages+= 1
        arrival = now + net.delay_ms[node, peer] /1000
        if (expired(arrival)):
            break
        excluded.add(peer)
        if (net.online[net.epoch(arrival)][peer]):
            hops += 1
            node, now = peer, arrival
        else:
            now += net.timeout_ms /1000
            if (expired(now) or not net.online[net.epoch(now)][node]):
                break
    return 0, hops,(limit - start)*1000, messages, reason

def pingpong_search(net, start, src, key, rng):
    epoch = net.epoch(start)
    live = net.online[epoch]
    if (not live[src]):
        return 0, 0, 0.0, 0, "source_down"
    if (net.owns(src, key)):
        return 1, 0, 0.0, 0, "ok"
    peers = rng.permutation(net.n - 1)
    peers += peers >= src
    delays = net.delay_ms[src, peers].tolist()
    owners = net.owns(peers, key).tolist()
    loss = (net.next_loss(src, start) - start) * 1000
    limit = min(loss, net.deadline_ms)
    reason = "source_down" if (loss == limit) else "timeout"
    changes = ((time - start) * 1000 for time in net.times[epoch + 1:])
    next_change = next(changes, math.inf)
    elapsed, hops, messages = 0.0, 0, 0
    at_deadline = None
    for peer, delay, found in zip(peers.tolist(), delays, owners):
        if (elapsed == limit and at_deadline is None):
            at_deadline = (0, hops, limit, messages, reason)
        messages += 1
        arrival = elapsed + delay
        if (arrival > limit):
            break
        while (next_change <= arrival):
            epoch += 1
            live = net.online[epoch]
            next_change = next(changes, math.inf)
        if (live[peer]):
            hops += 1
            messages += 1
            elapsed += 2 * delay
        else:
            elapsed += net.timeout_ms
        if (elapsed > limit or (elapsed == limit and reason == "source_down")):
            break
        if (live[peer] and found):
            return 1, hops, elapsed, messages, "ok"
    else:
        return 0, hops, elapsed, messages, "exhausted"
    return at_deadline or (0, hops, limit, messages, reason)

def simulate_one(arg):
    cfg, seed, scenario = arg
    net = Network(cfg, seed, scenario)
    rng = random_stream(seed, 2)
    times = np.sort(rng.uniform(0, cfg["duration_s"], cfg["queries"]))
    keys = rng.integers(0, net.space, size=cfg["queries"])
    fractions = rng.random(cfg["queries"])
    peer_rng = random_stream(seed, 3)
    lookups, intervals, events = [], [], []
    for idx, (time, key, fraction) in enumerate(zip(times, keys, fractions), start=1):
        time, key = float(time), int(key)
        epoch = net.epoch(time)
        active = net.active[epoch]
        src = int(active[int(fraction * len(active))])
        owner = net.reference_owner(key)
        for name in ALGORITHMS:
            if (name == "pastry"):
                ok, hops, ms, messages, reason = pastry_search(net, time, src, key)
            else:
                ok, hops, ms, messages, reason = pingpong_search(net, time, src, key, peer_rng)
            end = net.epoch(time + ms / 1000)
            lookups.append((scenario, seed, name, idx, round(time, 9), src, key, owner, ok, hops,
                            round(float(ms), 6), messages, reason, int(net.online[epoch][owner]),
                            int(net.online[end][owner])))
    for time in range(0, cfg["duration_s"], cfg["interval_s"]):
        duration = min(cfg["interval_s"], cfg["duration_s"] - time)
        epoch = net.epoch(time)
        active = net.active[epoch]
        sizes = net.peer_sizes[active]
        first, end = net.scans.searchsorted([time, time + duration])
        maintenance = sum(net.service[first:end])
        exposure = len(active) * duration
        info = (time, duration, len(active))
        intervals.append((scenario, seed, "pastry", *info, round(float(sizes.mean()), 9),
                          maintenance, round(float((sizes ** 2).mean()), 9), exposure))
        intervals.append((scenario, seed, "pingpong", *info, net.n - 1, 0, (net.n - 1) ** 2, exposure))
    for time, action, members in net.events:
        indices = int(members[0]) if (len(members)==1) else " ".join(map(str, members))
        events.append((scenario, seed, time, action, len(members), indices))
    return lookups, intervals, events

def number(value, digits=1):
    if (not np.isfinite(value)):
        return "—"
    if (abs(value) >= 1e4):
        return f"{value:,.0f}".replace(",", " ")
    text = f"{value:.{digits}f}"
    return (text.rstrip("0").rstrip(".") if (digits) else text).replace(".", ",")

def formatter(digits=2):
    return FuncFormatter(lambda value, _: number(value, digits))

def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.6, "axes.labelsize": 8.5, "axes.titlesize": 9.5,
        "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False, "axes.spines.bottom": False,
        "axes.labelcolor": "#273341", "axes.titlecolor": "#182938", "axes.axisbelow": True,
        "xtick.color": "#43515F", "ytick.color": "#43515F", "xtick.labelsize": 8, "ytick.labelsize": 8,
        "grid.color": "#DCE2E7", "grid.linewidth": .6, "savefig.facecolor": "white", "axes.facecolor": "white",
        "xtick.major.size": 0, "ytick.major.size": 0,
    })

def sheet(scenario, dynamic):
    metrics = PLOT_METRICS[:4] if (scenario == "stable") else PLOT_METRICS[:3] + PLOT_METRICS[4:]
    rows = len(metrics) if (dynamic) else len(metrics) // 2 + 1
    fig, axes = plt.subplots(rows, 2, figsize=(7.45, 8.95), sharex=dynamic, squeeze=False)
    if (dynamic):
        fig.subplots_adjust(left=.11, right=.972, bottom=.085, top=.837, hspace=.65, wspace=.34)
    else:
        fig.subplots_adjust(left=.055, right=.975, bottom=.059, top=.853, hspace=.82, wspace=.23)
    fig.text(.055, .973, EXPERIMENT_TITLES[scenario], va="top", fontsize=13.7, weight="bold", color="#172734")
    handles = [Line2D([0], [0], color=ALG_COLORS[a], lw=2.6, label=ALG_NAMES[a],
                      linestyle="--" if (dynamic and a == "pingpong") else "-") for a in ALGORITHMS]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.05, .925), ncol=2,
               frameon=False, handlelength=2.0, columnspacing=2, fontsize=9.6)
    return fig, axes, metrics

def save_sheet(fig, out, scenario, kind):
    fig.savefig(out / f"exp{SCENARIOS.index(scenario) + 1}_{kind}.png", dpi=240, facecolor="white", bbox_inches=None)
    plt.close(fig)


def summary_sheet(sc, summary, dist, out):
    fig, axes, metrics = sheet(sc, False)
    case = summary.loc[summary.scenario == sc].set_index("algorithm").reindex(ALGORITHMS)
    title_style = dict(fontsize=11, loc="left", fontweight="semibold", pad=7)
    for ax, (metric, title, _) in zip(axes.flat, metrics):
        values = case[metric].to_numpy(dtype=float)
        maximum = max(values[np.isfinite(values)], default=0.)
        right = 100 if (metric == "success_pct") else max(1., maximum * 1.055)
        ax.set_title(title, **title_style)
        ax.set(xlim=(0, right), ylim=(-.48, 1.48), yticks=[])
        if (metric == "success_pct"):
            ax.set_xticks([0, 25, 50, 75, 100])
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        ax.xaxis.set_major_formatter(formatter())
        ax.grid(axis="x")
        ax.axvline(0, color="#ABB5BB", lw=.65)
        for algo, pos, value in zip(ALGORITHMS, (1, 0), values):
            if (not np.isfinite(value)):
                ax.text(right * .03, pos, "—", va="center", color="#435361", fontsize=10)
                continue
            color = ALG_COLORS[algo]
            ax.barh(pos, value, height=.56, color=color, zorder=2)
            ax.vlines(value, pos - .28, pos + .28, color=color, linewidth=1.2, zorder=3, clip_on=False)
            inside = value >= .68 * right
            offset = -.023 if (inside) else .026
            ax.text(value + offset * right, pos, number(value, 2), ha="right" if (inside) else "left", va="center",
                    color="white" if (inside) else "#1F303D", weight="semibold", fontsize=10)
    for ax, algo in zip(axes[-1], ALGORITHMS):
        sample = dist.loc[(dist.scenario == sc) & (dist.algorithm == algo)].sort_values("hops")
        ax.set_title(f"Распределение хопов · {ALG_NAMES[algo]}", **title_style)
        ax.set_yticks([])
        if (sample.empty):
            ax.text(.5, .5, "—", transform=ax.transAxes, ha="center", va="center")
            ax.set_xticks([])
            continue
        cumulative = sample["count"].to_numpy(np.int64).cumsum()
        hops = sample.hops.to_numpy(float)
        ranks = np.linspace(0, cumulative[-1] - 1, 5)
        lower = hops[cumulative.searchsorted(np.floor(ranks), side="right")]
        upper = hops[cumulative.searchsorted(np.ceil(ranks), side="right")]
        values = lower + (ranks - np.floor(ranks)) * (upper - lower)
        stats = dict(zip(("whislo", "q1", "med", "q3", "whishi"), values))
        color = ALG_COLORS[algo]
        stroke = dict(color=color, linewidth=1.5)
        ax.bxp([stats], positions=[.34], widths=[.25], orientation="horizontal", patch_artist=True,
               showfliers=False, manage_ticks=False, boxprops=dict(facecolor=color, edgecolor=color, alpha=.87),
               whiskerprops=stroke, capprops=stroke, medianprops=dict(color="#102630", linewidth=2.4))
        high = max(1, int(values[-1]))
        ax.set(xlim=(-high * .025, high * 1.035), ylim=(0, 1))
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=2))
        ax.xaxis.set_major_formatter(formatter())
        label_style = dict(ha="center", va="center", transform=ax.transAxes,
                           bbox=dict(facecolor="white", pad=1, edgecolor="none"))
        for x, label, value in zip(np.linspace(.07, .93, 5), ("Мин", "Q1", "Me", "Q3", "Макс"), values):
            ax.text(x, .92, label, color="#435361", fontsize=8.5, **label_style)
            ax.text(x, .73, number(value, 2), color="#1F303D", fontsize=10, weight="semibold", **label_style)
    save_sheet(fig, out, sc, "summary")


def time_limits(ax, values, percent):
    data = np.asarray(values, dtype=float)
    finite = data[np.isfinite(data)]
    if (not len(finite)):
        ax.set_yticks([])
        return
    lo, hi = finite.min(), finite.max()
    if (np.isclose(lo, hi, rtol=1e-10, atol=1e-10)):
        margin = max(abs(lo) * .025, .02)
        ax.set(ylim=(lo - margin, hi + margin), yticks=[lo])
        ax.yaxis.set_major_formatter(formatter())
        return
    margin = max((hi - lo) * .13, abs(hi) * .003)
    lower = max(0., lo - margin)
    upper = min(100.35, hi + margin) if (percent) else hi + margin
    ticks = MaxNLocator(nbins=3, steps=TICK_STEPS).tick_values(lower, upper)
    ax.set(ylim=(lower, upper), yticks=[v for v in ticks if (lower <= v <= upper and (not percent or v <= 100))])
    digits = min(6, max(0, int(np.ceil(-np.log10((upper - lower) / 4))) + 1))
    ax.yaxis.set_major_formatter(formatter(digits))


def recovery_axis(ax, algo, events):
    levels = np.unique(pd.concat([events.recovery_s, events.censor_elapsed_s]).dropna())
    limit = max(4., max(levels, default=4.)) * 1.18
    if (1 <= len(levels) <= 3):
        ticks = np.unique(np.r_[0., levels / 2 if (len(levels) == 1) else [], levels])
    else:
        ticks = MaxNLocator(nbins=3, integer=True).tick_values(0, limit)
    ax.set(ylim=(-.04 * limit, limit), yticks=[v for v in ticks if (0 <= v <= limit)])
    ax.yaxis.set_major_formatter(formatter())
    group = events.loc[events.algorithm == algo]
    color = ALG_COLORS[algo]
    recovered = group.loc[group.status == "recovered"]
    censored = group.loc[group.status == "right_censored"]
    no_drop = group.loc[group.status == "no_detected_drop"]
    ax.scatter(recovered.event_s / 60, recovered.recovery_s, s=22, marker="o", color=color, zorder=3)
    ax.scatter(censored.event_s / 60, censored.censor_elapsed_s, s=27, marker="^", facecolors="none", edgecolors=color, zorder=3)
    ax.scatter(no_drop.event_s / 60, np.full(len(no_drop), .065), s=28, marker="x",
               color=color, transform=ax.get_xaxis_transform(), zorder=3)

def time_sheet(sc, time, rec, out):
    fig, axes, metrics = sheet(sc, True)
    current = time.loc[time.scenario == sc].sort_values("start_s")
    events = rec.loc[rec.scenario == sc]
    for col, algo in enumerate(ALGORITHMS):
        box = axes[0, col].get_position()
        color = ALG_COLORS[algo]
        fig.text((box.x0 + box.x1) / 2, .883, ALG_NAMES[algo], ha="center",
                 va="center", color=color, weight="bold", fontsize=11.6)
        group = current.loc[current.algorithm == algo]
        for ax, (metric, _, label) in zip(axes[:, col], metrics):
            if (col == 0):
                fig.text(.044, ax.get_position().y1 + .010, label, ha="left", va="bottom",
                         color="#273341", fontsize=10.4, weight="bold")
            ax.set_xlim(0, current.end_s.max() / 60)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=TICK_STEPS))
            ax.xaxis.set_major_formatter(formatter(3))
            ax.tick_params(axis="both", labelsize=9.0, pad=3)
            ax.grid(axis="both", linewidth=.55, color="#D9E1E5")
            if (metric == "recovery_s_mean"):
                recovery_axis(ax, algo, events)
            else:
                x = (group.start_s + group.end_s) / 120
                ax.plot(x, group[metric], color=color, lw=1.55, linestyle="-" if (col == 0) else "--", zorder=2)
                percent = metric == "success_pct"
                time_limits(ax, current[metric] if (percent) else group[metric], percent)
        axes[-1, col].set_xlabel("Время модели, мин", fontsize=9.8, labelpad=5)
    handles = [Line2D([], [], linestyle="none", marker=marker, markerfacecolor="none", color="#43515F", label=label)
               for status, marker, label in STATUS_MARKERS if (status in set(events.status))]
    if (handles):
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .003), ncol=len(handles), frameon=False, fontsize=8.6)
    save_sheet(fig, out, sc, "time")

TIME_BIN_S = 12
RECOVERY_BIN_S = 4
BASELINE_S = 12
TOLERANCE_PP = 1.0
CONFIRM_BINS = 2

def combined(lookups, intervals, keys):
    nodes_by_group = intervals.groupby(keys)
    rows = []
    for labels, queries in lookups.groupby(keys):
        nodes = nodes_by_group.get_group(labels)
        hits = queries[queries.success == 1]
        successes = len(hits)
        messages = int(queries.messages.sum())
        row = dict(zip(keys, labels))
        row.update(requests=len(queries), successes=successes, failures=len(queries) - successes,
                   success_pct=100 * successes / len(queries), messages_all=messages,
                   all_messages_per_success=messages / successes if (successes) else np.nan)
        for metric in ("hops", "latency_ms", "messages"):
            values = hits[metric]
            row[metric + "_mean"] = values.mean()
            row[metric + "_sd"] = values.std(ddof=1)
            row[metric + "_p50"] = values.quantile(0.5)
            row[metric + "_p95"] = values.quantile(0.95)

        weights = nodes.online_node_seconds
        exposure = weights.sum()
        maintenance = int(nodes.maintenance_messages.sum())
        mean = np.average(nodes.state_per_node, weights=weights)
        mean_square = np.average(nodes.state_sq_per_node, weights=weights)
        row.update(node_seconds=exposure, maintenance_messages=maintenance,
                   maintenance_per_node_min=maintenance * 60 / exposure,
                   state_mean=mean, state_sd=np.sqrt(max(0.0, mean_square - mean ** 2)))
        rows.append(row)
    return pd.DataFrame(rows)


def recovery_events(lookups, events, duration, time_grain=RECOVERY_BIN_S):
    rows = []
    for (scenario, algorithm), sample in lookups.groupby(GROUPS):
        schedule = events.loc[events.scenario == scenario, ["t_s", "action", "count"]]
        schedule = schedule.drop_duplicates().sort_values("t_s")
        if (schedule.empty):
            continue
        down = schedule.loc[schedule.action == "down", "t_s"].to_numpy()
        up = schedule.loc[schedule.action == "up", "t_s"].to_numpy()
        window = (sample.t_s // time_grain).astype(int) * time_grain
        bins = sample.groupby(window).success.agg(["sum", "count"])
        ends = list(down[1:]) + [duration]
        for departure, rejoin, end in zip(down, up, ends):
            before = sample[(sample.t_s >= departure - BASELINE_S) & (sample.t_s < departure)]
            current = bins.reindex(range(int(departure), int(end), time_grain))

            baseline = before.success.mean() * 100
            threshold = baseline - TOLERANCE_PP
            rates = 100 * current["sum"] / current["count"]
            during = rates[rates.index < rejoin]
            dips = during[during < threshold]
            first_dip = start = np.nan
            status = "no_detected_drop"
            if (not dips.empty):
                first_dip = int(dips.index[0])
                after = rates[rates.index > first_dip] >= threshold
                streaks = after.rolling(CONFIRM_BINS).sum()
                confirmed = streaks[streaks == CONFIRM_BINS]
                status = "right_censored"
                if (not confirmed.empty):
                    start = int(confirmed.index[0] - (CONFIRM_BINS - 1) * time_grain)
                    status = "recovered"
            confirmation = start + CONFIRM_BINS * time_grain
            rows.append(dict(scenario=scenario, algorithm=algorithm, event_s=departure, rejoin_s=rejoin,
                             observation_end_s=end, baseline_requests=len(before), baseline_pct=baseline,
                             threshold_pct=threshold, outage_min_pct=during.min(), first_dip_s=first_dip,
                             status=status, recovery_start_s=start, recovery_s=start - departure,
                             confirmation_s=confirmation, confirmation_elapsed_s=confirmation - departure,
                             censor_elapsed_s=end - departure if (status == "right_censored") else np.nan))
    return pd.DataFrame(rows)


def aggregate(lookups, intervals, events):
    duration = int((intervals.t_s + intervals.duration_s).max())
    runs = combined(lookups, intervals, GROUPS + ["seed"])
    summary = combined(lookups, intervals, GROUPS)
    summary["all_messages_per_request"] = summary.messages_all / summary.requests
    summary["total_network_messages"] = summary.messages_all + summary.maintenance_messages
    summary["network_messages_per_request"] = summary.total_network_messages / summary.requests
    metrics = ["success_pct", "latency_ms_mean", "messages_mean", "hops_mean",
               "state_mean", "maintenance_per_node_min"]
    deviations = runs.groupby(GROUPS)[metrics].std(ddof=1).add_suffix("_run_sd")
    summary = summary.join(deviations, on=GROUPS)

    for data in (lookups, intervals):
        data["start_s"] = (data.t_s // TIME_BIN_S).astype(int) * TIME_BIN_S
    series = combined(lookups, intervals, GROUPS + ["start_s"])
    series["end_s"] = np.minimum(series.start_s + TIME_BIN_S, duration)

    recovery = recovery_events(lookups, events, duration)
    totals = []
    for (scenario, algorithm), group in recovery.groupby(GROUPS):
        recovered = group.loc[group.status == "recovered", "recovery_s"]
        totals.append(dict(scenario=scenario, algorithm=algorithm, recovery_events=len(group),
                           recovery_recovered=len(recovered),
                           recovery_no_detected_drop=(group.status == "no_detected_drop").sum(),
                           recovery_right_censored=(group.status == "right_censored").sum(),
                           recovery_s_mean=recovered.mean(), recovery_s_sd=recovered.std(ddof=1)))
    summary = summary.merge(pd.DataFrame(totals), on=GROUPS, how="left")
    order = pd.MultiIndex.from_product([SCENARIOS, ALGORITHMS], names=GROUPS)
    summary = summary.set_index(GROUPS).loc[order].reset_index()

    hits = lookups[lookups.success == 1]
    distribution = hits.groupby(GROUPS + ["hops"]).size().rename("count").reset_index()
    counts = distribution.groupby(GROUPS)["count"]
    total_hits = counts.transform("sum")
    distribution["prob_pct"] = 100 * distribution["count"] / total_hits
    distribution["cumulative_pct"] = 100 * counts.cumsum() / total_hits
    return {"summary": summary, "run_summary": runs, "time_series": series,
            "hop_distribution": distribution, "recovery": recovery}

CSV_FORMAT = {"sep": ";", "decimal": ",", "encoding": "utf-8-sig"}
DISPLAY_FIELDS = {
    "scenario": "Сценарий", "algorithm": "Алгоритм", "successes": "Успешные запросы",
    "requests": "Всего запросов", "success_pct": "Доля успеха, %",
    "hops_mean": "Хопы на успешный поиск", "latency_ms_mean": "Задержка успешного поиска, мс",
    "messages_mean": "Сообщения на успешный поиск", "state_mean": "Записи на активный узел",
    "maintenance_per_node_min": "Служебные сообщения на активный узел в минуту",
    "recovery_s_mean": "Время восстановления, с",
}

def load_config(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_table(out, name):
    return pd.read_csv(out / "tables" / f"{name}.csv", float_precision="round_trip", **CSV_FORMAT)

def comparison(summary):
    table = summary[list(DISPLAY_FIELDS)].copy()
    table["scenario"] = table.scenario.map(SHORT_NAMES)
    table["algorithm"] = table.algorithm.map(ALG_NAMES)
    return table.round(3).rename(columns=DISPLAY_FIELDS)

def create_tables(work, cfg, jobs):
    tasks = [(cfg, seed, scenario) for scenario in SCENARIOS for seed in cfg["seeds"]]
    if (jobs == 1):
        runs = list(map(simulate_one, tasks))
    else:
        workers = min(jobs, len(tasks), 61) if (os.name == "nt") else min(jobs, len(tasks))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(simulate_one, tasks))
    journals = []
    for name, fields, batches in zip(("lookups", "intervals", "events"),
                                     (LOOKUP_FIELDS, INTERVAL_FIELDS, EVENT_FIELDS), zip(*runs)):
        frame = pd.DataFrame.from_records(chain.from_iterable(batches), columns=fields)
        frame.to_csv(work / "data" / f"{name}.csv", index=False, lineterminator="\n", **CSV_FORMAT)
        journals.append(frame)
    results = aggregate(*journals)
    results["comparison"] = comparison(results["summary"])
    for name, table in results.items():
        table.to_csv(work / "tables" / f"{name}.csv", index=False, lineterminator="\n", **CSV_FORMAT)

def print_summary(summary):
    print("Сценарий       Алгоритм    Запросы   Успех, %    Хопы    мс/поиск"
          "   Сообщ./поиск   Адреса   Служ./узел·мин")
    for r in summary.itertuples(index=False):
        print(f"{SHORT_NAMES[r.scenario]:14} {ALG_NAMES[r.algorithm]:9} {r.requests:8} {r.success_pct:10.2f}"
              f" {r.hops_mean:7.2f} {r.latency_ms_mean:11.2f} {r.messages_mean:14.2f} {r.state_mean:8.2f}"
              f" {r.maintenance_per_node_min:15.2f}")
    print("\nВосстановление после ухода (среднее):")
    for r in summary.dropna(subset=["recovery_events"]).itertuples(index=False):
        value = f"{r.recovery_s_mean:.1f} с" if (pd.notna(r.recovery_s_mean)) else "не измерено"
        print(f"  {SHORT_NAMES[r.scenario]}, {ALG_NAMES[r.algorithm]}: {value}"
              f" ({int(r.recovery_recovered)} из {int(r.recovery_events)})")

def draw_plots(source, work):
    summary, dist, time, recovery = [read_table(source, name) for name in
                                     ("summary", "hop_distribution", "time_series", "recovery")]
    plots = work / "plots"
    plots.mkdir()
    style()
    for scenario in SCENARIOS:
        summary_sheet(scenario, summary, dist, plots)
        time_sheet(scenario, time, recovery, plots)

def publish(work, out):
    files = [p.relative_to(work) for p in sorted(work.glob("*/*")) if (p.is_file())]
    written = []
    try:
        for name in files:
            target = out / name
            target.parent.mkdir(exist_ok=True)
            backup = work / "previous" / name
            if (target.exists()):
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)
            (work / name).replace(target)
            written.append((target, backup))
    except BaseException:
        for target, backup in reversed(written):
            if (backup.exists()):
                backup.replace(target)
            else:
                target.unlink()
        raise

@contextmanager
def lock_output(out):
    if (os.name == "nt"):
        fd = os.open(out / ".lab48.lock", os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY)
    else:
        fd = os.open(out, os.O_RDONLY)
    try:
        if (os.name != "nt"):
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)

class CliParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, message + "\n")

def main():
    command = sys.argv[1] if (len(sys.argv) > 1) else "run"
    out = PROJECT / "results"

    if (command == "summary"):
        print_summary(read_table(out, "summary"))
        return

    if (command not in ("run", "plots")):
        raise ValueError(command)

    out.mkdir(exist_ok=True)
    with lock_output(out), tempfile.TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        source = out

        if (command == "run"):
            cfg = load_config(PROJECT / "config.json")
            (work / "data").mkdir()
            (work / "tables").mkdir()
            create_tables(work, cfg, 3)
            source = work

        draw_plots(source, work)
        publish(work, out)

    print_summary(read_table(out, "summary"))
    print(f"Графики: {out / 'plots'}")

if (__name__ == "__main__"):
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
