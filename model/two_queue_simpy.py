"""
Discrete-event model of two queues with dynamic rerouting and server failures.

Authors: Leticia Veran and Valentina Ragnini
Modeling and Simulation (DEC7523), UFSC Ararangua, 2026/2

What the program does
1. Generates random numbers with the Park-Miller generator.
2. Samples arrivals, customer types, service and repair times from discrete
   tables (Monte Carlo), and the time between failures by the inverse transform
   of the exponential distribution.
3. Simulates two preemptive servers in SimPy: routing, failures and resumption
   of the interrupted service.
4. Verifies the model with the example of the assignment, edge cases, goodness-of-fit
   tests and the Lindley recursion.
5. Compares five scenarios and three routing rules, and varies the availability.
6. Writes the result tables (TXT) and the charts (PNG).

How to run
   python -m pip install -r requirements.txt
   python model/two_queue_simpy.py            everything, about 3 minutes
   python model/two_queue_simpy.py --verify   only the example and the edge cases, fast
Output: ../results (TXT) and ../figures (PNG), relative to this file.
"""

import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import simpy
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

FOLDER = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(FOLDER, "..", "results")
FIGURES = os.path.join(FOLDER, "..", "figures")

# Colors only change the look of the charts, never the simulation.
COLOR = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "failure": "#d03b3b",
         "gray": "#898781", "light_gray": "#c3c2b7", "ink": "#0b0b0b", "ink2": "#52514e",
         "grid": "#e1e0d9", "background": "#fcfcfb"}
plt.rcParams.update({
    "figure.facecolor": COLOR["background"], "axes.facecolor": COLOR["background"],
    "savefig.facecolor": COLOR["background"], "figure.dpi": 110, "savefig.dpi": 150,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": COLOR["light_gray"], "axes.linewidth": 0.8, "axes.labelcolor": COLOR["ink2"],
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": COLOR["ink"],
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": COLOR["grid"], "grid.linewidth": 0.8,
    "xtick.color": COLOR["ink2"], "ytick.color": COLOR["ink2"], "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.markersize": 7,
})


# ============================================================================
# 1. RANDOM NUMBERS
# ============================================================================
class ParkMiller:
    """Multiplicative congruential generator: X(n+1) = 16807 * X(n) mod (2^31 - 1), U = X / m."""
    M, A = 2**31 - 1, 16807
    STREAM_SIZE = 100_000          # numbers reserved for each stream

    def __init__(self, seed, limit=None):
        seed = int(seed) % self.M
        if seed == 0:              # zero would generate only zeros
            raise ValueError("The seed must not be a multiple of 2^31 - 1.")
        self.x, self.used, self.limit = seed, 0, limit

    @classmethod
    def stream(cls, base_seed, index):
        """Generator at the start of stream `index`. Modular power skips the numbers in between."""
        x = pow(cls.A, index * cls.STREAM_SIZE, cls.M) * base_seed % cls.M
        return cls(x, limit=cls.STREAM_SIZE)

    def next(self):
        self.x = self.A * self.x % self.M
        self.used += 1
        if self.limit and self.used > self.limit:
            raise RuntimeError("Stream exhausted: increase ParkMiller.STREAM_SIZE.")
        return self.x

    def uniform(self):
        return self.next() / self.M

    def digit(self, scale=100):
        """Random integer in {1, ..., scale}, used to look up the discrete tables."""
        return int(self.uniform() * scale) + 1


def exponential(generator, mean):
    """Inverse transform of the exponential distribution: X = -mean * ln(1 - U)."""
    return -mean * math.log(1.0 - generator.uniform())


class DiscreteTable:
    """Discrete empirical distribution, sampled with a random digit from 1 to 100 (Monte Carlo)."""

    def __init__(self, name, values, probabilities):
        if not math.isclose(sum(probabilities), 1.0):
            raise ValueError(f"{name}: the probabilities do not add up to 1.")
        self.name, self.values, self.probs = name, list(values), list(probabilities)
        cumulative = np.round(np.cumsum(self.probs), 10)
        self.upper = [round(100 * c) for c in cumulative]        # last digit of each range

    def value(self, digit):
        for v, top in zip(self.values, self.upper):
            if digit <= top:
                return v
        raise ValueError(f"{self.name}: digit {digit} is out of 1..100")

    def mean(self):
        return sum(v * p for v, p in zip(self.values, self.probs))


# ============================================================================
# 2. INPUT DATA (times in minutes)
# ============================================================================
INTERARRIVAL = DiscreteTable("Time between arrivals", [2, 3, 4, 5], [0.20, 0.40, 0.30, 0.10])
CUSTOMER_TYPE = DiscreteTable("Customer type", [1, 2], [0.60, 0.40])
SERVICE = {1: DiscreteTable("Service time S1", [3, 4, 5], [0.30, 0.50, 0.20]),
           2: DiscreteTable("Service time S2", [4, 5, 6], [0.40, 0.40, 0.20])}

# The assignment asks each group to choose the failure distributions. These are our assumptions.
MTBF = {1: 60.0, 2: 80.0}          # mean time between failures, exponential
REPAIR = {1: DiscreteTable("Repair time S1", [2, 3, 4], [0.25, 0.50, 0.25]),
          2: DiscreteTable("Repair time S2", [3, 4, 5], [0.25, 0.50, 0.25])}

SHIFT = 480                        # arrivals happen in [0, 480) min, an 8-hour shift
SEED = 2026
STREAMS = ["interarrival", "type", "service", "tbf1", "repair1", "tbf2", "repair2"]

# In SimPy, the lowest number has the highest priority.
PRIO_FAILURE, PRIO_RESUME, PRIO_CUSTOMER = 0, 0.5, 1
TOL = 1e-9                         # numerical tolerance for the remaining service time

RULES = {"none": "No rerouting",
         "failure_only": "Rerouting only on failure",
         "dynamic": "Dynamic rerouting"}


# ============================================================================
# 3. SIMPY MODEL
# ============================================================================
class TwoQueueSystem:
    """
    Two queues and two preemptive servers.

    R1 Routing: the customer goes to the preferred server if it is free (working, idle and
       with an empty queue); otherwise to the other one, if it is free (rerouting); otherwise
       joins the queue of the preferred server.
    R2 Preemption with resumption: a failure stops the service, and the customer continues on
       the same server, only for the remaining time.
    R3 Queue: FIFO. The interrupted customer stays ahead of the queue. Nobody changes queues.
    R4 Simultaneous events: service ends, failures and repairs come before the routing.
    R5 Service time: drawn at the arrival and converted with the table of the chosen server.
    """

    def __init__(self, rule="dynamic", trace=False):
        assert rule in RULES
        self.env = simpy.Environment()
        self.server = {s: simpy.PreemptiveResource(self.env, capacity=1) for s in (1, 2)}
        self.rule, self.trace = rule, trace
        self.customers, self.failures, self.events = [], [], []
        self.active, self.arrivals_over = 0, False
        self.empty = self.env.event()            # fires when the last customer leaves

    # ---------- server state ----------
    def has_failed(self, s):
        return any(user.priority == PRIO_FAILURE for user in self.server[s].users)

    def is_free(self, s):
        """Working, idle and with an empty queue: can start a service now."""
        return len(self.server[s].users) == 0 and len(self.server[s].queue) == 0

    def route(self, customer_type):
        """Rule R1. Returns (server, was_rerouted)."""
        preferred, other = customer_type, 3 - customer_type
        if self.is_free(preferred):
            return preferred, False
        if self.rule == "dynamic" and self.is_free(other):
            return other, True
        if self.rule == "failure_only" and self.has_failed(preferred) and self.is_free(other):
            return other, True
        return preferred, False

    def log(self, event, detail):
        if self.trace:
            self.events.append({"T": self.env.now, "Event": event, "Detail": detail})

    # ---------- processes ----------
    def customer(self, cid, customer_type, service_time):
        env = self.env
        arrival = env.now
        yield env.timeout(0)                     # R4: decide after the other events of this instant
        s, rerouted = self.route(customer_type)
        target = f"rerouted to S{s}" if rerouted else (f"S{s} free" if self.is_free(s) else f"joins queue {s}")
        self.log("Arrival", f"C{cid} (T{customer_type}) -> {target}")

        service = service_time(s)                # R5
        remaining, start, wait = service, None, None
        interruptions, frozen, intervals = 0, 0.0, []
        while remaining > TOL:
            priority = PRIO_CUSTOMER if start is None else PRIO_RESUME
            # preempt=False: a customer never removes another customer, only a failure does.
            with self.server[s].request(priority=priority, preempt=False) as request:
                requested_at = env.now
                yield request                    # waits in the queue, or for the repair
                if start is None:
                    start, wait = env.now, env.now - arrival
                    self.log("Start", f"C{cid} on S{s} (service = {service:g})")
                else:
                    frozen += env.now - requested_at
                    self.log("Resume", f"C{cid} on S{s} ({remaining:g} left)")
                t0 = env.now
                try:
                    yield env.timeout(remaining)
                    remaining = 0.0
                except simpy.Interrupt:          # R2: the failure took the server
                    remaining -= env.now - t0
                    if remaining > TOL:
                        interruptions += 1
                        self.log("Interruption", f"C{cid} frozen on S{s} ({remaining:g} left)")
                intervals.append((t0, env.now))
        self.log("End", f"C{cid} leaves S{s}")
        self.customers.append({"Customer": cid, "Arrival": arrival, "Type": customer_type, "Server": s,
                               "Rerouted": rerouted, "Service": service, "Start": start, "End": env.now,
                               "Wait": wait, "In system": env.now - arrival,
                               "Interruptions": interruptions, "Frozen": frozen, "Intervals": intervals})
        self.active -= 1
        if self.arrivals_over and self.active == 0:
            self.empty.succeed()

    def arrivals(self, flow):
        """flow: sequence of (time since the last arrival, type, function service_time(server))."""
        for cid, (gap, customer_type, service_time) in enumerate(flow, start=1):
            yield self.env.timeout(gap)
            self.active += 1
            self.env.process(self.customer(cid, customer_type, service_time))
        self.arrivals_over = True
        if self.active == 0:
            self.empty.succeed()

    def failure_process(self, s, cycles):
        """cycles: sequence of (time to failure, repair time), counted from the end of the last repair."""
        for time_to_failure, repair in cycles:
            yield self.env.timeout(time_to_failure)
            self.log("FAILURE", f"S{s} stops for {repair:g} min")
            with self.server[s].request(priority=PRIO_FAILURE, preempt=True) as request:
                yield request                    # interrupts whoever is being served
                start = self.env.now
                yield self.env.timeout(repair)
            self.failures.append({"Server": s, "Start": start, "End": self.env.now, "Repair": repair})
            self.log("Repair done", f"S{s} works again")

    def run(self, flow, failure_cycles):
        self.env.process(self.arrivals(flow))
        for s, cycles in failure_cycles.items():
            if cycles is not None:
                self.env.process(self.failure_process(s, cycles))
        self.env.run(until=self.empty)
        return pd.DataFrame(self.customers).sort_values("Customer").reset_index(drop=True)


# ============================================================================
# 4. FIXED INPUTS (verification) AND RANDOM INPUTS (experiments)
# ============================================================================
def fixed_flow(arrivals):
    """arrivals: list of (instant, type, service time)."""
    previous = 0
    for t, customer_type, service in arrivals:
        yield t - previous, customer_type, (lambda s, service=service: service)
        previous = t


def fixed_failures(failures):
    """failures: list of (instant, duration) in absolute time."""
    previous_end = 0
    for start, repair in failures:
        yield start - previous_end, repair
        previous_end = start + repair


def random_flow(streams, end_of_arrivals):
    """The first customer arrives at t = 0, the others follow the table of times between arrivals."""
    t, gap = 0.0, 0
    while True:
        customer_type = CUSTOMER_TYPE.value(streams["type"].digit())
        digit = streams["service"].digit()       # the digit goes with the customer (R5)
        yield gap, customer_type, (lambda s, d=digit: SERVICE[s].value(d))
        gap = INTERARRIVAL.value(streams["interarrival"].digit())
        t += gap
        if t >= end_of_arrivals:
            return


def random_failures(tbf_stream, repair_stream, mtbf, repair_table):
    while True:
        yield exponential(tbf_stream, mtbf), repair_table.value(repair_stream.digit())


def replication(r, rule="dynamic", failures=True, seed=SEED, end_of_arrivals=SHIFT, mtbf=None, trace=False):
    """Runs replication r. The same r uses the same random numbers in every scenario (common random numbers)."""
    mtbf = mtbf or MTBF
    streams = {name: ParkMiller.stream(seed, r * len(STREAMS) + j + 1) for j, name in enumerate(STREAMS)}
    cycles = {s: random_failures(streams[f"tbf{s}"], streams[f"repair{s}"], mtbf[s], REPAIR[s]) if failures else None
              for s in (1, 2)}
    model = TwoQueueSystem(rule=rule, trace=trace)
    return model, model.run(random_flow(streams, end_of_arrivals), cycles)


# ============================================================================
# 5. STATISTICS
# ============================================================================
def ci95(sample):
    """Mean and half-width of the 95% confidence interval (Student's t)."""
    x = np.asarray(sample, dtype=float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean(), half


def longest_queue(df, s):
    events = []
    for arrival, start in df.loc[(df["Server"] == s) & (df["Wait"] > TOL), ["Arrival", "Start"]].values:
        events += [(arrival, 1), (start, -1)]
    n = longest = 0
    for _, delta in sorted(events):              # at the same instant, exits come first
        n += delta
        longest = max(longest, n)
    return longest


def indicators(model, df):
    """One row of performance measures for one replication."""
    T = df["End"].max()                          # the last customer leaves
    failures = pd.DataFrame(model.failures, columns=["Server", "Start", "End", "Repair"])
    row = {"Customers": len(df), "Shift length (min)": T,
           "Mean wait (min)": df["Wait"].mean(),
           "Mean wait, type 1 (min)": df.loc[df["Type"] == 1, "Wait"].mean(),
           "Mean wait, type 2 (min)": df.loc[df["Type"] == 2, "Wait"].mean(),
           "Customers who wait (%)": 100 * (df["Wait"] > TOL).mean(),
           "Time in system (min)": df["In system"].mean(),
           "Mean service time (min)": df["Service"].mean(),
           "Rerouted (%)": 100 * df["Rerouted"].mean(),
           "Interrupted (%)": 100 * (df["Interruptions"] > 0).mean()}
    for s in (1, 2):
        f = failures[failures["Server"] == s]
        down = (f["End"].clip(upper=T) - f["Start"].clip(upper=T)).sum() if len(f) else 0.0
        on_s = df["Server"] == s
        row[f"Utilization S{s} (%)"] = 100 * df.loc[on_s, "Service"].sum() / T
        row[f"Availability S{s} (%)"] = 100 * (1 - down / T)
        row[f"Mean queue length {s}"] = df.loc[on_s, "Wait"].sum() / T      # Little's law
        row[f"Longest queue {s}"] = longest_queue(df, s)
        row[f"Failures S{s}"] = int((f["Start"] < T).sum())
    return row


def experiment(n, **kwargs):
    """n independent replications of one scenario, one row for each."""
    return pd.DataFrame([indicators(*replication(r, **kwargs)) for r in range(n)])


# ============================================================================
# 6. OUTPUT HELPERS
# ============================================================================
def text_table(df, decimals=2):
    shown = df.copy()
    for column in shown.select_dtypes(include="float").columns:
        shown[column] = shown[column].map(lambda x: f"{x:.{decimals}f}" if pd.notna(x) else "-")
    return shown.to_string(index=False) + "\n"


def save_text(name, *parts):
    os.makedirs(RESULTS, exist_ok=True)
    text = "\n".join(parts)
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    print(text)


def save_figure(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name), bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# 7. VERIFICATION
# ============================================================================
# Example given in the assignment: (instant, type, service time), two failures and the expected answer.
EXAMPLE_ARRIVALS = [(0, 1, 4), (3, 2, 5), (5, 1, 3), (7, 1, 4), (11, 2, 4), (12, 1, 3),
                    (14, 2, 6), (17, 1, 4), (20, 2, 5), (22, 2, 4), (28, 1, 3)]
EXAMPLE_FAILURES = {1: [(10, 3)], 2: [(19, 4)]}
EXAMPLE_COLUMNS = ["Customer", "Server", "Start", "End", "Wait"]
EXAMPLE_ANSWER = [(1, 1, 0, 4, 0), (2, 2, 3, 8, 0), (3, 1, 5, 8, 0), (4, 1, 8, 15, 1), (5, 2, 11, 15, 0),
                  (6, 1, 15, 18, 3), (7, 2, 15, 25, 1), (8, 1, 18, 22, 1), (9, 2, 25, 30, 5),
                  (10, 1, 22, 26, 0), (11, 1, 28, 31, 0)]


def run_fixed(arrivals, failures=None, rule="dynamic", trace=False):
    model = TwoQueueSystem(rule=rule, trace=trace)
    return model, model.run(fixed_flow(arrivals), {s: fixed_failures(v) for s, v in (failures or {}).items()})


def matches_example(df):
    return bool((df[EXAMPLE_COLUMNS].astype(float).values == np.array(EXAMPLE_ANSWER, dtype=float)).all())


def verify_example():
    model, df = run_fixed(EXAMPLE_ARRIVALS, EXAMPLE_FAILURES, trace=True)
    assert matches_example(df), "The model does not reproduce the example."
    table = df[["Customer", "Arrival", "Type", "Service", "Server", "Start", "End", "Wait"]].copy()
    table["Note"] = np.select([df["Rerouted"], df["Interruptions"] > 0, df["Wait"] > 0],
                              ["Rerouted (preferred server failed)", "Interrupted by a failure and resumed",
                               "Waited in the queue"], "Normal flow")
    rules = []
    for rule, name in RULES.items():
        _, other = run_fixed(EXAMPLE_ARRIVALS, EXAMPLE_FAILURES, rule=rule)
        rules.append({"Rule": name, "Reproduces the example": "yes" if matches_example(other) else "no",
                      "Total wait (min)": other["Wait"].sum(), "Wait of customer 10 (min)": other.loc[9, "Wait"]})
    save_text("01_example_and_trace.txt",
              "EXAMPLE OF THE ASSIGNMENT (times in minutes)\n", text_table(table, 0),
              f"Totals: service on S1 = {df.loc[df.Server == 1, 'Service'].sum()}, "
              f"service on S2 = {df.loc[df.Server == 2, 'Service'].sum()}, wait = {df['Wait'].sum()}",
              "All 11 customers match the expected server, start, end and wait.\n",
              "SAME INPUT, THREE ROUTING RULES\n", text_table(pd.DataFrame(rules), 0),
              "EVENT TRACE\n", text_table(pd.DataFrame(model.events), 0))
    plot_gantt(model, df)


def edge_cases():
    """Situations that the example does not cover."""
    tests = []
    _, d = run_fixed([(0, 1, 3), (3, 1, 3)])
    tests.append(("Arrival in the same minute a service ends: goes to the preferred server, no rerouting (R1, R4)",
                  d.loc[1, "Server"] == 1 and not d.loc[1, "Rerouted"] and d.loc[1, "Wait"] == 0))
    _, d = run_fixed([(0, 1, 3)], {1: [(3, 4)]})
    tests.append(("Failure exactly when the service ends: the customer leaves, no interruption (R2, R4)",
                  d.loc[0, "End"] == 3 and d.loc[0, "Interruptions"] == 0))
    _, d = run_fixed([(0, 2, 20), (0, 1, 10), (1, 1, 2)], {1: [(2, 3), (7, 2)]})
    tests.append(("Two failures in one service: ends at 10 + 3 + 2 = 15, and only then the queue moves (R2, R3)",
                  d.loc[1, "End"] == 15 and d.loc[1, "Interruptions"] == 2 and d.loc[2, "Start"] == 15))
    _, d = run_fixed([(2, 1, 3)], {1: [(2, 4)]})
    tests.append(("Failure at the instant of an arrival: the customer is rerouted to S2 (R1, R4)",
                  d.loc[0, "Server"] == 2 and d.loc[0, "Rerouted"] and d.loc[0, "Wait"] == 0))
    assert all(ok for _, ok in tests), "An edge case failed."
    return "EDGE CASES\n\n" + "\n".join(f"[{'ok' if ok else 'FAILED'}] {name}" for name, ok in tests) + "\n"


def goodness_of_fit():
    """Chi-square for the discrete tables, Kolmogorov-Smirnov for the exponential times."""
    def p_value(sample, table, mean):
        if table:
            observed = [sample.count(v) for v in table.values]
            return stats.chisquare(observed, [len(sample) * q for q in table.probs])[1]
        return stats.kstest(sample, "expon", args=(0, mean))[1]

    variables = [(t.name, t, None) for t in (INTERARRIVAL, CUSTOMER_TYPE, SERVICE[1], SERVICE[2], REPAIR[1], REPAIR[2])]
    variables += [(f"Time between failures S{s}", None, MTBF[s]) for s in (1, 2)]
    low, high = (stats.binom.ppf(q, 200, 0.05) / 2 for q in (0.025, 0.975))
    rows = []
    for j, (name, table, mean) in enumerate(variables, start=1):
        def draw(g, n):
            return [table.value(g.digit()) if table else exponential(g, mean) for _ in range(n)]
        large = draw(ParkMiller.stream(4242, j), 10_000)
        rejected = sum(p_value(draw(ParkMiller.stream(4243, 1000 * j + k), 1_000), table, mean) < 0.05
                       for k in range(200)) / 2
        rows.append({"Variable": name, "Test": "Chi-square" if table else "Kolmogorov-Smirnov",
                     "Mean": table.mean() if table else mean, "Sample mean": np.mean(large),
                     "p-value": p_value(large, table, mean), "Rejected (%)": rejected,
                     "Result": "compatible" if low <= rejected <= high else "check"})
    return ("RANDOM VARIATES (sample of 10,000, and rejection rate in 200 tests of 1,000 at the 5% level)\n\n"
            + text_table(pd.DataFrame(rows), 3) + f"\nExpected range of the rejection rate: {low:.0f}% to {high:.0f}%\n")


def lindley_wait(customer_type, n=100_000, warm_up=2_000, seed=1):
    """Mean wait of a FIFO single-server queue with the Lindley recursion: W = max(0, W + S - A)."""
    g_gap, g_type, g_service = ParkMiller(seed * 3 + 11), ParkMiller(seed * 5 + 13), ParkMiller(seed * 7 + 17)
    wait = total = 0.0
    for i in range(n + warm_up):
        service = SERVICE[customer_type].value(g_service.digit())
        gap = 0
        while True:                              # time until the next customer of this type
            gap += INTERARRIVAL.value(g_gap.digit())
            if CUSTOMER_TYPE.value(g_type.digit()) == customer_type:
                break
        if i >= warm_up:
            total += wait
        wait = max(0.0, wait + service - gap)
    return total / n


def compare_with_lindley():
    """Without failures and rerouting, each queue has one server and the recursion gives its wait."""
    runs = []
    for r in range(20):
        _, d = replication(r, rule="none", failures=False, seed=777, end_of_arrivals=50_000)
        T, steady = d["End"].max(), d[d["Arrival"] > 1_000]
        runs.append({**{f"W{s}": steady.loc[steady.Type == s, "Wait"].mean() for s in (1, 2)},
                     **{f"rho{s}": d.loc[d.Server == s, "Service"].sum() / T for s in (1, 2)}})
    runs, rows = pd.DataFrame(runs), []
    for s in (1, 2):
        exact, _ = ci95([lindley_wait(s, seed=k) for k in range(1, 6)])
        mean, half = ci95(runs[f"W{s}"])
        rows.append({"Queue": f"Type {s} -> S{s}",
                     "Utilization (theory)": CUSTOMER_TYPE.probs[s - 1] / INTERARRIVAL.mean() * SERVICE[s].mean(),
                     "Utilization (SimPy)": runs[f"rho{s}"].mean(), "Wait (Lindley)": exact,
                     "Wait (SimPy)": mean, "95% CI (+/-)": half})
    return "SIMPY AND THE LINDLEY RECURSION (no failures, no rerouting)\n\n" + text_table(pd.DataFrame(rows), 3)


# ============================================================================
# 8. EXPERIMENTS
# ============================================================================
SCENARIOS = {"C0": dict(rule="none", failures=False), "C1": dict(rule="dynamic", failures=False),
             "C2": dict(rule="none", failures=True), "C3": dict(rule="failure_only", failures=True),
             "C4": dict(rule="dynamic", failures=True)}
LABEL = {"C0": "C0 · no failures · no rerouting", "C1": "C1 · no failures · dynamic rerouting",
         "C2": "C2 · failures · no rerouting", "C3": "C3 · failures · rerouting only on failure",
         "C4": "C4 · failures · dynamic rerouting"}
PILOT, PRECISION = 30, 0.05


def choose_replications():
    """Pilot run: replications needed for a 95% interval of +/- 5% of the mean wait."""
    rows = []
    for c in ("C2", "C3", "C4"):
        mean, half = ci95(experiment(PILOT, seed=99, **SCENARIOS[c])["Mean wait (min)"])
        rows.append({"Scenario": LABEL[c], "Pilot mean wait (min)": mean, "Half-width (min)": half,
                     "Target half-width (min)": PRECISION * mean,
                     "Replications needed": math.ceil(PILOT * (half / (PRECISION * mean)) ** 2)})
    table = pd.DataFrame(rows)
    n = int(math.ceil(table["Replications needed"].max() / 50) * 50)
    return n, "PILOT RUN\n\n" + text_table(table, 3) + f"\nReplications used in every scenario: {n}\n"


def compare_scenarios(n):
    results = {c: experiment(n, **kwargs) for c, kwargs in SCENARIOS.items()}
    names = [c for c in results["C0"].columns if c not in ("Customers", "Shift length (min)")]
    names += ["Customers", "Shift length (min)"]
    summary = pd.DataFrame({c: ["{:.2f} ± {:.2f}".format(*ci95(results[c][i])) for i in names] for c in SCENARIOS})
    summary.insert(0, "Indicator", names)

    pairs = [("Failures, without rerouting", "C0", "C2"), ("Rerouting only on failure", "C2", "C3"),
             ("Dynamic rerouting", "C2", "C4"), ("Dynamic x only on failure", "C3", "C4"),
             ("Proposed x no failures and no rerouting", "C0", "C4"),
             ("Failures, with dynamic rerouting", "C1", "C4")]
    rows = []
    for name, base, new in pairs:                # paired by replication (common random numbers)
        before, after = results[base]["Mean wait (min)"], results[new]["Mean wait (min)"]
        mean, half = ci95(after - before)
        rows.append({"Effect": name, "Scenarios": f"{base} -> {new}", "Before (min)": before.mean(),
                     "After (min)": after.mean(), "Difference (min)": mean, "95% CI (+/-)": half,
                     "Change (%)": 100 * mean / before.mean(), "Shifts improved (%)": 100 * (after < before).mean()})

    T = results["C4"]["Shift length (min)"].mean()
    theory = pd.DataFrame([{
        "Server": f"S{s}", "Availability, theory (%)": 100 * MTBF[s] / (MTBF[s] + REPAIR[s].mean()),
        "Availability, SimPy (%)": results["C4"][f"Availability S{s} (%)"].mean(),
        "Failures per shift, theory": T / (MTBF[s] + REPAIR[s].mean()),
        "Failures per shift, SimPy": results["C4"][f"Failures S{s}"].mean()} for s in (1, 2)])
    plot_scenarios(results, n)
    return ("\n".join(f"{LABEL[c]}" for c in SCENARIOS) + f"\n\nINDICATORS (mean ± 95% CI, {n} shifts of 8 h)\n\n"
            + text_table(summary) + "\nPAIRED COMPARISONS OF THE MEAN WAIT\n\n" + text_table(pd.DataFrame(rows))
            + "\nAVAILABILITY AND NUMBER OF FAILURES (C4)\n\n" + text_table(theory))


BANDS = [("No wait", None, 0), ("up to 1 min", 0, 1), ("1 to 2 min", 1, 2),
         ("2 to 3 min", 2, 3), ("3 to 5 min", 3, 5), ("over 5 min", 5, math.inf)]


def wait_distribution(n):
    shares, rows = {}, []
    for c in ("C2", "C4"):
        w = np.concatenate([replication(r, **SCENARIOS[c])[1]["Wait"].to_numpy() for r in range(n)])
        shares[c] = [100 * np.mean(w <= TOL) if low is None else 100 * np.mean((w > low + TOL) & (w <= high + TOL))
                     for _, low, high in BANDS]
        rows.append({"Scenario": LABEL[c], "Customers": len(w), "No wait (%)": shares[c][0],
                     "Over 2 min (%)": 100 * np.mean(w > 2 + TOL), "Over 5 min (%)": 100 * np.mean(w > 5 + TOL),
                     "Longest wait (min)": w.max()})
    plot_distribution(shares, n)
    return "\nWAIT OF EACH CUSTOMER\n\n" + text_table(pd.DataFrame(rows))


def sensitivity(n):
    """Availability A from 80% to 98%: keeps the repair time and sets MTBF = MTTR * A / (1 - A)."""
    rows = []
    for A in (0.80, 0.85, 0.90, 0.95, 0.98):
        mtbf = {s: REPAIR[s].mean() * A / (1 - A) for s in (1, 2)}
        for rule in RULES:
            mean, half = ci95(experiment(n, rule=rule, failures=True, mtbf=mtbf)["Mean wait (min)"])
            rows.append({"Availability (%)": 100 * A, "MTBF S1 (min)": mtbf[1], "MTBF S2 (min)": mtbf[2],
                         "Rule": RULES[rule], "Mean wait (min)": mean, "95% CI (+/-)": half})
    data = pd.DataFrame(rows)
    wide = data.pivot(index="Availability (%)", columns="Rule", values="Mean wait (min)")[list(RULES.values())]
    wide["Reduction with dynamic rerouting (%)"] = 100 * (1 - wide[RULES["dynamic"]] / wide[RULES["none"]])
    plot_sensitivity(data, n)
    save_text("04_sensitivity.txt", f"MEAN WAIT (min) FOR EACH AVAILABILITY, {n} shifts per point\n",
              text_table(wide.reset_index()), text_table(data))


# ============================================================================
# 9. CHARTS
# ============================================================================
def plot_gantt(model, df):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    y, type_color = {1: 1.0, 2: 0.0}, {1: COLOR["blue"], 2: COLOR["orange"]}
    for f in model.failures:
        ax.barh(y[f["Server"]], f["End"] - f["Start"], left=f["Start"], height=0.56, color="white",
                edgecolor=COLOR["failure"], hatch="////", linewidth=1.2, zorder=2)
        ax.text((f["Start"] + f["End"]) / 2, y[f["Server"]] + 0.40, "failure", ha="center", va="bottom",
                fontsize=8.5, color=COLOR["ink2"])
    for _, c in df.iterrows():
        row = y[c["Server"]]
        for a, b in c["Intervals"]:
            ax.barh(row, b - a, left=a, height=0.56, color=type_color[c["Type"]],
                    edgecolor=COLOR["background"], linewidth=2, zorder=3)
        a, b = c["Intervals"][0]
        ax.text((a + b) / 2, row, f"C{c['Customer']}" + ("*" if c["Rerouted"] else ""), ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold", zorder=4)
        if c["Wait"] > 0:
            line = row - 0.36 - 0.07 * (c["Customer"] % 2)
            ax.plot([c["Arrival"], c["Start"]], [line, line], color=COLOR["ink2"], lw=1.2, zorder=2)
            ax.plot([c["Arrival"]], [line], marker="|", color=COLOR["ink2"], ms=6)
            ax.plot([c["Start"]], [line], marker=">", color=COLOR["ink2"], ms=4)
    ax.set_yticks([1, 0], ["Server 1", "Server 2"])
    ax.set_ylim(-0.75, 1.65)
    ax.set_xlim(0, 32)
    ax.set_xlabel("Time (min)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Example of the assignment: services, failures and waits (* = rerouted customer)")
    ax.legend(handles=[Patch(color=COLOR["blue"], label="Type 1 service"),
                       Patch(color=COLOR["orange"], label="Type 2 service"),
                       Patch(facecolor="white", edgecolor=COLOR["failure"], hatch="////", label="Failure (repair)"),
                       Line2D([0], [0], color=COLOR["ink2"], lw=1.2, label="Wait in the queue")],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    save_figure(fig, "example_gantt.png")


def plot_scenarios(results, n):
    order = list(SCENARIOS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
    for ax, name, title in zip(axes, ["Mean wait (min)", "Customers who wait (%)"],
                               ["Mean wait in the queue (min)", "Customers who wait (%)"]):
        values = [ci95(results[c][name]) for c in order]
        top = max(m + h for m, h in values)
        for i, (c, (m, h)) in enumerate(zip(order, values)):
            ax.hlines(i, 0, m, color=COLOR["grid"], lw=6, zorder=1)
            ax.errorbar(m, i, xerr=h, fmt="o", color=COLOR["blue"] if c == "C4" else COLOR["gray"], ms=8,
                        capsize=3, elinewidth=1.4, mec=COLOR["background"], mew=2, zorder=3)
            ax.text(m + top * 0.04 + h, i, f"{m:.2f}", va="center", fontsize=9, color=COLOR["ink"])
        ax.set_xlim(0, top * 1.22)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [LABEL[c] for c in order])
    axes[0].invert_yaxis()
    fig.suptitle(f"Performance of each scenario (mean and 95% CI, {n} shifts of 8 h)", x=0.01, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "scenarios.png")


def plot_distribution(shares, n):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(BANDS))
    for k, (c, color, name) in enumerate([("C2", COLOR["orange"], "C2 · failures, no rerouting"),
                                          ("C4", COLOR["blue"], "C4 · failures, dynamic rerouting")]):
        bars = ax.bar(x + (k - 0.5) * 0.38, shares[c], width=0.36, color=color, label=name, zorder=3)
        for bar, v in zip(bars, shares[c]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", fontsize=9,
                    color=COLOR["ink"])
    ax.set_xticks(x, [b[0] for b in BANDS])
    ax.set_ylabel("Customers (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title(f"Wait of each customer ({n} shifts per scenario)")
    save_figure(fig, "wait_distribution.png")


def plot_sensitivity(data, n):
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    colors = dict(zip(RULES.values(), [COLOR["orange"], COLOR["aqua"], COLOR["blue"]]))
    for rule, g in data.groupby("Rule", sort=False):
        x, y, h = g["Availability (%)"], g["Mean wait (min)"], g["95% CI (+/-)"]
        ax.fill_between(x, y - h, y + h, color=colors[rule], alpha=0.12, lw=0)
        ax.plot(x, y, marker="o", color=colors[rule], label=rule, mec=COLOR["background"], mew=1.5)
        ax.text(x.iloc[0] - 0.4, y.iloc[0], f"{y.iloc[0]:.2f}", ha="right", va="center", fontsize=8.5,
                color=COLOR["ink2"])
    base = 100 * MTBF[1] / (MTBF[1] + REPAIR[1].mean())
    ax.axvline(base, color=COLOR["light_gray"], lw=1)
    ax.text(base + 0.3, data["Mean wait (min)"].max(), f"base scenario\n(A = {base:.1f}%)", ha="left", va="top",
            fontsize=8.5, color=COLOR["ink2"])
    ax.set_xlim(77.5, 99.5)
    ax.set_xticks([80, 85, 90, 95, 98])
    ax.set_xlabel("Availability of the servers (%)")
    ax.set_ylabel("Mean wait in the queue (min)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title(f"Mean wait and server availability (mean and 95% CI, {n} shifts per point)")
    save_figure(fig, "sensitivity.png")


# ============================================================================
# 10. MAIN
# ============================================================================
def main():
    verify_example()
    cases = edge_cases()
    if "--verify" in sys.argv[1:]:
        print(cases)
        return
    save_text("02_verification_validation.txt", cases, goodness_of_fit(), compare_with_lindley())
    n, pilot = choose_replications()
    save_text("03_scenarios.txt", pilot, compare_scenarios(n), wait_distribution(n))
    sensitivity(n)


if __name__ == "__main__":
    main()
