# Two Queues with Dynamic Rerouting and Failures in SimPy

A discrete-event model of a service system with two queues and two servers that fail. It measures how much customers wait, and how much of that wait disappears when a customer can be sent to the other server.

First assignment of the Modeling and Simulation course (DEC7523), UFSC Araranguá, 2026.

## The system

- Customers arrive every 2 to 5 minutes. Type 1 (60%) prefers server 1, type 2 (40%) prefers server 2.
- A failure interrupts the service. After the repair, the customer continues only for the remaining time.
- With **dynamic rerouting**, a customer whose server is busy or broken goes to the other one, if it is idle.

![Example with two failures](figures/example_gantt.png)

## Results

Mean of 600 shifts of 8 hours, with a 95% confidence interval:

| Scenario | Failures | Rerouting | Mean wait (min) | Customers who wait |
|---|---|---|---|---|
| C0 | No | No | 1.42 ± 0.04 | 46.9% |
| C1 | No | Dynamic | 0.05 ± 0.00 | 3.1% |
| C2 | Yes | No | 2.19 ± 0.07 | 54.4% |
| C3 | Yes | Only on failure | 1.78 ± 0.05 | 50.9% |
| C4 | Yes | Dynamic | 0.22 ± 0.01 | 10.3% |

- Failures raise the mean wait by 54% when there is no rerouting.
- Dynamic rerouting cuts it by 90%. The system with failures and rerouting (C4) waits less than the one with no failures and no rerouting (C0).
- Rerouting only on failure gives about 21% of that gain. Most of the wait comes from one server being busy while the other is idle.

![Mean wait and availability](figures/sensitivity.png)

The gain holds for availabilities from 80% to 98%.

## Verification and validation

- The model reproduces the 11 customers of the example given in the assignment.
- Four automatic tests cover events at the same instant and two failures in one service.
- Without failures and rerouting, the mean wait agrees with the Lindley recursion inside the 95% interval.
- The random variates pass chi-square and Kolmogorov-Smirnov tests.

All the numbers are in [`results/`](results).

## Run

```sh
python -m pip install -r requirements.txt
python model/two_queue_simpy.py            # everything, about 3 minutes
python model/two_queue_simpy.py --verify   # only the example and the edge cases, fast
```

The random numbers come from a Park-Miller generator with a fixed seed, and every scenario uses the same draws, so the results are the same in every run.

## Limitations

The failure and repair times are our assumptions, not measured data. Rerouting takes no time and the queues have no limit.

## Structure

```
model/     the model, the experiments and the charts
results/   tables and event trace (text files)
figures/   charts
```

## Authors

Leticia Veran and Valentina Ragnini
