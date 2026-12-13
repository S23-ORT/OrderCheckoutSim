# Order Module Checkout Simulation (Variant C)

A discrete-event simulation, built with **SimPy**, of an online store's Order Module.
It is used to choose how many service instances **c** to run so that the average
checkout wait stays **below 30 seconds** without paying for idle servers.

## Result in one line

**Recommend c = 5.** Average wait 5.4 s (95% CI ± 1.2 s). With c = 4, failures push
the average wait to 36 s, above the target. c = 3 is unstable (ρ = 1.11).

## How to run

You need Python 3.9 or newer.

```bash
git clone https://github.com/<team-account>/order-module-sim.git
cd order-module-sim
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/analytic.py          # P1: utilization and stability for c = 3..6
python src/model.py             # quick check: one replication for c = 3, 4, 5
python src/experiments.py       # P2 + P3: everything (about 15-30 s)
python src/experiments.py --reps 20   # the minimum number of replications
```

`experiments.py` writes:

| File | Content |
|---|---|
| `results/p1_analytic.csv` | ρ, stability, M/M/c wait, Variant C effective ρ |
| `results/p2_verification.csv` | simulated vs theoretical utilization and wait |
| `results/p3_replications.csv` | one row per replication |
| `results/p3_summary.csv` | mean and 95% confidence half-width for each c |
| `results/p3_sensitivity.csv` | failure probability 0%, 1%, 5% |
| `results/figures/*.png` | the three figures used in the report |

Seeds are fixed (`BASE_SEED = 363000`), so every run gives the same numbers. The
same seed is used for every c (common random numbers).

To change a parameter, edit the constants at the top of `src/model.py`
(`LAM`, `MU`, `P_FAIL`, `RESTART_TIME`, `SIM_TIME`).

## Model summary

* **Entities:** Order (id, arrival time, attempts, total wait); Instance (state IDLE, BUSY or DOWN).
* **Events:** ARRIVAL, START_SERVICE, END_SERVICE, FAILURE, RESTART_DONE.
* **State variables:** Q(t) orders waiting, B(t) busy instances, D(t) down instances.
* **Failure rule (our reading of Variant C):** each processing attempt fails with
  probability 0.01, at a uniformly random point of its service time. The instance
  goes DOWN for 2 minutes. The interrupted order goes back to the **head** of the
  queue, because the queue is a `simpy.PriorityStore` ordered by original arrival time.
* **Statistics:** average wait (all queue visits of an order added together),
  maximum and time-average queue length, utilization (busy instance-minutes ÷
  c × 60), share of time instances are down, share of orders waiting more than 30 s.
