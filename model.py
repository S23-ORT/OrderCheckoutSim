from dataclasses import dataclass, field

import numpy as np
import simpy

LAM = 20.0
MU = 6.0 
P_FAIL = 0.01 
RESTART_TIME = 2.0
SIM_TIME = 60.0 
TARGET_WAIT = 0.5 


@dataclass
class Order:
    oid: int
    arrival: float
    attempts: int = 0
    queued_since: float = 0.0
    wait: float = 0.0 


@dataclass
class Stats:
    c: int
    sim_time: float
    waits: list = field(default_factory=list)  
    q_times: list = field(default_factory=lambda: [0.0])
    q_values: list = field(default_factory=lambda: [0])
    busy_time: float = 0.0   
    down_time: float = 0.0  
    arrivals: int = 0
    completed: int = 0
    failures: int = 0

    def record_queue(self, t, q):
        self.q_times.append(t)
        self.q_values.append(q)

    def avg_wait(self):
        return float(np.mean(self.waits)) if self.waits else 0.0

    def max_queue(self):
        return int(max(self.q_values))

    def time_avg_queue(self):
        t = np.append(self.q_times, self.sim_time)
        return float(np.sum(np.diff(t) * np.array(self.q_values)) / self.sim_time)

    def utilization(self):
        return self.busy_time / (self.c * self.sim_time)

    def down_fraction(self):
        return self.down_time / (self.c * self.sim_time)

    def share_over_target(self):
        if not self.waits:
            return 0.0
        return float(np.mean(np.array(self.waits) > TARGET_WAIT))


class OrderModule:

    def __init__(self, env, c, rng, lam=LAM, mu=MU, p_fail=P_FAIL,
                 restart_time=RESTART_TIME, sim_time=SIM_TIME):
        self.env, self.c, self.rng = env, c, rng
        self.lam, self.mu = lam, mu
        self.p_fail, self.restart_time = p_fail, restart_time
        self.sim_time = sim_time
        self.queue = simpy.PriorityStore(env)
        self.stats = Stats(c=c, sim_time=sim_time)
        self.state = ["IDLE"] * c
        env.process(self.arrivals())
        for i in range(c):
            env.process(self.instance(i))

    def _clip(self, start, length):
        return max(0.0, min(start + length, self.sim_time) - start)

    def _put(self, order):
        order.queued_since = self.env.now
        self.queue.put(simpy.PriorityItem((order.arrival, order.oid), order))
        waiting = max(0, len(self.queue.items) - len(self.queue.get_queue))
        self.stats.record_queue(self.env.now, waiting)

    def arrivals(self):
        oid = 0
        while True:
            yield self.env.timeout(self.rng.exponential(1.0 / self.lam))
            oid += 1
            self.stats.arrivals += 1
            self._put(Order(oid=oid, arrival=self.env.now))

    def instance(self, i):
        while True:
            item = yield self.queue.get()
            order = item.item
            now = self.env.now
            self.stats.record_queue(now, len(self.queue.items))
            order.wait += now - order.queued_since
            order.attempts += 1
            self.state[i] = "BUSY"
            service = self.rng.exponential(1.0 / self.mu)
            fails = self.rng.random() < self.p_fail

            if not fails:
                self.stats.waits.append(order.wait)
                self.stats.busy_time += self._clip(now, service)
                yield self.env.timeout(service)
                self.stats.completed += 1
                self.state[i] = "IDLE"
            else:
                worked = service * self.rng.random()
                self.stats.busy_time += self._clip(now, worked)
                yield self.env.timeout(worked)
                self.stats.failures += 1
                self.state[i] = "DOWN"
                self._put(order)
                self.stats.down_time += self._clip(self.env.now,
                                                   self.restart_time)
                yield self.env.timeout(self.restart_time)
                self.state[i] = "IDLE"


def run_replication(c, seed, **kwargs):
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    sim_time = kwargs.get("sim_time", SIM_TIME)
    model = OrderModule(env, c, rng, **kwargs)
    env.run(until=sim_time)
    return model.stats


if __name__ == "__main__":
    for c in (3, 4, 5):
        s = run_replication(c, seed=1)
        print(f"c={c}: avg wait {s.avg_wait()*60:6.1f} s | max queue "
              f"{s.max_queue():3d} | utilization {s.utilization():.3f} | "
              f"down {s.down_fraction():.3f} | failures {s.failures}")
