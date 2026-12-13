import numpy as np
import simpy

from model import OrderModule


class Traced(OrderModule):

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.env.process(self.watch())

    def watch(self):
        while True:
            busy = self.state.count("BUSY")
            down = self.state.count("DOWN")
            assert busy + down <= self.c, "more instances in use than exist"
            yield self.env.timeout(0.01)


def check(c, p_fail, seed):
    env = simpy.Environment()
    m = Traced(env, c, np.random.default_rng(seed), p_fail=p_fail,
               sim_time=600.0)
    env.run(until=600.0)
    s = m.stats
    waiting = len(m.queue.items)

    in_service = s.arrivals - s.completed - waiting
    assert 0 <= in_service <= c, (s.arrivals, s.completed, waiting)
    assert len(s.waits) >= s.completed
    assert len(s.waits) - s.completed <= c
    assert all(w >= 0 for w in s.waits)
    assert 0 <= s.utilization() <= 1 and 0 <= s.down_fraction() <= 1
    
    assert m.state.count("DOWN") <= s.failures
    if p_fail == 0:
        assert s.failures == 0 and s.down_time == 0
    return s


if __name__ == "__main__":
    for c in (3, 4, 5, 6):
        for p in (0.0, 0.01, 0.2):
            s = check(c, p, seed=c * 100 + int(p * 100))
            print(f"c={c} p={p:<4}: ok  arrivals={s.arrivals} "
                  f"completed={s.completed} failures={s.failures}")
    print("all checks passed")
