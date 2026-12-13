from math import factorial

from model import LAM, MU, P_FAIL, RESTART_TIME


def utilization(lam, mu, c):
    return lam / (c * mu)


def erlang_c(lam, mu, c):
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return 1.0
    top = a**c / factorial(c) / (1 - rho)
    bottom = sum(a**k / factorial(k) for k in range(c)) + top
    return top / bottom


def mmc_wq(lam, mu, c):
    if utilization(lam, mu, c) >= 1:
        return float("inf")
    return erlang_c(lam, mu, c) / (c * mu - lam)


def mmc_lq(lam, mu, c):
    return lam * mmc_wq(lam, mu, c)


def effective_service_time(mu=MU, p=P_FAIL, restart=RESTART_TIME):
    es = 1.0 / mu
    per_attempt = (1 - p) * es + p * (es / 2 + restart)
    return per_attempt / (1 - p)


def effective_mu(mu=MU, p=P_FAIL, restart=RESTART_TIME):
    return 1.0 / effective_service_time(mu, p, restart)


def table(cs=(3, 4, 5, 6)):
    rows = []
    mu_eff = effective_mu()
    for c in cs:
        rho = utilization(LAM, MU, c)
        rho_eff = utilization(LAM, mu_eff, c)
        rows.append({
            "c": c,
            "rho": rho,
            "stable": rho < 1,
            "Wq_mmc_s": mmc_wq(LAM, MU, c) * 60,
            "Lq_mmc": mmc_lq(LAM, MU, c),
            "rho_eff": rho_eff,
            "stable_eff": rho_eff < 1,
            "Wq_eff_approx_s": mmc_wq(LAM, mu_eff, c) * 60,
        })
    return rows


if __name__ == "__main__":
    print(f"lambda = {LAM}/min, mu = {MU}/min, offered load a = {LAM/MU:.3f}")
    print(f"Variant C: effective service time {effective_service_time():.4f} "
          f"min -> mu_eff = {effective_mu():.3f}/min")
    print(f"{'c':>2} {'rho':>6} {'stable':>7} {'Wq M/M/c (s)':>13} "
          f"{'rho_eff':>8} {'Wq approx (s)':>14}")
    for r in table():
        print(f"{r['c']:>2} {r['rho']:6.3f} {str(r['stable']):>7} "
              f"{r['Wq_mmc_s']:13.2f} {r['rho_eff']:8.3f} "
              f"{r['Wq_eff_approx_s']:14.2f}")
