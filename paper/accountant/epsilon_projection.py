# User-level DP-FedAvg: how much privacy (epsilon) would national-scale training spend?
#
# Each round samples users independently with probability q = m / N (Poisson sampling), clips each
# user's update to L2 norm C, and adds Gaussian noise with standard deviation z * C to the SUM of the
# clipped updates (noise multiplier z, noise on the sum). Over T rounds, a privacy accountant gives
# the user-level (epsilon, delta), with delta = 1 / N.
#
# Two accountants from Google's dp_accounting library (version printed below):
#   PLD  privacy loss distributions: tight; this is what the paper's table reports
#   RDP  Renyi DP: a valid but looser upper bound (shown for comparison)
#
# Which z? Our laptop runs used m = 10 users per round. What limits training is the noise on the
# AVERAGED update, about z * C / m per coordinate. Our z = 0.02, m = 10 run trained fine with noise
# 0.002 * C on the average. A cohort of m users gets the same noise on the average with z = 0.002 * m.
# This is a projection: we did not train at that scale.
#
#   python epsilon_projection.py

import importlib.metadata
import dp_accounting
from dp_accounting import pld, rdp

POPULATIONS = [1_000_000, 10_000_000]
USERS_PER_ROUND = [1_000, 10_000]
ROUNDS = [20, 500, 2000, 5000]
NOISE_ON_AVERAGE_TOLERATED = 0.02 / 10   # z / m from our z = 0.02, m = 10 run


def event(noise_multiplier, sampling_rate, rounds):
    one_round = dp_accounting.PoissonSampledDpEvent(sampling_rate, dp_accounting.GaussianDpEvent(noise_multiplier))
    return dp_accounting.SelfComposedDpEvent(one_round, rounds)


def epsilon_pld(noise_multiplier, sampling_rate, rounds, delta):
    accountant = pld.PLDAccountant(value_discretization_interval=1e-4)
    accountant.compose(event(noise_multiplier, sampling_rate, rounds))
    return accountant.get_epsilon(delta)


def epsilon_rdp(noise_multiplier, sampling_rate, rounds, delta):
    accountant = rdp.RdpAccountant()   # default orders (up to 1024)
    accountant.compose(event(noise_multiplier, sampling_rate, rounds))
    return accountant.get_epsilon(delta)


print("dp_accounting", importlib.metadata.version("dp-accounting"))
print(f"{'N':>11} {'m':>7} {'z':>5} {'rounds':>7} {'eps PLD':>8} {'eps RDP':>8}")
for population in POPULATIONS:
    delta = 1 / population
    for users_per_round in USERS_PER_ROUND:
        z = NOISE_ON_AVERAGE_TOLERATED * users_per_round
        q = users_per_round / population
        for rounds in ROUNDS:
            print(f"{population:>11,} {users_per_round:>7,} {z:>5.1f} {rounds:>7} "
                  f"{epsilon_pld(z, q, rounds, delta):>8.3f} {epsilon_rdp(z, q, rounds, delta):>8.3f}")

print()
print("weaker noise (our z = 0.005 level): z = 0.5, m = 1,000 of N = 1,000,000")
for rounds in ROUNDS:
    print(f"  {rounds:>5} rounds: eps PLD {epsilon_pld(0.5, 1e-3, rounds, 1e-6):.2f}, RDP {epsilon_rdp(0.5, 1e-3, rounds, 1e-6):.2f}")
print()
print("our laptop runs (m = 10 of 100, 20 rounds, delta = 1e-2), RDP:")
for z in [0.005, 0.02]:
    print(f"  z = {z}: eps = {epsilon_rdp(z, 0.1, 20, 1e-2):.3g}")
