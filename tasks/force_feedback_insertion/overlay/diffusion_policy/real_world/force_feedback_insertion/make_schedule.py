"""Create the 48-trial interleaved test sheet before evaluation."""
import argparse
import csv
import random


def schedule(seed=20261124):
    rng = random.Random(seed)
    orders = [('A0', 'B0', 'A1', 'B1'), ('B0', 'A0', 'B1', 'A1'),
              ('A1', 'B1', 'A0', 'B0'), ('B1', 'A1', 'B0', 'A0')]
    configs = [(condition, n) for condition in ('normal', 'lateral', 'angular') for n in range(1, 5)]
    rng.shuffle(configs)
    rows = []
    for condition, n in configs:
        for model in orders[n - 1]:
            rows.append(dict(trial=len(rows) + 1, condition=condition,
                configuration=f'{condition}_{n:02d}', variant=model[0], seed=int(model[1]),
                dx_m='', dy_m='', angle_axis='', angle_rad='', checkpoint='',
                seated='', seating_evidence='', elapsed_s='', retries='',
                peak_force_N='', peak_torque_Nm='', overlimit_s='', failure_type='',
                trajectory='', force_log=''))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    rows = schedule()
    with open(args.output, 'x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
