"""Summarize outcomes by run, validating that each long draw matches the short evaluation."""
from pathlib import Path
import csv
from statistics import mean

ROOT = Path(__file__).resolve().parent / 'team-sweep' / 'personal-soft-ac'


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def summarize(mode, seed):
    folder = ROOT / mode / f'seed-{seed}'
    short = read(folder / ('matched-final.csv' if mode == 'grouped' else 'audit-round-40/matched.csv'))
    long = read(folder / 'matched-long.csv')
    assert len(short) == len(long) == 15
    for a,b in zip(short,long):
        assert all(a[key] == b[key] for key in ['layout','seed','all_alive','alive','focal'])
    entropy = [float(row[f'entropy{i}']) for row in long for i in range(3)]
    predictions = [float(row[f'v{i}']) for row in long for i in range(3)]
    return dict(setting=mode, seed=seed, all40=sum(int(row['all_alive']) for row in short),
                all1400=sum(int(row['all_alive_final']) for row in long),
                shot_down40=sum(row['cause']=='shot_down' for row in short),
                entropy=mean(entropy), prediction=mean(predictions),
                absolute_error=mean(abs(v-h) for v,h in zip(predictions,entropy)),
                **{f'personal{i}':mean(float(row[f'entropy{i}']) for row in long) for i in range(3)})


if __name__ == '__main__':
    rows = []
    for mode in ['uniform','grouped']:
        scores = [summarize(mode, seed) for seed in range(3)]
        rows.extend(scores)
        for row in scores:
            print(row)
        print(mode, {key:round(mean(row[key] for row in scores),2) for key in list(scores[0])[5:]})
    with (ROOT / 'paired-summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
