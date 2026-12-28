"""Run one pilot batch with the executor's automatic process count."""
import argparse
import json
from pathlib import Path

from metaheuristics.experiments import read, run, token


def main():
    from experimental_analysis.report import validated

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', '--prefix', type=token, default='pilot-auto',
                        help='Experiment identifier for storage and resumption')
    args = parser.parse_args()
    cfg = read('configs/pilot.json')
    cfg['id'] = args.id
    session = run(cfg)
    records = validated(Path('experiments') / args.id)
    print(json.dumps(dict(experiment=args.id, workers=session['workers'],
                          runs=len(records), skipped=session['skipped'],
                          total_s=session['total_s'], warnings=session['warnings'])))


if __name__ == '__main__':
    main()
