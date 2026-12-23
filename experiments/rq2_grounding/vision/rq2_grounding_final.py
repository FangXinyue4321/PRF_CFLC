from project_paths import legacy_path, input_root, runtime_root
from pathlib import Path
import pandas as pd

from analysis.similarity import load_prf, compute_cflc

PAIR_PATH = Path(legacy_path('rq2/grounding_pairs.csv'))
RESULT_ROOT = Path(legacy_path('rq2_results'))
SUMMARY_OUTPUT = RESULT_ROOT / 'rq2_grounding_summary.xlsx'
DETAIL_OUTPUT = RESULT_ROOT / 'rq2_grounding_pair_details.xlsx'


def compute_one(row):
    path_a = Path(str(row['prf_path_A']))
    path_b = Path(str(row['prf_path_B']))
    if not path_a.is_file():
        raise FileNotFoundError(f'PRF A not found: {path_a}')
    if not path_b.is_file():
        raise FileNotFoundError(f'PRF B not found: {path_b}')
    prf_a = load_prf(path_a)
    prf_b = load_prf(path_b)
    result = compute_cflc(prf_a, prf_b)
    out = row.to_dict()
    out['CFLC'] = float(result['mean'])
    return out


def build_summaries(detail_df):
    outputs = {}
    specs = {
        'augmentation': ['dataset', 'architecture_A', 'comparison', 'augmentation_A', 'augmentation_B'],
        'training_epoch': ['dataset', 'architecture_A', 'augmentation_A', 'checkpoint_A', 'checkpoint_B', 'comparison'],
        'label_corruption': ['dataset', 'architecture_A', 'corruption_A', 'corruption_B', 'comparison'],
        'architecture': ['dataset', 'architecture_A', 'architecture_B', 'augmentation_A', 'comparison', 'pair_type'],
    }
    for experiment, group_cols in specs.items():
        df = detail_df[detail_df['experiment'] == experiment]
        if df.empty:
            continue
        outputs[experiment] = (
            df.groupby(group_cols, dropna=False)['CFLC']
              .agg(mean_CFLC='mean', std_CFLC='std', n_pairs='count')
              .reset_index()
        )
    return outputs


def save_outputs(results, failed):
    if not results:
        return
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    detail_df = pd.DataFrame(results)
    summaries = build_summaries(detail_df)

    with pd.ExcelWriter(DETAIL_OUTPUT, engine='openpyxl') as writer:
        for exp, df in detail_df.groupby('experiment', sort=False):
            df.to_excel(writer, sheet_name=exp[:31], index=False)
        if failed:
            pd.DataFrame(failed).to_excel(writer, sheet_name='failed_pairs', index=False)

    with pd.ExcelWriter(SUMMARY_OUTPUT, engine='openpyxl') as writer:
        for exp, df in summaries.items():
            df.to_excel(writer, sheet_name=exp[:31], index=False)


def main():
    print('=' * 80)
    print('RQ2 GROUNDING ANALYSIS')
    print('=' * 80)

    if not PAIR_PATH.is_file():
        raise FileNotFoundError(f'Grounding pair CSV not found: {PAIR_PATH}')

    pair_df = pd.read_csv(PAIR_PATH)
    print(f'Found {len(pair_df)} pairs.')

    results, failed = [], []
    experiments = list(pair_df['experiment'].drop_duplicates())

    for i, exp in enumerate(experiments, start=1):
        exp_df = pair_df[pair_df['experiment'] == exp]
        print()
        print(f'EXPERIMENT {i}/{len(experiments)}: {exp} ({len(exp_df)} pairs)')
        for j, (_, row) in enumerate(exp_df.iterrows(), start=1):
            try:
                result = compute_one(row)
                results.append(result)
                print(f"  {j}/{len(exp_df)} {row['pair_id']} CFLC={result['CFLC']:.6f}")
            except Exception as e:
                print(f"  [ERROR] {row['pair_id']}: {type(e).__name__}: {e}")
                failed.append({
                    'pair_id': row['pair_id'],
                    'experiment': exp,
                    'error_type': type(e).__name__,
                    'error_message': str(e),
                })

        save_outputs(results, failed)
        print(f'[SAVED AFTER EXPERIMENT] {exp}')

    if not results:
        raise RuntimeError('No grounding pair was analyzed successfully.')

    save_outputs(results, failed)
    print()
    print('=' * 80)
    print(f'Successful pairs : {len(results)}')
    print(f'Failed pairs     : {len(failed)}')
    print(f'Summary Excel    : {SUMMARY_OUTPUT}')
    print(f'Detail Excel     : {DETAIL_OUTPUT}')
    print('=' * 80)


if __name__ == '__main__':
    main()
