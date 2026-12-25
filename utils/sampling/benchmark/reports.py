"""Compact workflow summaries; all trajectories remain in their source pools."""
import csv
import os
from pathlib import Path

from budding_yeast_v2.utils.experiments.curves import all_rounds_figure, performance_figure


NORMALIZED_FIELDS = {
    'NMSE': 'nmse', 'NRMSE': 'nrmse', 'NMAE': 'nmae', 'NMaxE': 'nmaxe',
    'valid_channel_r2': 'valid_channel_r2',
    **{key: key for key in (
        'mean_sample_nrmse', 'median_sample_nrmse', 'p90_sample_nrmse',
        'p95_sample_nrmse', 'worst_10pct_mean_nrmse', 'max_sample_nrmse', 'std_sample_nrmse',
    )},
}


def normalized_columns(summary):
    """Allow old summaries without reporting missing measurements as zero."""
    variables = summary.get('all_variables', {})
    return {column: summary.get(key, variables.get(column, ''))
            for column, key in NORMALIZED_FIELDS.items()}


def write_performance_csv(path, records):
    budget_fields = ('training_draw_slots', 'unique_training_inputs', 'optimizer_steps') if (
        records and 'training_draw_slots' in records[0]) else ()
    with Path(path).open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('round', 'training_rows', 'domain', 'metric_version',
                         'mean_bounded_vrmse', 'median_bounded_vrmse', 'p90_bounded_vrmse',
                         'mean_r2_pos', 'fit_pass_count', 'fit_pass_rate',
                         'MAE', 'RMSE', 'safe_sample_channel_rel_l2',
                         'six_group_accuracy', 'division_count_mae',
                         'Relative L2', 'MSE', 'Correlation', *budget_fields, *NORMALIZED_FIELDS))
        for row in records:
            for domain, values in row['metrics'].items():
                m = values['all_variables']
                writer.writerow((row['round'], row['training_rows'], domain,
                                 values.get('metric_version', 'historical_unspecified'),
                                 values.get('mean_bounded_vrmse', ''), values.get('median_bounded_vrmse', ''),
                                 values.get('p90_bounded_vrmse', ''), values.get('mean_r2_pos', ''),
                                 values.get('fit_pass_count', ''), values.get('fit_pass_rate', ''),
                                 m['MAE'], values.get('rmse', ''), values.get('safe_sample_channel_rel_l2', ''),
                                 values.get('six_group_accuracy', ''), values.get('division_count_mae', ''),
                                 m['Relative L2'], m['MSE'], m['Correlation'], *(row[k] for k in budget_fields),
                                 *normalized_columns(values).values()))


def save_progress_reports(directory, records, histories, contexts, round_dir):
    directory = Path(directory)
    all_rounds_figure(histories, directory/'loss.png', contexts)
    performance_figure(records, directory/'performance.png')
    write_performance_csv(directory/'performance.csv', records)
    # Atomic link update, no copies of final figures, CSVs or trajectories.
    if Path(round_dir) == directory:
        return
    temporary = directory/'._eval_next'
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(os.path.relpath(Path(round_dir)/'eval', directory), target_is_directory=True)
    os.replace(temporary, directory/'eval')
