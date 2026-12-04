"""Vẽ các chênh lệch paired return C11 từ kết quả baseline đã lưu."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy


REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / 'archive' / 'c11_v6_baseline'


def plot_panel(ax, labels, series, title, subtitle):
    ax.set_facecolor('#f5f8fb')
    ax.set_title(subtitle, loc='left', fontsize=9, color='#465973', pad=10)
    ax.annotate(title, (0, 1), xycoords='axes fraction', xytext=(0, 24),
                textcoords='offset points', fontsize=14, fontweight='bold',
                color='#172945', ha='left', va='bottom')
    ax.axvline(0, color='#76879a', linewidth=1.1, linestyle='--', zorder=2)
    for i, (name, color, marker, values) in enumerate(series):
        y = [j + (i - 1) * 0.20 for j in range(len(labels))]
        ax.hlines(y, [lo for _, lo, _ in values], [hi for _, _, hi in values],
                  color=color, linewidth=2, zorder=3)
        ax.scatter([mean for mean, _, _ in values], y, marker=marker, s=39,
                   color=color, edgecolors='white', linewidths=0.65,
                   label=name, zorder=4)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis='x', color='#dde5ed', linewidth=0.7)
    ax.tick_params(axis='both', length=0, labelsize=9, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel('Chênh lệch raw return', fontsize=9, color='#465973')
    legend_anchor = offset_copy(ax.transAxes, fig=ax.figure, y=-38, units='points')
    ax.legend(loc='upper left', bbox_to_anchor=(0, 0), bbox_transform=legend_anchor, ncol=3,
              frameon=False, borderaxespad=0, fontsize=8.7,
              handletextpad=0.3, columnspacing=1.3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out',
        type=Path,
        default=REPO / 'docs' / 'figures' / 'c11-paired-returns.png',
        help='Đường dẫn file ảnh đầu ra',
    )
    args = parser.parse_args()

    gpu_run = BASELINE / 'kaggle_run_c11_20261103' / 'raw_seed_analysis.json'
    pilot_run = BASELINE / 'kaggle_c11_calibration_pilot' / 'audit_results.json'
    gpu = json.loads(gpu_run.read_text(encoding='utf-8'))['datasets']
    pilot = json.loads(pilot_run.read_text(encoding='utf-8'))['datasets']

    gpu_series = []
    for pair, label, color, marker in (
        ('proposal_p10 vs task', 'Proposal − BC head0', '#06766f', 'o'),
        ('guard_p10 vs proposal_p10', 'Guard − proposal', '#af471b', 'D'),
        ('guard_p10 vs bc_ensemble', 'Guard − BC ensemble', '#5145a6', 's'),
    ):
        rows = [entry['pairs'][pair] for entry in gpu.values()]
        points = [(row['raw_delta_mean'], *row['raw_delta_ci95_seed']) for row in rows]
        gpu_series.append((label, color, marker, points))

    pilot_series = []
    for mode, label, color, marker in (
        ('task', 'Gate − BC head0', '#06766f', 'o'),
        ('proposal_p10', 'Gate − proposal', '#af471b', 'D'),
        ('bc_ensemble', 'Gate − BC ensemble', '#5145a6', 's'),
    ):
        rows = [entry['pairs'][mode] for entry in pilot.values()]
        points = [(row['mean'], *row['ci95']) for row in rows]
        pilot_series.append((label, color, marker, points))

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.5),
                             gridspec_kw={'height_ratios': [1.65, 1]})
    fig.subplots_adjust(left=0.21, right=0.97, top=0.82, bottom=0.18, hspace=0.96)
    fig.text(0.06, 0.96, 'TALP-C11 | Hiệu quả chọn hành động',
             fontsize=19, fontweight='bold', color='#172945', va='top')
    plot_panel(axes[0], list(gpu), gpu_series,
               'C11 v6 trên Kaggle', '5 dataset · 8 training seed · 100 reset mỗi seed và mode')
    plot_panel(axes[1], list(pilot), pilot_series,
               'Pilot hiệu chỉnh factual TD', '2 dataset · 8 checkpoint seed · 20 reset mỗi seed và mode')
    fig.text(0.06, 0.038,
             'Điểm là trung bình ghép cặp, thanh là khoảng bootstrap 95% theo training seed.\n'
             'Các so sánh dùng panel development cố định.',
             fontsize=9, color='#465973', linespacing=1.35)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
