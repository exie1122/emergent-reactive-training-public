import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

systems = ['0.5 m/s request', '1.0 m/s request']
series = [('Ours', [24, 24]),
          ('SJTU / DiffPhysDrone (released checkpoint)', [15, 17])]
themes = dict(
    light=dict(surface='#ffffff', text='#191919', muted='#666666', grid='#e6e6e6', colors=['#257de0', '#f47230']),
    dark=dict(surface='#0d1117', text='#efefef', muted='#9c9c9c', grid='#30363d', colors=['#338ced', '#e76624']))

for mode, t in themes.items():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(8.0, 3.3), dpi=100)
    fig.patch.set_facecolor(t['surface']); ax.set_facecolor(t['surface'])
    bar, gap = 0.22, 0.04
    for j, (label, values) in enumerate(series):
        for i, value in enumerate(values):
            y = i + (j - 0.5) * (bar + gap)
            ax.barh(y, value, height=bar, color=t['colors'][j], label=label if i == 0 else None)
            ax.text(value + 0.35, y, f'{value} / 24', va='center', ha='left', color=t['text'], fontsize=10)
    ax.set_yticks(range(len(systems)), systems, color=t['text'])
    ax.invert_yaxis()
    ax.set_xlim(0, 27.5); ax.set_xticks([0, 6, 12, 18, 24])
    ax.tick_params(axis='x', colors=t['muted'], length=0); ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=t['grid'], linewidth=1); ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel('Successful flights out of 24 doorway cases, same stereo depth for both', color=t['muted'])
    ax.set_title('Doorway benchmark: ours vs SJTU / DiffPhysDrone', loc='left', color=t['text'], fontsize=13, pad=44)
    legend = ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9.5,
                       handlelength=1.0, handleheight=1.0, borderaxespad=0.2)
    for text in legend.get_texts():
        text.set_color(t['text'])
    fig.tight_layout()
    fig.savefig(f'docs/figures/sjtu_benchmark_{mode}.svg', facecolor=t['surface'])
    fig.savefig(f'{sys.argv[1]}/sjtu_benchmark_{mode}.png', facecolor=t['surface'])
    plt.close(fig)
print('ok')
