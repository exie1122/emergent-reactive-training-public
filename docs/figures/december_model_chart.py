import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

textures = ['Rich texture', 'Repeated pattern', 'Low contrast, milder', 'Low contrast, severe']
series = [('Newest model (December 15)', [27, 20, 25, 5]),
          ('Previous best model (December 13)', [28, 19, 19, 3])]
blind = 4  # finishes of 32 by a camera-free straight line, per texture, on the development layouts
themes = dict(
    light=dict(surface='#ffffff', text='#191919', muted='#666666', grid='#e6e6e6', colors=['#257de0', '#f47230']),
    dark=dict(surface='#0d1117', text='#efefef', muted='#9c9c9c', grid='#30363d', colors=['#338ced', '#e76624']))

for mode, t in themes.items():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=100)
    fig.patch.set_facecolor(t['surface']); ax.set_facecolor(t['surface'])
    bar, gap = 0.22, 0.04
    for j, (label, values) in enumerate(series):
        for i, value in enumerate(values):
            y = i + (j - 0.5) * (bar + gap)
            ax.barh(y, value, height=bar, color=t['colors'][j], label=label if i == 0 else None)
            ax.text(value + 0.4, y, f'{value:g}', va='center', ha='left', color=t['text'], fontsize=10)
    ax.axvline(blind, color=t['muted'], linewidth=1, linestyle=(0, (3, 3)),
               label='Straight line flown without the camera (practice layouts)')
    ax.set_yticks(range(len(textures)), textures, color=t['text'])
    ax.invert_yaxis()
    ax.set_xlim(0, 34.5); ax.set_xticks([0, 8, 16, 24, 32])
    ax.tick_params(axis='x', colors=t['muted'], length=0); ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=t['grid'], linewidth=1); ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel('Successful flights out of 32 unseen forest layouts', color=t['muted'])
    ax.set_title('Newest model against the previous best, by bark texture', loc='left', color=t['text'],
                 fontsize=13, pad=58)
    legend = ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=9.5,
                       handlelength=1.0, handleheight=1.0, borderaxespad=0.2)
    for text in legend.get_texts():
        text.set_color(t['text'])
    fig.tight_layout()
    fig.savefig(f'docs/figures/december_model_{mode}.svg', facecolor=t['surface'], metadata={'Date': None})
    fig.savefig(f'{sys.argv[1]}/december_model_{mode}.png', facecolor=t['surface'])
    plt.close(fig)
print('ok')
