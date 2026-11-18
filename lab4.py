import sys, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9})
from pathlib import Path

try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()
FILE_X = BASE / '-0.205_lvl_side_a_fast_data.bin'
FILE_Y = BASE / '0.225_lvl_side_a_fast_data.bin'
if len(sys.argv) == 3:
    FILE_X, FILE_Y = Path(sys.argv[1]), Path(sys.argv[2])
N = 14; RAD = 1 / 2**N; EPS = 0.05

def load(f):
    d = open(f, 'rb').read()
    n = int.from_bytes(d[2:4], 'little')
    fr = np.frombuffer(d[256:], dtype=np.uint8).reshape(n, 16400)
    return np.ascontiguousarray(fr[:, 16:]).view('<u2').reshape(n, 1024, 8)

def volts(code): return code / 16384 - 0.5


def elementary(I):
    pts = np.unique(np.concatenate([I[:, 0], I[:, 1]]))
    lo = np.sort(I[:, 0]); hi = np.sort(I[:, 1])
    mu = (np.searchsorted(lo, pts[:-1], 'right')
          - np.searchsorted(hi, pts[:-1], 'right'))
    return pts, mu

def mode_set(I):
    pts, mu = elementary(I)
    m = int(mu.max()); idx = np.where(mu == m)[0]
    comps = [[pts[idx[0]], pts[idx[0] + 1]]]
    for i in idx[1:]:
        a, b = pts[i], pts[i + 1]
        if a <= comps[-1][1]: comps[-1][1] = b
        else: comps.append([a, b])
    return np.array(comps), m

def medK(I):
    return np.array([np.median(I[:, 0]), np.median(I[:, 1])])

def medP(I):
    pts, mu = elementary(I); keep = mu > 0
    seg = np.stack([pts[:-1], pts[1:]], 1)[keep]; w = mu[keep]
    cum = np.cumsum(w); M = cum[-1]
    def at(j): return seg[np.searchsorted(cum, j, 'left')]
    if M % 2: return at((M + 1) // 2)
    a, b = at(M // 2), at(M // 2 + 1)
    return np.array([min(a[0], b[0]), max(a[1], b[1])])


def ext(I):
    return (I[:, 0].max(), I[:, 1].min(), I[:, 0].min(), I[:, 1].max())

def transform_ext(e, s, model):
    if model == 'a':
        return tuple(v + s for v in e)
    M, m, n_, x = e; pos = s > 0
    return (np.where(pos, s * M, s * m), np.where(pos, s * m, s * M),
            np.where(pos, s * n_, s * x), np.where(pos, s * x, s * n_))

def jk_ext(a, b):
    num = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
    den = np.maximum(a[3], b[3]) - np.minimum(a[2], b[2])
    return num / den

class Pair:
    def __init__(s, X, Y):
        s.X, s.Y = X, Y
        mx, _ = mode_set(X); my, _ = mode_set(Y)
        one = lambda iv: np.asarray(iv, float)[None, :]
        s.E = {'B.1': (ext(X), ext(Y)),
               'B.2': (ext(mx), ext(my)),
               'B.3': (ext(one(medK(X))), ext(one(medK(Y)))),
               'B.4': (ext(one(medP(X))), ext(one(medP(Y))))}
    def F(s, name, grid, model):
        ex, ey = s.E[name]
        return jk_ext(transform_ext(ex, np.asarray(grid, float), model), ey)

NAMES = ['B.1', 'B.2', 'B.3', 'B.4']
LAB = {'B.1': r'$J_i(s,X,Y)$', 'B.2': r'$J_i(s,\mathrm{mode}X,\mathrm{mode}Y)$',
       'B.3': r'$J_i(s,\mathrm{med}_KX,\mathrm{med}_KY)$',
       'B.4': r'$J_i(s,\mathrm{med}_PX,\mathrm{med}_PY)$'}
GRID = {'a': np.arange(-0.2, 0.8, 2e-6), 't': np.arange(-2.0, -0.1, 1e-5)}

def estimate(P, name, model, eps=EPS):
    g = GRID[model]; v = P.F(name, g, model)
    fm = v.max(); ids = np.where(v >= fm - 1e-12)[0]
    runs = np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
    run = max(runs, key=len); k = int(run[len(run) // 2])
    alpha = 0.0 if fm >= 0 else fm - eps * (fm - v.min())
    l = k
    while l > 0 and v[l - 1] >= alpha: l -= 1
    r = k
    while r < len(v) - 1 and v[r + 1] >= alpha: r += 1
    return v, g[k], fm, (g[l], g[r]), alpha

_CACHE = {}
def get_pair(ch=None, frames=slice(None)):
    if 'd' not in _CACHE: _CACHE['d'] = (load(FILE_X), load(FILE_Y))
    dx, dy = _CACHE['d']
    mk = lambda v: np.stack([v - RAD, v + RAD], 1)
    sel = (lambda d: d[frames, :, :]) if ch is None else (lambda d: d[frames, :, ch])
    Xv = sel(dx).astype(float).ravel(); Yv = sel(dy).astype(float).ravel()
    return Pair(mk(volts(Xv)), mk(volts(Yv)))

def analyze(P):
    st = {}
    for nm, I in (('X', P.X), ('Y', P.Y)):
        comps, mu = mode_set(I)
        st[nm] = dict(n=len(I), mean=float(I.mean()), mode=comps.tolist(), mu=mu,
                      ncomp=len(comps), medK=medK(I).tolist(), medP=medP(I).tolist(),
                      minlo=float(I[:, 0].min()), maxhi=float(I[:, 1].max()),
                      JK_sample=float(jk_ext(ext(I), ext(I))))
    res = {}
    for model in ('a', 't'):
        g = GRID[model]
        for name in NAMES:
            v, sm, fm, ci, alpha = estimate(P, name, model)
            bnd = bool(ci[0] <= g[0] + 1e-12 or ci[1] >= g[-1] - 1e-12)
            res[f'{model}_{name}'] = dict(s=float(sm), F=float(fm), lo=float(ci[0]),
                                          hi=float(ci[1]), alpha=float(alpha), boundary=bnd)
    return dict(stats=st, res=res)

def make_figs(P, tag, ana):
    st = ana['stats']
    for model in ('a', 't'):
        fig, ax = plt.subplots(2, 4, figsize=(16, 6.2))
        for j, name in enumerate(NAMES):
            v, sm, fm, ci, alpha = estimate(P, name, model); g = GRID[model]
            for row in (0, 1):
                a_ = ax[row, j]; a_.plot(g, v, lw=1)
                a_.axvline(sm, color='r', ls='--', lw=1, label=rf'$s_{{\max}}={sm:.6f}$')
                a_.axhline(alpha, color='gray', ls=':', lw=.8, label=rf'$\alpha={alpha:.3f}$')
                a_.axvspan(ci[0], ci[1], color='orange', alpha=.35, label='интервальная оценка')
                a_.set_xlabel(model); a_.grid(alpha=.3)
                if row == 0:
                    a_.set_title(f'{tag} | {name}: ' + LAB[name]); a_.set_ylabel('F')
                else:
                    w = max(3e-4 if model == 'a' else 9e-4, 4 * (ci[1] - ci[0]))
                    a_.set_xlim(sm - w, sm + w); a_.set_title('увеличено около $s_{\\max}$')
                    a_.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f'fig_{model}_{tag}.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a_, I, nm in ((ax[0], P.X, 'X'), (ax[1], P.Y, 'Y')):
        a_.hist(I.mean(1), bins=60, color='lightsteelblue')
        for key, c in (('mode', 'g'), ('medK', 'r'), ('medP', 'm')):
            a_.axvline(np.mean(np.asarray(st[nm][key])), color=c, lw=1.5, label=key)
        a_.set_title(f'{tag} {nm}: середины интервалов'); a_.set_xlabel('U, В'); a_.legend()
    fig.tight_layout(); fig.savefig(f'fig_hist_{tag}.png', dpi=150); plt.close(fig)

def make_compare_figs(P_all, P_one, result):
    for model in ('a', 't'):
        g = GRID[model]
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
        for j, name in enumerate(NAMES):
            a_ = ax[j]
            a_.plot(g, P_all.F(name, g, model), lw=1.2, color='C0', label='все кадры')
            a_.plot(g, P_one.F(name, g, model), lw=1.2, color='C1', label='1 кадр')
            a_.axvline(result['all']['res'][f'{model}_{name}']['s'], color='C0', ls='--', lw=1)
            a_.axvline(result['one']['res'][f'{model}_{name}']['s'], color='C1', ls='--', lw=1)
            a_.set_title(f'{name}: ' + LAB[name]); a_.set_xlabel(model); a_.set_ylabel('F')
            a_.grid(alpha=.3); a_.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f'fig_compare_{model}.png', dpi=150); plt.close(fig)

def make_channel_figs(ch_results):
    chs = list(ch_results.keys())
    for model in ('a', 't'):
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
        for j, name in enumerate(NAMES):
            a_ = ax[j]
            vals = [ch_results[c]['res'][f'{model}_{name}']['s'] for c in chs]
            x = np.arange(len(chs)); a_.plot(x, vals, 'o-', lw=1.2, color='C0')
            for xi, vi in zip(x, vals):
                a_.annotate(f'{vi:.4f}', (xi, vi), textcoords='offset points',
                            xytext=(0, 6), ha='center', fontsize=6)
            a_.set_xticks(x); a_.set_xticklabels([str(c) for c in chs], fontsize=8)
            a_.set_xlabel('канал'); a_.set_ylabel(model)
            a_.set_title(f'{name}: ' + LAB[name]); a_.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(f'fig_channels_{model}.png', dpi=150); plt.close(fig)

def channel_spread(ch_results, names=('B.2', 'B.3', 'B.4')):
    out = {}; chs = [c for c in ch_results if c != 'all']
    for model in ('a', 't'):
        for name in names:
            vals = np.array([ch_results[c]['res'][f'{model}_{name}']['s'] for c in chs])
            out[f'{model}_{name}'] = dict(values=vals.tolist(), mean=float(vals.mean()),
                std=float(vals.std(ddof=0)), min=float(vals.min()), max=float(vals.max()),
                spread=float(vals.max() - vals.min()))
    return out


def _iv(lo, hi): return rf'[{lo:.5f};\,{hi:.5f}]'

def _tab_main(ana, caption, label):
    rows = []
    for nm in NAMES:
        ra, rt = ana['res'][f'a_{nm}'], ana['res'][f't_{nm}']
        rows.append(rf"{nm} & ${ra['s']:.5f}$ & ${ra['F']:.4f}$ & ${_iv(ra['lo'], ra['hi'])}$ "
                    rf"& ${rt['s']:.5f}$ & ${rt['F']:.4f}$ & ${_iv(rt['lo'], rt['hi'])}$ \\")
    return (r"\begin{table}[H]\centering\resizebox{\textwidth}{!}{%" "\n"
            r"\begin{tabular}{c c c c c c c}\toprule" "\n"
            r"$F$ & $\hat a$, В & $F_{\max}(a)$ & Интервал $a$ & $\hat t$ & $F_{\max}(t)$ & Интервал $t$ \\ \midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}}" "\n"
            rf"\caption{{{caption}}}\label{{{label}}}\end{{table}}" "\n")

def _tab_channels(ch_results, spread):
    rows = [rf"{c} & ${ch_results[c]['res']['a_B.3']['s']:.6f}$ & ${ch_results[c]['res']['t_B.3']['s']:.6f}$ \\"
            for c in range(8)]
    sa, st_ = spread['a_B.3'], spread['t_B.3']
    rows += [r"\midrule",
             rf"\textbf{{Все 8 каналов}} & $\mathbf{{{ch_results['all']['res']['a_B.3']['s']:.6f}}}$ "
             rf"& $\mathbf{{{ch_results['all']['res']['t_B.3']['s']:.6f}}}$ \\",
             rf"Среднее по 8 каналам & ${sa['mean']:.6f}$ & ${st_['mean']:.6f}$ \\",
             rf"Стандартное отклонение & ${sa['std']:.6f}$ & ${st_['std']:.6f}$ \\",
             rf"Размах (max$-$min) & ${sa['spread']:.6f}$ & ${st_['spread']:.6f}$ \\"]
    return (r"\begin{table}[H]\centering\begin{tabular}{c c c}\toprule" "\n"
            r"Канал & $\hat a$ (B.3), В & $\hat t$ (B.3) \\ \midrule" "\n" + "\n".join(rows) + "\n"
            r"\bottomrule\end{tabular}" "\n"
            r"\caption{Оценки по каждому каналу (100 кадров, B.3) и разброс по каналам}"
            r"\label{tab:channels}\end{table}" "\n")

def _tab_frames(a100, a1):
    rows = []
    for nm in NAMES:
        r = lambda A, m: A['res'][f'{m}_{nm}']['s']
        rows.append(rf"{nm} & ${r(a100,'a'):.5f}$ & ${r(a1,'a'):.5f}$ & ${r(a100,'t'):.5f}$ & ${r(a1,'t'):.5f}$ \\")
    return (r"\begin{table}[H]\centering\begin{tabular}{c c c c c}\toprule" "\n"
            r"$F$ & $\hat a$ (100 кадров) & $\hat a$ (1 кадр) & $\hat t$ (100 кадров) & $\hat t$ (1 кадр) \\ \midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}" "\n"
            r"\caption{Канал 0: оценки по 100 кадрам и по одному кадру}\label{tab:frames}\end{table}" "\n")

def write_tables(main, ch_results, spread, path='results_tables.tex'):
    cap = (r"Точечные оценки $\hat s$, значения $F_{\max}$ и интервальные оценки: информационное множество "
           r"$\{s: F(s)\ge 0\}$ (8.11), а при $F_{\max}<0$ — множество уровня $\alpha=F_{\max}-\varepsilon$ (8.24), "
           r"$\varepsilon=0.05$. ")
    txt = (_tab_main(ch_results['all'], cap + r"Все 8 каналов, 100 кадров, $n=819\,200$.", 'tab:results_all') + "\n"
           + _tab_main(ch_results[0], cap + r"Канал 0, 100 кадров, $n=102\,400$.", 'tab:results_chan0') + "\n"
           + _tab_channels(ch_results, spread) + "\n"
           + _tab_frames(main['chan0_allframes'], main['chan0_1frame']))
    open(path, 'w', encoding='utf-8').write(txt)

if __name__ == '__main__':
    main = {'rad': RAD,
            'chan0_allframes': analyze(get_pair(0)),
            'allchan_allframes': analyze(get_pair(None)),
            'allchan_1frame': analyze(get_pair(None, slice(0, 1))),
            'chan0_1frame': analyze(get_pair(0, slice(0, 1)))}
    ch_results = {ch: analyze(get_pair(ch)) for ch in range(8)}
    ch_results['all'] = main['allchan_allframes']

    make_figs(get_pair(0), 'chan0_all', main['chan0_allframes'])
    make_figs(get_pair(None), 'allchan_all', main['allchan_allframes'])
    make_figs(get_pair(0, slice(0, 1)), 'chan0_one', main['chan0_1frame'])
    make_figs(get_pair(None, slice(0, 1)), 'allchan_one', main['allchan_1frame'])
    make_compare_figs(get_pair(0), get_pair(0, slice(0, 1)),
                      {'all': main['chan0_allframes'], 'one': main['chan0_1frame']})
    make_channel_figs(ch_results)

    spread = channel_spread(ch_results)
    json.dump({'rad': RAD, 'main': main, 'channels': {str(k): v for k, v in ch_results.items()},
               'spread': spread}, open('results_channels.json', 'w'), indent=1, ensure_ascii=False)
    write_tables(main, ch_results, spread)

    def show(title, ana):
        print(f'\n=== {title} ===')
        print(f"{'F':5}| {'a_hat':>10} {'Fmax':>8} {'a_lo':>10} {'a_hi':>10} | "
              f"{'t_hat':>10} {'Fmax':>8} {'t_lo':>10} {'t_hi':>10}")
        for nm in NAMES:
            ra, rt = ana['res'][f'a_{nm}'], ana['res'][f't_{nm}']
            print(f"{nm:5}| {ra['s']:10.6f} {ra['F']:8.4f} {ra['lo']:10.6f} {ra['hi']:10.6f}"
                  f"{'*' if ra['boundary'] else ' '}| {rt['s']:10.6f} {rt['F']:8.4f} {rt['lo']:10.6f} "
                  f"{rt['hi']:10.6f}{'*' if rt['boundary'] else ' '}")
    show('Все каналы, 100 кадров (* — интервал упёрся в границу сетки)', ch_results['all'])
    show('Канал 0, 100 кадров', ch_results[0])
    show('Канал 0, 1 кадр', main['chan0_1frame'])
    print('\nJK выборок X, Y (2.19), все каналы:',
          {k: round(v['JK_sample'], 4) for k, v in ch_results['all']['stats'].items()})
    print('Частота моды / число компонент:',
          {k: (v['mu'], v['ncomp']) for k, v in ch_results['all']['stats'].items()})
    print('\nCh | B.3 a, t')
    for ch in list(range(8)) + ['all']:
        print(f"{str(ch):3}| {ch_results[ch]['res']['a_B.3']['s']:10.6f} {ch_results[ch]['res']['t_B.3']['s']:10.6f}")
    print('\nГотово: results_channels.json, results_tables.tex, fig_*.png')