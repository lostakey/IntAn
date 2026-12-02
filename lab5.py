import math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = os.path.dirname(os.path.abspath(__file__))

class I:
    __slots__ = ("lo", "hi")
    def __init__(self, lo, hi=None):
        if hi is None: hi = lo
        self.lo, self.hi = float(lo), float(hi)
    @staticmethod
    def _r(lo, hi):
        return I(math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf))
    def __add__(s, o):
        o = o if isinstance(o, I) else I(o); return I._r(s.lo + o.lo, s.hi + o.hi)
    __radd__ = __add__
    def __neg__(s): return I(-s.hi, -s.lo)
    def __sub__(s, o):
        o = o if isinstance(o, I) else I(o); return I._r(s.lo - o.hi, s.hi - o.lo)
    def __rsub__(s, o): return (-s) + o
    def __mul__(s, o):
        o = o if isinstance(o, I) else I(o)
        p = [s.lo*o.lo, s.lo*o.hi, s.hi*o.lo, s.hi*o.hi]
        return I._r(min(p), max(p))
    __rmul__ = __mul__
    def sq(s):
        if s.lo >= 0: lo, hi = s.lo**2, s.hi**2
        elif s.hi <= 0: lo, hi = s.hi**2, s.lo**2
        else: lo, hi = 0.0, max(s.lo**2, s.hi**2)
        return I._r(lo, hi) if lo > 0 else I(0.0, math.nextafter(hi, math.inf))
    def mid(s): return 0.5*(s.lo + s.hi)
    def rad(s): return 0.5*(s.hi - s.lo)
    def wid(s): return s.hi - s.lo
    def mag(s): return max(abs(s.lo), abs(s.hi))
    def meet(s, o):
        lo, hi = max(s.lo, o.lo), min(s.hi, o.hi)
        return None if lo > hi else I(lo, hi)
    def inside_interior(s, o):          # s ⊂ int o
        return o.lo < s.lo and s.hi < o.hi
    def __repr__(s): return f"[{s.lo:.6f}, {s.hi:.6f}]"

def F_int(X, xc):
    x, y = X
    return [x - y.sq(), (x - xc).sq() + y.sq() - 1.0]

def J_int(X, xc):
    x, y = X
    return [[I(1.0), -2.0*y],
            [2.0*(x - xc), 2.0*y]]

def exact_roots(xc):
    D = 5 - 4*xc
    roots = []
    for sgn in (+1, -1):
        t = (2*xc - 1 + sgn*math.sqrt(D))/2
        if t > -1e-14:
            t = max(t, 0.0); y = math.sqrt(t)
            roots += [(t, y)] if y == 0 else [(t, y), (t, -y)]
    return roots

def krawczyk_step(X, xc):
    n = 2
    c = [v.mid() for v in X]
    Fc = F_int([I(ci) for ci in c], xc)
    J = J_int(X, xc)
    Jm = np.array([[J[i][j].mid() for j in range(n)] for i in range(n)])
    singular = abs(np.linalg.det(Jm)) < 1e-12
    Lam = np.eye(n) if singular else np.linalg.inv(Jm)
    # M = I - Lam*J(X)  (интервальная матрица)
    M = [[(I(1.0 if i == j else 0.0)
           - sum((Lam[i, k]*J[k][j] for k in range(1, n)), Lam[i, 0]*J[0][j]))
          for j in range(n)] for i in range(n)]
    rho = max(abs(np.linalg.eigvals(np.array([[M[i][j].mag() for j in range(n)]
                                              for i in range(n)]))))
    d = [X[j] - c[j] for j in range(n)]
    K = []
    for i in range(n):
        s = I(c[i]) - (Lam[i, 0]*Fc[0] + Lam[i, 1]*Fc[1])
        s = s + (M[i][0]*d[0] + M[i][1]*d[1])
        K.append(s)
    return K, rho, singular

def krawczyk(X0, xc, kmax=60, tol=1e-12):
    X = list(X0); hist = []
    for k in range(kmax):
        K, rho, sing = krawczyk_step(X, xc)
        exist = all(K[i].inside_interior(X[i]) for i in range(2))
        Xn = [X[i].meet(K[i]) for i in range(2)]
        hist.append(dict(k=k, X=X, K=K, rho=rho, exist=exist, sing=sing))
        if any(v is None for v in Xn):
            hist[-1]["Xn"] = None
            return hist, "пусто (корня в брусе нет)"
        hist[-1]["Xn"] = Xn
        dist = max(max(abs(Xn[i].lo-X[i].lo), abs(Xn[i].hi-X[i].hi)) for i in range(2))
        X = Xn
        if dist < tol:
            return hist, "стагнация (брус перестал меняться)"
    return hist, "достигнут kmax"

def width(X): return max(v.wid() for v in X)

def show(hist, reason, title, nmax=8):
    print(f"\n--- {title} ---")
    print(f"{'k':>2} {'X1^(k)':>24} {'X2^(k)':>24} {'wid':>10} {'rho':>7}  K⊂int X")
    for h in hist[:nmax]:
        X = h["X"]
        print(f"{h['k']:>2} {str(X[0]):>24} {str(X[1]):>24} {width(X):10.2e} {h['rho']:7.3f}  {h['exist']}")
    if len(hist) > nmax:
        print("  ...")
    last = hist[-1]; Xf = last["Xn"] if last.get("Xn") else None
    if Xf: print(f"итог ({len(hist)} шагов): {Xf[0]} x {Xf[1]}  wid={width(Xf):.2e}")
    print("остановка:", reason)

def draw_curves(ax, xc, xlim, ylim):
    y = np.linspace(-2.2, 2.2, 1500)
    ax.plot(y**2, y, "b-", lw=1.5, label=r"$f_1=0:\ x=y^2$")
    th = np.linspace(0, 2*np.pi, 800)
    ax.plot(xc + np.cos(th), np.sin(th), "r-", lw=1.5, label=r"$f_2=0$")
    for (x_, y_) in exact_roots(xc):
        ax.plot(x_, y_, "k*", ms=9)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_xlabel("x"); ax.set_ylabel("y")

def plot_boxes(hist, xc, fname, title):
    nb = len(hist) + 1
    cmap = plt.get_cmap("viridis")
    boxes = [hist[0]["X"]] + [h["Xn"] for h in hist if h.get("Xn")]
    X0 = boxes[0]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    for ax, zoom in zip(axs, (False, True)):
        if not zoom:
            xlim = (X0[0].lo - .6, X0[0].hi + .6); ylim = (X0[1].lo - .6, X0[1].hi + .6)
        else:
            Xz = boxes[min(len(boxes)-1, 4)]
            xlim = (Xz[0].lo - .5*Xz[0].wid() - 1e-3, Xz[0].hi + .5*Xz[0].wid() + 1e-3)
            ylim = (Xz[1].lo - .5*Xz[1].wid() - 1e-3, Xz[1].hi + .5*Xz[1].wid() + 1e-3)
        draw_curves(ax, xc, xlim, ylim)
        for k, B in enumerate(boxes[:12]):
            ax.add_patch(Rectangle((B[0].lo, B[1].lo), B[0].wid(), B[1].wid(), fill=False,
                                   ec=cmap(k/max(1, min(len(boxes), 12)-1)), lw=2 if k == 0 else 1.3,
                                   ls="-" if k == 0 else "--",
                                   label=f"$X^{{({k})}}$" if (not zoom and k < 6) else None))
        ax.set_title(("Общий вид" if not zoom else "Увеличение (около $X^{(4)}$)"))
        if not zoom: ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=130); plt.close(fig)

def main():
    start = {
        0.0: [I(0.3, 1.0), I(0.4, 1.2)],
        0.5: [I(0.5, 1.2), I(0.6, 1.2)],
        1.0: [I(0.85, 1.15), I(0.85, 1.15)],
        1.2: [I(0.8, 1.05), I(0.85, 1.1)],
    }
    allh = {}
    print("="*70, "\nЧАСТЬ A. Метод Кравчика для xc из {0, 0.5, 1.0, 1.2}\n", "="*70, sep="")
    for xc, X0 in start.items():
        print(f"\nxc={xc}: точные корни (x,y):", [(round(a,4), round(b,4)) for a, b in exact_roots(xc)])
        hist, why = krawczyk(X0, xc)
        allh[xc] = hist
        show(hist, why, f"xc={xc}, X0={X0[0]} x {X0[1]}")
        plot_boxes(hist, xc, f"fig_xc_{xc}.png", f"Метод Кравчика, $x_c={xc}$")

    print("\nxc=1.2, второй корень (0.4764, 0.6902):")
    h, w = krawczyk([I(0.43, 0.53), I(0.64, 0.74)], 1.2); show(h, w, "xc=1.2, X0=[0.43,0.53]x[0.64,0.74]")
    plot_boxes(h, 1.2, "fig_xc_1.2_root2.png", r"Метод Кравчика, $x_c=1.2$, второй корень")

    print("\nxc=1.0, точка касания (0,0): det J=2y(1+2(x-xc)) = 0")
    h, w = krawczyk([I(-0.1, 0.1), I(-0.1, 0.1)], 1.0); show(h, w, "xc=1, X0=[-0.1,0.1]x[-0.1,0.1]")
    plot_boxes(h, 1.0, "fig_xc_1.0_tangent.png", r"$x_c=1$: вырожденный корень (0,0)")

    fig, ax = plt.subplots(figsize=(7, 5))
    for xc, hist in allh.items():
        w = [width(hist[0]["X"])] + [width(h["Xn"]) for h in hist if h.get("Xn")]
        w = [max(v, 1e-17) for v in w][:20]
        ax.semilogy(range(len(w)), w, "o-", label=f"$x_c={xc}$")
    ax.set_xlabel("k"); ax.set_ylabel("wid $X^{(k)}$"); ax.grid(alpha=.3, which="both"); ax.legend()
    ax.set_title("Скорость сходимости метода Кравчика")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_convergence.png"), dpi=130); plt.close(fig)

    print("\n" + "="*70 + "\nЧАСТЬ B. Влияние X(0) (xc=0.5, корни (0.866, ±0.931))\n" + "="*70)
    tests = [
        ("узкий брус вокруг корня",          [I(0.8, 0.95),  I(0.85, 1.0)]),
        ("умеренный брус (хороший)",         [I(0.5, 1.2),   I(0.6, 1.2)]),
        ("широкий брус только y>0",          [I(0.0, 2.0),   I(0.1, 2.0)]),
        ("брус содержит y=0 (det J=0)",      [I(0.5, 1.2),   I(-0.3, 1.2)]),
        ("брус с обоими корнями y=±0.93",    [I(0.5, 1.2),   I(-1.2, 1.2)]),
        ("брус без корней",                  [I(2.0, 3.0),   I(0.0, 1.0)]),
        ("сингулярная линия x=xc-1/2=0 внутри", [I(-0.3, 1.2), I(0.6, 1.2)]),
    ]
    for name, X0 in tests:
        hist, why = krawczyk(X0, 0.5, kmax=40)
        Xf = hist[-1].get("Xn")
        print(f"\n[{name}] X0={X0[0]} x {X0[1]}")
        print(f"   rho0={hist[0]['rho']:.3f}, K⊂intX0: {hist[0]['exist']}, шагов: {len(hist)}, остановка: {why}")
        if Xf: print(f"   итог: {Xf[0]} x {Xf[1]}  wid={width(Xf):.2e}")
        plot_boxes(hist, 0.5, f"fig_init_{tests.index((name, X0))}.png", f"$x_c=0.5$: {name}")

if __name__ == "__main__":
    main()
