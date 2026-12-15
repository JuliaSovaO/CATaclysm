"""
plot everything needed for presentation/poster
python scripts/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_common as rc  # noqa: E402

LEVELS = ["0", "1", "2"]


def _bar_ci(ax, x, p, n, color, width, label, hatch=None):
    lo, hi = [], []
    for pi, ni in zip(p, n):
        a, b = rc.wilson(int(round(pi * ni)), ni)
        lo.append(pi - a)
        hi.append(b - pi)
    ax.bar(
        x,
        p,
        width,
        color=color,
        label=label,
        hatch=hatch,
        edgecolor="white",
        linewidth=0.8,
        yerr=[lo, hi],
        error_kw={"ecolor": "#333", "capsize": 3, "elinewidth": 1},
    )


def fig_sim_success(sim, plt, size=(8.2, 3.5)):
    keys = [
        ("greedy", "R", "Greedy (scan_go)", rc.C_GREEDY),
        ("reactive", "R", "Reactive (Boids)", rc.C_REACTIVE),
        ("ppo", "R", "PPO з IR сусіда (R)", rc.C_PPO),
        ("ppoN", "N", "PPO без IR (N), на роботах", rc.C_PPO_N),
    ]
    fig, ax = plt.subplots(figsize=size)
    w = 0.2
    for i, (k, pref, lab, col) in enumerate(keys):
        p = [sim["success"][(k, f"{pref}{l}")][0] for l in LEVELS]
        n = [sim["success"][(k, f"{pref}{l}")][1] for l in LEVELS]
        _bar_ci(ax, np.arange(3) + (i - 1.5) * w, p, n, col, w * 0.95, lab)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["рівень 0", "рівень 1", "рівень 2\n(з перешкодами)"])
    ax.set_ylabel("частка успішних епізодів")
    ax.set_ylim(0, 1.42)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title("Симуляція: успіх (95% інтервал Вілсона)")
    ax.legend(loc="upper center", fontsize=10, frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    return fig


def fig_sim_steps(sim, plt):
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for ax, field, ttl, yl in (
        (axs[0], "steps", "Кроки до цілі", "середнє число кроків"),
        (axs[1], "coll", "Зіткнення робот-робот", "за епізод"),
    ):
        for i, (k, lab, col) in enumerate(
            (("greedyN", "Greedy", rc.C_GREEDY), ("ppoN", "PPO (N)", rc.C_PPO_N))
        ):
            v = [sim[field][(k, f"N{l}")] for l in LEVELS]
            ax.bar(np.arange(3) + (i - 0.5) * 0.38, v, 0.36, color=col, label=lab)
            for x, y in zip(np.arange(3) + (i - 0.5) * 0.38, v):
                ax.text(
                    x,
                    y,
                    f"{y:.0f}" if field == "steps" else f"{y:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                )
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"N{l}" for l in LEVELS])
        ax.set_title(ttl)
        ax.set_ylabel(yl)
        ax.grid(axis="y", alpha=0.25)
    axs[0].legend(frameon=False, fontsize=11)
    return fig


def fig_real_success(summ, plt):
    conds = [("lamp", "Кругова лампа\n+ перешкоди"), ("flashlight", "Вузький\nліхтарик")]
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 4.0), sharey=True)
    for ax, (field, ttl) in zip(
        axs, (("k", "Хоч один робот досяг цілі"), ("both", "Обидва роботи досягли цілі"))
    ):
        for j, (cond, lab) in enumerate(conds):
            for i, (pol, name, col) in enumerate(
                (("greedy", "Greedy", rc.C_GREEDY), ("ppo", "PPO (N2)", rc.C_PPO))
            ):
                s = summ[(cond, pol)]
                k, n = s[field], s["n"]
                p = k / n
                lo, hi = rc.wilson(k, n)
                x = j + (i - 0.5) * 0.38
                ax.bar(
                    x,
                    p,
                    0.36,
                    color=col,
                    label=name if j == 0 else None,
                    yerr=[[p - lo], [hi - p]],
                    error_kw={"ecolor": "#333", "capsize": 3, "elinewidth": 1},
                )
                ax.text(
                    x,
                    hi + 0.02,
                    f"{k}/{n}",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    fontweight="bold",
                )
        ax.set_xticks(range(2))
        ax.set_xticklabels([c[1] for c in conds], fontsize=10.5)
        ax.set_title(ttl, fontsize=12.5)
        ax.set_ylim(0, 1.2)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", alpha=0.25)
    axs[0].set_ylabel("частка запусків")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(
        h, l, frameon=False, loc="lower center", ncol=2, fontsize=10.5, bbox_to_anchor=(0.5, -0.02)
    )
    fig.suptitle(
        "Реальні роботи (ліміт 120 с, успіх: 20 см до лампи)", fontsize=13, fontweight="bold"
    )
    fig.text(
        0.5,
        -0.08,
        "Запусків: лампа greedy 5, PPO 9; ліхтарик greedy 10, PPO 10",
        ha="center",
        fontsize=10,
        color="#444",
    )
    fig.subplots_adjust(bottom=0.2)
    return fig


def fig_gap(sim, summ, plt, size=(9.0, 3.5), panels=2):
    """Розрив sim-to-real з однаковим означенням успіху.

    У симі на рівнях 1-2 успіх = обидва роботи біля цілі, на рівні 0 достатньо одного.
    Тому реальні 'обидва' порівнюємо з рівнями 1-2, а 'хоч один' з рівнем 0.
    """
    from matplotlib.patches import Patch

    specs = [
        ("Обидва роботи (сим: рівні 1-2)", "both", {"lamp": "N2", "flashlight": "N1"}),
        ("Хоч один робот (сим: рівень 0)", "k", {"lamp": "N0", "flashlight": "N0"}),
    ][:panels]
    fig, axs = plt.subplots(1, len(specs), figsize=size, sharey=True)
    axs = np.atleast_1d(axs)
    names = {"lamp": "Лампа +\nперешкоди", "flashlight": "Вузький\nліхтарик"}
    for ax, (ttl, field, lv) in zip(axs, specs):
        for j, cond in enumerate(("lamp", "flashlight")):
            for i, (pol, simkey, col) in enumerate(
                (("greedy", "greedyN", rc.C_GREEDY), ("ppo", "ppoN", rc.C_PPO))
            ):
                ps, ns = sim["success"][(simkey, lv[cond])]
                r = summ[(cond, pol)]
                pr, nr = r[field] / r["n"], r["n"]
                for k, (pv, nv, hatch, lab) in enumerate(
                    ((ps, ns, "////", f"{ps:.2f}"), (pr, nr, None, f"{r[field]}/{r['n']}"))
                ):
                    x = j + (i * 2 + k - 1.5) * 0.2
                    lo, hi = rc.wilson(int(round(pv * nv)), nv)
                    ax.bar(
                        x,
                        pv,
                        0.19,
                        color=col if hatch is None else "white",
                        edgecolor=col,
                        hatch=hatch,
                        linewidth=1.2,
                        yerr=[[pv - lo], [hi - pv]],
                        error_kw={"ecolor": "#333", "capsize": 2.5, "elinewidth": 1},
                    )
                    ax.text(
                        x,
                        hi + 0.02,
                        lab,
                        ha="center",
                        va="bottom",
                        fontsize=8.5 if len(specs) > 1 else 9.5,
                        fontweight="bold",
                    )
        ax.set_xticks(range(2))
        ax.set_xticklabels([names["lamp"], names["flashlight"]])
        ax.set_title(ttl, fontsize=11.5)
        ax.set_ylim(0, 1.55)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", alpha=0.25)
    axs[0].set_ylabel("частка успіху")
    handles = [
        Patch(facecolor="white", edgecolor=rc.C_GREEDY, hatch="////", label="Greedy, сим"),
        Patch(facecolor=rc.C_GREEDY, label="Greedy, реальність"),
        Patch(facecolor="white", edgecolor=rc.C_PPO, hatch="////", label="PPO, сим"),
        Patch(facecolor=rc.C_PPO, label="PPO, реальність"),
    ]
    axs[0].legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    return fig


def fig_first_arrival(real, plt):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    rows = [(f"PPO, ліхтарик", real[("flashlight", "ppo")], rc.C_PPO)]
    lp = [r for r in real[("lamp", "ppo")] if r["t_first_s"]]
    rows.append(("PPO, лампа", lp, rc.C_PPO_N))
    for i, (lab, rr, col) in enumerate(rows):
        t = [r["t_first_s"] for r in rr if r["t_first_s"]]
        ax.scatter(t, [i] * len(t), s=70, color=col, zorder=3)
        ax.plot([np.median(t)] * 2, [i - 0.3, i + 0.3], color="#333", lw=2)
        ax.text(
            max(t) + 8, i, f"медіана {np.median(t):.0f} с (n={len(t)})", va="center", fontsize=10
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(0, 190)
    ax.set_xlabel("час, коли перший робот досяг цілі, с")
    ax.set_title("Час першого досягнення (де він записаний)")
    ax.grid(axis="x", alpha=0.25)
    return fig


def fig_calibration(plt):
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.3))
    # (a) відгук датчика робота за кутом
    ang = np.array([0, 30, 45, 60, 90, 90.0])
    val = np.array([46.0, 45.6, 52.4, 48.6, 6.2, 7.1])
    amb = 5.9
    ax = axs[0]
    ax.scatter(ang, val, color=rc.MAROON, zorder=3, label="виміряно")
    phi = np.linspace(0, 89, 100)
    ax.plot(
        phi,
        amb + (48 - amb) * np.cos(np.radians(phi)) ** 1.15,
        color=rc.TAUPE,
        ls="--",
        label="модель у сімі: cos^1,15",
    )
    ax.axhline(amb, color="#999", lw=1, ls=":")
    ax.text(2, amb + 1.5, "фон", fontsize=9, color="#666")
    ax.set_xlabel("кут між головою робота і лампою, градуси")
    ax.set_ylabel("показник датчика")
    ax.set_title("Датчик: плоский до 60°")
    ax.legend(frameon=False, fontsize=9.5)
    # (б) профіль променя ліхтарика
    ax = axs[1]
    a2 = np.array([0, 20, 40, 60, 90, 180])
    v2 = np.array([76.6, 13.2, 9.0, 8.2, 7.9, 7.6])
    ax.plot(a2, v2, "o-", color=rc.MAROON)
    ax.axhline(8.2, color="#999", lw=1, ls=":")
    ax.set_xlabel("кут між променем і роботом, градуси")
    ax.set_title("Промінь ліхтарика вузький")
    ax.set_ylabel("показник датчика (150 см)")
    # (в) закон відстані
    ax = axs[2]
    d = np.linspace(60, 230, 200)
    model = np.minimum(100, 8.5 + 100 * 14400 / (d**2 + 25))
    ax.plot(d, model, color=rc.TAUPE, label="модель сіма (~1/d²)")
    ax.scatter([150, 200], [71.5, 40.9], color=rc.MAROON, zorder=3, label="виміряно")
    ax.scatter(
        [100],
        [72],
        facecolor="white",
        edgecolor=rc.MAROON,
        zorder=3,
        label="100 см: сумнівна точка",
    )
    ax.set_xlabel("відстань до лампи, см")
    ax.set_title("Світло слабшає як 1/d²")
    ax.legend(frameon=False, fontsize=9.5)
    for ax in axs:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def fig_architecture(plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12.5, 3.7))
    ax.set_xlim(-1, 102)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, text, fc, tc="white", fs=11.5):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="none"
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            color=tc,
            fontsize=fs,
            fontweight="bold",
            linespacing=1.35,
        )

    def arrow(x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, color="#444", lw=1.6
            )
        )

    ax.text(
        0,
        34.2,
        "На роботі (кожен робот сам, без зв'язку і без центру)",
        fontsize=12.5,
        fontweight="bold",
        color=rc.MAROON,
    )
    box(0, 20, 18, 11, "Сенсори Codey\nІЧ перешкоди,\nсвітло", rc.TAUPE)
    box(24, 20, 20, 11, "Спостереження:\n8 чисел × 2 кадри", rc.GREY, tc=rc.INK)
    box(50, 20, 22, 11, "Політика IPPO\nMLP 16×24×24×4\n(ваги спільні)", rc.MAROON)
    box(78, 20, 22, 11, "Дія: вперед /\nліворуч / праворуч /\nстоп → мотори", rc.TAUPE)
    arrow(18.6, 25.5, 23.4, 25.5)
    arrow(44.6, 25.5, 49.4, 25.5)
    arrow(72.6, 25.5, 77.4, 25.5)
    arrow(89, 19.3, 89, 12.6)
    ax.text(
        0, 15.2, "Підготовка (на комп'ютері)", fontsize=12.5, fontweight="bold", color=rc.MAROON
    )
    box(0, 2, 22, 10, "Виміри на роботах:\nпоріг 12 см, світло,\nкрок, повороти", rc.TAUPE, fs=10.5)
    box(
        28,
        2,
        24,
        10,
        "Симулятор SwarmEnv (PettingZoo)\nсим 200×200 см, реальна 175×200\n0,2 с/крок",
        rc.GREY,
        tc=rc.INK,
        fs=10.5,
    )
    box(58, 2, 18, 10, "Навчання PPO\n2 млн кроків", rc.MAROON, fs=10.5)
    box(80, 2, 20, 10, "build_robot_policy.py\n→ MicroPython\n→ прошивка", rc.PURPLE, fs=10.5)
    arrow(22.6, 7, 27.4, 7)
    arrow(52.6, 7, 57.4, 7)
    arrow(76.6, 7, 79.4, 7)
    ax.text(
        87.5, 15.8, "вага політики на робота", ha="right", fontsize=9.5, color="#444", va="center"
    )
    return fig


def fig_calibration_poster(plt):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ang = np.array([0, 30, 45, 60, 90, 90.0])
    val = np.array([46.0, 45.6, 52.4, 48.6, 6.2, 7.1])
    amb = 5.9
    ax = axs[0]
    ax.scatter(ang, val, color=rc.MAROON, zorder=3, label="виміряно")
    phi = np.linspace(0, 89, 100)
    ax.plot(
        phi,
        amb + (48 - amb) * np.cos(np.radians(phi)) ** 1.15,
        color=rc.TAUPE,
        ls="--",
        label="модель cos^1,15",
    )
    ax.axhline(amb, color="#999", lw=1, ls=":")
    ax.set_xlabel("кут до лампи, градуси")
    ax.set_ylabel("показник датчика")
    ax.set_title("Датчик плоский до 60°", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax = axs[1]
    a2 = np.array([0, 20, 40, 60, 90, 180])
    v2 = np.array([76.6, 13.2, 9.0, 8.2, 7.9, 7.6])
    ax.plot(a2, v2, "o-", color=rc.MAROON)
    ax.axhline(8.2, color="#999", lw=1, ls=":")
    ax.set_xlabel("кут від осі променя, градуси")
    ax.set_title("Промінь вузький", fontsize=12)
    for ax in axs:
        ax.grid(alpha=0.2)
    return fig


def fig_architecture_poster(plt):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    ax.set_xlim(-1, 101)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, text, fc, tc="white", fs=9.2):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="none"
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            color=tc,
            fontsize=fs,
            fontweight="bold",
            linespacing=1.3,
        )

    def arrow(x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color="#444", lw=1.4
            )
        )

    ax.text(
        0, 38.3, "На роботі (сам, без зв'язку)", fontsize=10.5, fontweight="bold", color=rc.MAROON
    )
    xs = [0, 26, 52, 78]
    row1 = [
        ("Сенсори:\nІЧ, світло", rc.TAUPE, "white"),
        ("8 чисел\n× 2 кадри", rc.GREY, rc.INK),
        ("Політика IPPO\nMLP 16×24×24×4", rc.MAROON, "white"),
        ("Дія → мотори\n4 дії", rc.TAUPE, "white"),
    ]
    for x, (t, fc, tc) in zip(xs, row1):
        box(x, 22, 22, 12, t, fc, tc)
    for x in xs[:-1]:
        arrow(x + 22.6, 28, x + 25.4, 28)
    ax.text(0, 17.3, "Підготовка (комп'ютер)", fontsize=10.5, fontweight="bold", color=rc.MAROON)
    row2 = [
        ("Виміри\nна роботах", rc.TAUPE, "white"),
        ("Симулятор\nSwarmEnv", rc.GREY, rc.INK),
        ("Навчання PPO\n2 млн кроків", rc.MAROON, "white"),
        ("Збірка і\nпрошивка", rc.PURPLE, "white"),
    ]
    for x, (t, fc, tc) in zip(xs, row2):
        box(x, 2, 22, 12, t, fc, tc)
    for x in xs[:-1]:
        arrow(x + 22.6, 8, x + 25.4, 8)
    arrow(89, 14.8, 89, 21.2)
    return fig


def build_all(verbose: bool = True) -> dict:
    plt = rc.setup_matplotlib()
    rc.FIG.mkdir(parents=True, exist_ok=True)
    sim = rc.load_sim()
    real = rc.load_real()
    summ = rc.real_summary(real)
    figs = {
        "sim_success": fig_sim_success(sim, plt),
        "sim_steps": fig_sim_steps(sim, plt),
        "real_success": fig_real_success(summ, plt),
        "gap": fig_gap(sim, summ, plt, size=(9.0, 3.6), panels=2),
        "first_arrival": fig_first_arrival(real, plt),
        "calibration": fig_calibration(plt),
        "architecture": fig_architecture(plt),
        "sim_success_poster": fig_sim_success(sim, plt, size=(6.6, 2.8)),
        "gap_poster": fig_gap(sim, summ, plt, size=(6.6, 3.0), panels=1),
        "calibration_poster": fig_calibration_poster(plt),
        "architecture_poster": fig_architecture_poster(plt),
    }
    paths = {}
    for name, fig in figs.items():
        fig.tight_layout()
        p = rc.FIG / f"{name}.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        paths[name] = p
        if verbose:
            print("графік:", p.relative_to(rc.ROOT))
    return {"paths": paths, "sim": sim, "real": real, "summ": summ}


if __name__ == "__main__":
    build_all()
