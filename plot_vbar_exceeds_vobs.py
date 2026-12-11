"""
Every MIGHTEE galaxy with at least one radius where the catalogue baryonic
velocity exceeds the observed one (v_bar_total > v_circ), the quantities the
likelihood uses (dm_likelihood.py: Vobs = v_circ with v_rot's errors, Vbar =
v_bar_total).

Since rho >= 0, the model satisfies v_model >= v_bar * sin(Inc)/sin(Inc_cat)
at every radius (D only enters through the tight distance prior). So for
each galaxy this reports:
  - how far v_bar exceeds v_obs, in km/s and in the error the likelihood
    charges there (err_hi: the model lies above the data);
  - the minimum -logL penalty at the catalogue Inc, sum of z^2/2 over those
    points (no dark matter at all can do better);
  - the Inc needed for v_bar <= v_obs everywhere,
    sin(Inc_req) = sin(Inc_cat) * min(v_obs / v_bar), and its shift from the
    catalogue Inc in units of inc_err.

Usage:
    python plot_vbar_exceeds_vobs.py [--data-file ...] [--out-dir posterior_check_output]
Writes vbar_exceeds_vobs.pdf (summary page + one panel per galaxy, worst
first) and vbar_exceeds_vobs.txt.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DATA_FILE = "ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt"
PANELS_PER_PAGE = (4, 4)


def galaxy_table(df):
    rows = []
    for name, g in df.groupby("Galaxy", sort=False):
        g = g.sort_values("Radius_arcsec")
        v, vb = g["v_circ"].to_numpy(), g["v_bar_total"].to_numpy()
        err_hi = g["v_rot_err_hi"].to_numpy()
        bad = vb > v
        inc, inc_err = float(g["inc"].iloc[0]), float(g["inc_err"].iloc[0])
        z = np.where(bad, (vb - v) / err_hi, 0.0)
        ratio = np.min(v[vb > 0] / vb[vb > 0]) if np.any(vb > 0) else np.inf
        s = np.sin(np.deg2rad(inc)) * min(ratio, 1.0)
        inc_req = float(np.rad2deg(np.arcsin(s)))
        rows.append({
            "galaxy": name, "n": len(g), "n_bad": int(bad.sum()),
            "inner_bad": bool(bad[0]),
            "max_excess_kms": float(np.max(vb - v)),
            "max_vbar_over_vobs": float(np.max(vb / v)),
            "max_z": float(z.max()), "min_penalty": float(0.5 * np.sum(z ** 2)),
            "inc": inc, "inc_err": inc_err, "inc_req": inc_req,
            "inc_shift_sigma": (inc_req - inc) / inc_err,
            "sample": g["Sample"].iloc[0], "tracer": g["tracer"].iloc[-1],
        })
    return pd.DataFrame(rows)


def plot_galaxy(ax, g, row):
    g = g.sort_values("Radius_arcsec")
    r = g["Radius_kpc"].to_numpy()
    v, vb = g["v_circ"].to_numpy(), g["v_bar_total"].to_numpy()
    bad = vb > v
    ax.errorbar(r, v, yerr=[g["v_rot_err_lo"], g["v_rot_err_hi"]], fmt="o", color="k",
                ms=3.5, capsize=2, lw=1, label="v_obs (v_circ)")
    ax.errorbar(r, vb, yerr=g["v_bar_total_err"], fmt="s-", color="C0", ms=3, capsize=2,
                lw=1, label="v_bar (catalogue Inc)")
    # Largest v_bar the model allows at the Inc that removes the excess
    scale = np.sin(np.deg2rad(row["inc_req"])) / np.sin(np.deg2rad(row["inc"]))
    ax.plot(r, vb * scale, ":", color="C0", lw=1, label="v_bar at Inc_req")
    ax.scatter(r[bad], vb[bad], s=60, facecolors="none", edgecolors="C3", lw=1.3, zorder=5,
               label="v_bar > v_obs")
    ax.set_title(f"{row['galaxy']}  N={row['n']}  bad={row['n_bad']}", fontsize=7.5)
    ax.text(0.03, 0.97,
            f"Inc {row['inc']:.0f}±{row['inc_err']:.0f} -> {row['inc_req']:.0f} "
            f"({row['inc_shift_sigma']:+.1f}σ)\n"
            f"max z={row['max_z']:.1f}  min -logL={row['min_penalty']:.1f}",
            transform=ax.transAxes, fontsize=6.5, va="top", ha="left")
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=6)


def summary_page(tab, n_total):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
    bad = tab[tab.n_bad > 0]
    ax = axes[0, 0]
    ax.hist(tab.max_vbar_over_vobs, bins=40, color="0.7", label="all galaxies")
    ax.hist(bad.max_vbar_over_vobs, bins=np.linspace(1, tab.max_vbar_over_vobs.max(), 30),
            color="C3", label="v_bar > v_obs somewhere")
    ax.axvline(1, color="k", lw=1)
    ax.set_xlabel("max over radii of v_bar / v_obs")
    ax.set_ylabel("galaxies")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.hist(bad.max_z, bins=30, color="C3")
    ax.axvline(1, color="k", ls=":")
    ax.axvline(2, color="k", ls="--")
    ax.set_xlabel("largest (v_bar - v_obs) / err_hi")
    ax.set_ylabel("galaxies")
    ax.set_title(f"{(bad.max_z > 1).sum()} beyond 1σ, {(bad.max_z > 2).sum()} beyond 2σ",
                 fontsize=9)

    ax = axes[1, 0]
    ax.hist(bad.inc_shift_sigma, bins=30, color="C3")
    ax.axvline(-1, color="k", ls=":")
    ax.axvline(-2, color="k", ls="--")
    ax.set_xlabel("(Inc needed - catalogue Inc) / inc_err")
    ax.set_ylabel("galaxies")
    ax.set_title(f"{(bad.inc_shift_sigma < -1).sum()} need > 1σ, "
                 f"{(bad.inc_shift_sigma < -2).sum()} need > 2σ lower Inc", fontsize=9)

    ax = axes[1, 1]
    sc = ax.scatter(bad.n, bad.inc_shift_sigma, c=bad.max_z, cmap="viridis", s=20)
    ax.set_xlabel("N points")
    ax.set_ylabel("Inc shift needed [σ]")
    fig.colorbar(sc, ax=ax, label="largest z")

    n_inner = int(bad.inner_bad.sum())
    fig.suptitle(f"v_bar > v_obs at >= 1 radius: {len(bad)} of {n_total} galaxies "
                 f"({bad.n_bad.sum()} points; innermost point affected in {n_inner})",
                 fontsize=12)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-file", default=DATA_FILE)
    p.add_argument("--out-dir", default="posterior_check_output")
    args = p.parse_args()

    df = pd.read_csv(args.data_file, sep=r"\s+")
    tab = galaxy_table(df)
    bad = tab[tab.n_bad > 0].sort_values("inc_shift_sigma").reset_index(drop=True)
    os.makedirs(args.out_dir, exist_ok=True)

    cols = ["galaxy", "n", "n_bad", "inner_bad", "max_excess_kms", "max_vbar_over_vobs", "max_z",
            "min_penalty", "inc", "inc_err", "inc_req", "inc_shift_sigma", "sample", "tracer"]
    text = (f"{len(bad)} of {len(tab)} galaxies have v_bar_total > v_circ at >= 1 radius "
            f"({bad.n_bad.sum()} of {tab.n.sum()} points).\n"
            "max_z: largest (v_bar - v_obs)/err_hi; min_penalty: -logL no model can beat at "
            "catalogue Inc;\ninc_req: Inc at which v_bar <= v_obs everywhere; "
            "inc_shift_sigma = (inc_req - inc)/inc_err.\n\n"
            + bad[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(text)
    with open(os.path.join(args.out_dir, "vbar_exceeds_vobs.txt"), "w") as f:
        f.write(text + "\n")

    pdf_path = os.path.join(args.out_dir, "vbar_exceeds_vobs.pdf")
    nr, nc = PANELS_PER_PAGE
    with PdfPages(pdf_path) as pdf:
        fig = summary_page(tab, len(tab))
        pdf.savefig(fig)
        plt.close(fig)
        groups = dict(tuple(df.groupby("Galaxy")))
        for start in range(0, len(bad), nr * nc):
            fig, axes = plt.subplots(nr, nc, figsize=(11.7, 8.3))
            for ax, (_, row) in zip(axes.flat, bad.iloc[start:start + nr * nc].iterrows()):
                plot_galaxy(ax, groups[row["galaxy"]], row)
            for ax in axes.flat[len(bad.iloc[start:start + nr * nc]):]:
                ax.axis("off")
            for ax in axes[-1]:
                ax.set_xlabel("R [kpc]", fontsize=7)
            for ax in axes[:, 0]:
                ax.set_ylabel("v [km/s]", fontsize=7)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8)
            fig.suptitle("sorted by Inc shift needed (worst first)", y=0.955, fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            pdf.savefig(fig)
            plt.close(fig)
    print(f"\nPDF: {os.path.abspath(pdf_path)}")


if __name__ == "__main__":
    main()
