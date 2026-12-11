"""
For galaxies whose Inc posterior sits far from the catalogue prior: refit the
same function with and without the innermost data point(s), run the HMC
posterior (Inc and D free, catalogue prior) on both, and compare.

Fits go through the production path (fit_standard_profiles.fit_one ->
test_all.optimise_fun_direct_nm + match.compute_function_codelen), so -logL
and codelen are on the same footing as the ESR tables. The "drop" version
reads a copy of the catalogue with the innermost point(s) of the selected
galaxies removed; every other galaxy and every other row is unchanged.

Usage (MPI: one galaxy per rank; rank 0 collects and plots):
    mpirun -np 6 python compare_drop_inner.py --fcn-string "1/(x**2 + x)"

Outputs in --out-dir:
    data_drop_inner.txt               catalogue with the inner point(s) removed
    drop_inner_<tag>.pdf              per galaxy: corner + RC with all points,
                                      then without the inner point(s)
    drop_inner_<tag>.txt              summary table
"""
import argparse
import os

for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_var, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np
import pandas as pd
from mpi4py import MPI

DATA_FILE = "ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt"
# Inc posterior > 2 sigma from the prior for 1/(x**2 + x), comp 6
DEFAULT_GALAXIES = [
    "J095923.2+024137", "J033235.04-275533.6", "MGTH_J095717.1+020853",
    "J100055.2+022344", "J100103.7+023053", "J021719.4-052851",
]


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fcn-string", default="1/(x**2 + x)")
    p.add_argument("--comp", type=int, default=6, help="Only used in labels.")
    p.add_argument("--galaxies", default=",".join(DEFAULT_GALAXIES))
    p.add_argument("--n-drop", type=int, default=1, help="Number of innermost points to remove.")
    p.add_argument("--data-file", default=DATA_FILE)
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"))
    p.add_argument("--out-dir", default="posterior_check_output/drop_inner")
    return p.parse_args()


def write_drop_catalogue(data_file, galaxies, n_drop, path):
    df = pd.read_csv(data_file, sep=r"\s+")
    drop = []
    for g in galaxies:
        rows = df[df["Galaxy"] == g].sort_values("Radius_arcsec")
        drop.extend(rows.index[:n_drop])
    df.drop(index=drop).to_csv(path, sep=" ", index=False)


def fit_and_sample(galaxy, data_file, args, fn_dir, seed):
    """Production fit, then HMC with Inc/D free, centred on that fit."""
    import types
    import fit_standard_profiles as fsp
    import plot_posterior_hmc as hmc
    import esr.fitting.match as match_mod

    fargs = types.SimpleNamespace(data_file=data_file, physical=True)
    nll, codelen, p, inc, d, n, _ = fsp.fit_one(galaxy, args.fcn_string, fargs, fn_dir)

    likelihood = hmc.MIGHTEELikelihood(
        data_file=data_file, name=galaxy, run_name=f"drop_inner/{galaxy}",
        data_dir=os.getcwd(), use_physical_scale=True, fn_library_dir=fn_dir)
    _, eq, integrated = likelihood.run_sympify(args.fcn_string, tmax=60, try_integration=False)
    nshape = likelihood.nparam_shape
    eq_numpy = match_mod.make_lambdified_eq(eq, nshape)
    active = hmc.active_param_names(nshape)
    theta_ml = np.concatenate([p[:nshape], p[hmc.MAX_FUN_PARAM:hmc.MAX_FUN_PARAM + 2]])

    defaults = {"rho0": 7.0, "rs": 0.0}
    log_centers, signs, used_fallback = [], [], []
    for name, val in zip(active, theta_ml):
        if hmc.is_sane_ml(val):
            log_centers.append(float(np.log10(abs(val))))
            signs.append(float(np.sign(val)))
        else:
            log_centers.append(defaults.get(name, 0.0))
            signs.append(1.0)
            used_fallback.append(name)

    prior = hmc.galaxy_prior(likelihood)
    fop = hmc.build_fop_free(likelihood, eq_numpy, integrated)
    boxes = hmc.param_boxes(active, log_centers)
    samples, site_names, stats, n_div = hmc.run_hmc_for_galaxy(
        fop, signs, log_centers, seed=seed, prior=prior, galaxy_init=(inc, d), boxes=boxes)
    arr = hmc.samples_to_array(samples, site_names)
    names_g = active + hmc.GALAXY_PARAM_NAMES
    theta_g = np.concatenate([theta_ml, [inc, d]])
    rc = hmc.compute_rc_bands(likelihood, eq_numpy, integrated, inc, d,
                              theta_g, used_fallback, names_g, arr, seed=seed)
    stats_plain = {s: {k: float(v) for k, v in st.items()} for s, st in stats.items()}
    mlc = hmc.ml_check(samples, theta_g, fop)
    return {
        "nll": float(nll), "codelen": float(codelen), "n": int(n), "inc_fit": float(inc),
        "d_fit": float(d), "theta_g": theta_g, "names_g": names_g, "used_fallback": used_fallback,
        "arr": arr, "site_names": site_names, "stats": stats_plain, "n_div": n_div,
        "rc": rc, "prior": prior, "boxes": boxes, "mlc": mlc, "shifts": hmc.prior_shifts(stats_plain, site_names, prior),
        "inner": (float(likelihood.xvar[0]), float(likelihood.yvar[0]),
                  float(likelihood.yerr_lo[0]), float(likelihood.yerr_hi[0])),
    }


def run_galaxy(galaxy, args, fn_dir, drop_file, seed):
    out = {"galaxy": galaxy}
    for version, data_file in (("all", args.data_file), ("drop", drop_file)):
        try:
            out[version] = fit_and_sample(galaxy, data_file, args, fn_dir, seed)
        except Exception as e:
            print(f"[{galaxy} / {version}] FAILED: {type(e).__name__}: {e}", flush=True)
            out[version] = None
    return out


def make_pages(results, args, pdf_path):
    import plot_posterior_hmc as hmc
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(pdf_path) as pdf:
        for res in results:
            for version, label in (("all", "all points"),
                                   ("drop", f"innermost {args.n_drop} point(s) removed")):
                r = res.get(version)
                if r is None:
                    continue
                fig = hmc.render_galaxy_corner_page(
                    args.fcn_string, args.comp, f"{res['galaxy']}  [{label}]", r["n"],
                    r["names_g"], r["theta_g"], r["used_fallback"], r["arr"], r["stats"],
                    r["site_names"], r["n_div"], rc=r["rc"], prior=r["prior"],
                    boxes=r["boxes"], mlc=r["mlc"])
                fig.text(0.07, 0.86, f"-logL = {r['nll']:.2f}   codelen = {r['codelen']:.2f}   "
                         f"Inc fit = {r['inc_fit']:.1f} deg", fontsize=10, ha="left", va="top")
                if version == "drop" and res.get("all") is not None:
                    # the removed point(s), on the same RC axes
                    ax = fig.axes[-1]
                    x0, y0, lo, hi = res["all"]["inner"]
                    # same inclination frame as this page's data (deprojected at its fitted Inc)
                    c = r["rc"].get("corr_data", 1.0)
                    y0, lo, hi = y0 * c, lo * c, hi * c
                    ax.errorbar([x0], [y0], yerr=[[lo], [hi]], fmt="o", mfc="none", color="C3",
                                ms=6, capsize=2, zorder=6, label="removed point")
                    ax.legend(fontsize=7, loc="best")
                    ax.set_ylim(min(ax.get_ylim()[0], y0 - lo - 5), max(ax.get_ylim()[1], y0 + hi + 5))
                pdf.savefig(fig)
                plt.close(fig)


def summary_lines(results, args):
    head = (f"{args.fcn_string} (comp {args.comp}): all points vs innermost {args.n_drop} point(s) removed\n"
            "Inc shift = (posterior median - catalogue Inc) / inc_err; width = posterior std / inc_err\n"
            "-logL/codelen are the production values for each data set (not comparable between the two\n"
            "columns as a model comparison: the data differ).\n\n")
    cols = (f"{'galaxy':<24}{'N':>4}{'Inc_cat':>9}{'Inc_post':>10}{'shift':>8}{'width':>7}"
            f"{'Inc_fit':>9}{'-logL':>9}{'codelen':>9}{'div':>5}")
    lines = [head + cols]
    for res in results:
        for version in ("all", "drop"):
            r = res.get(version)
            if r is None:
                lines.append(f"{res['galaxy']:<24}  {version}: FAILED")
                continue
            s = r["stats"]["Inc"]
            lines.append(
                f"{(res['galaxy'] if version == 'all' else '  without inner'):<24}{r['n']:>4}"
                f"{r['prior']['inc_mean']:>9.1f}{s['median']:>10.1f}{r['shifts']['inc_shift']:>+8.2f}"
                f"{r['shifts']['inc_width']:>7.2f}{r['inc_fit']:>9.1f}{r['nll']:>9.2f}"
                f"{r['codelen']:>9.2f}{r['n_div']:>5}")
    return lines


def main():
    args = _parse_args()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    from combine_all_galaxies import resolve_fn_dir
    fn_dir = resolve_fn_dir(args.fn_library_dir)
    os.environ["ESR_FUNCTION_LIBRARY_DIR"] = fn_dir

    galaxies = [g.strip() for g in args.galaxies.split(",") if g.strip()]
    drop_file = os.path.join(args.out_dir, "data_drop_inner.txt")
    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        write_drop_catalogue(args.data_file, galaxies, args.n_drop, drop_file)
    comm.Barrier()

    mine = [run_galaxy(g, args, fn_dir, drop_file, seed=i)
            for i, g in enumerate(galaxies) if i % size == rank]
    for res in mine:
        print(f"rank {rank}: {res['galaxy']} done", flush=True)
    gathered = comm.gather(mine, root=0)
    if rank != 0:
        return

    by_name = {r["galaxy"]: r for part in gathered for r in part}
    results = [by_name[g] for g in galaxies if g in by_name]
    import plot_posterior_hmc as hmc
    tag = f"comp{args.comp}_{hmc.safe_fcn_name(args.fcn_string)}"
    pdf_path = os.path.join(args.out_dir, f"drop_inner_{tag}.pdf")
    make_pages(results, args, pdf_path)
    text = "\n".join(summary_lines(results, args))
    print("\n" + text)
    with open(os.path.join(args.out_dir, f"drop_inner_{tag}.txt"), "w") as f:
        f.write(text + "\n")
    print(f"\nPDF: {os.path.abspath(pdf_path)}")


if __name__ == "__main__":
    main()
