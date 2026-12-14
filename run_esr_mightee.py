import argparse
import glob
import os

import pandas as pd

# The stage modules (esr.fitting.test_all etc.) are imported inside the functions
# below, not here: with --block/--nblocks, ESR_BLOCK/ESR_NBLOCKS must be set before
# they are imported (see esr/fitting/parallel.py).

STAGES = ["test_all", "fisher", "match", "combine"]
# Stages of the independent-block mode (submit_mightee_array_glamdring.sh): "fit" =
# test_all + Fisher for one block of unique functions, "merge-fit" = per-galaxy merge,
# "match" = match for one block of all_equations rows, "merge-match" = merge + combine_DL.
BLOCK_STAGES = ["fit", "merge-fit", "match", "merge-match"]

DATA_FILE = "ALL_gbar_gobs_RAR_direct_phot_with_5_arc_radius_plus_Halpha_for_ESR.txt"


def _marker(likelihood, name):
    return os.path.join(likelihood.out_dir, f".done_{name}")


def _done(likelihood, name):
    return os.path.exists(_marker(likelihood, name))


def _mark(likelihood, name):
    from esr.fitting.parallel import rank
    if rank == 0:
        os.makedirs(likelihood.out_dir, exist_ok=True)
        with open(_marker(likelihood, name), "w") as f:
            f.write("done\n")


def clean_galaxy(likelihood, comp):
    """Remove this galaxy/comp's stage markers, checkpoints and per-part files, so a
    --rerun starts from scratch instead of resuming stale work."""
    c = str(comp)
    pats = [os.path.join(likelihood.out_dir, f".done_*comp{c}*"),
            os.path.join(likelihood.temp_dir, f"ckpt_comp{c}_*"),
            os.path.join(likelihood.temp_dir, f"*_{c}_*.dat"),
            os.path.join(likelihood.temp_dir, f"*_comp{c}_*.dat"),
            os.path.join(likelihood.temp_dir, f"chi2_comp{c}weights_*.dat")]
    n = 0
    for pat in pats:
        for f in glob.glob(pat):
            os.remove(f)
            n += 1
    print(f"clean: removed {n} files for comp {comp} in {likelihood.out_dir} and {likelihood.temp_dir}")


def _likelihood(galaxy_name, data_file, run_name, fn_set, use_physical_scale, fn_library_dir, fit_ml):
    from esr.fitting.dm_likelihood import MIGHTEELikelihood
    return MIGHTEELikelihood(data_file=data_file, name=galaxy_name, run_name=run_name, data_dir=os.getcwd(),
                             fn_set=fn_set, use_physical_scale=use_physical_scale,
                             fn_library_dir=fn_library_dir, fit_ml=fit_ml)


def run_mightee_pipeline_for_galaxy(
    galaxy_name,
    comp,
    data_file,
    run_name,
    fn_set="core_maths",
    try_integration=False,
    log_opt=False,
    method="DIRECT",
    use_physical_scale=True,
    fn_library_dir=None,
    start_from="test_all",
    fit_ml=False,
    stop_after="combine",
):
    """
    Run, for a single MIGHTEE galaxy, the stages from `start_from` to
    `stop_after` (inclusive):
      1) test_all
      2) test_all_Fisher
      3) match
      4) combine_DL
    start_from resumes after a crash without redoing earlier stages; stop_after
    lets a long run be split into separate jobs (e.g. fits+Fisher, then
    match+combine) to fit within a cluster's time limit. A stage that already
    finished for this galaxy/comp (marker file .done_<stage>_comp<N> in its output
    directory) is also skipped; --rerun clears the markers first.
    """
    import esr.fitting.test_all as test_all
    import esr.fitting.test_all_Fisher as test_all_Fisher
    import esr.fitting.match as match
    import esr.fitting.combine_DL as combine_DL

    likelihood = _likelihood(galaxy_name, data_file, run_name, fn_set, use_physical_scale, fn_library_dir, fit_ml)

    first, last = STAGES.index(start_from), STAGES.index(stop_after)
    run = lambda name: first <= STAGES.index(name) <= last
    c = f"comp{comp}"

    if run("test_all") and not _done(likelihood, f"test_all_{c}"):
        print(f"Running test_all for {galaxy_name} ...")
        test_all.main(comp, likelihood, tmax=60, try_integration=try_integration, log_opt=log_opt, method=method,)
        _mark(likelihood, f"test_all_{c}")

    if run("fisher") and not _done(likelihood, f"fisher_{c}"):
        print(f"Running test_all_Fisher for {galaxy_name} ...")
        test_all_Fisher.main(comp, likelihood, tmax=5, try_integration=try_integration,)
        _mark(likelihood, f"fisher_{c}")

    if run("match") and not _done(likelihood, f"match_{c}"):
        print(f"Running match for {galaxy_name} ...")
        match.main( comp, likelihood, tmax=5, try_integration=try_integration,)
        _mark(likelihood, f"match_{c}")

    if run("combine"):
        print(f"Running combine_DL for {galaxy_name} ...")
        combine_DL.main(comp, likelihood)
        _mark(likelihood, f"combine_{c}")

    print(f"Done (stages {start_from} to {stop_after}).")


def run_mightee_block(
    stage,
    galaxy_name,
    comp,
    data_file,
    run_name,
    block=0,
    nblocks=1,
    fn_set="core_maths",
    try_integration=False,
    log_opt=False,
    method="DIRECT",
    use_physical_scale=True,
    fn_library_dir=None,
    fit_ml=False,
):
    """One task of the independent-block mode (see BLOCK_STAGES). Same stage code and
    output files as run_mightee_pipeline_for_galaxy; only the split differs. Each
    task is skipped if its marker exists, so resubmitting the whole task list
    resumes where it stopped, with any number of cores."""
    likelihood = _likelihood(galaxy_name, data_file, run_name, fn_set, use_physical_scale, fn_library_dir, fit_ml)
    c = f"comp{comp}"
    tag = f"{stage}_{c}" + (f"_b{block}of{nblocks}" if stage in ("fit", "match") else "")
    if _done(likelihood, tag):
        print(f"{galaxy_name} {tag}: already done, skipping")
        return
    if stage == "fit":
        import esr.fitting.test_all as test_all
        import esr.fitting.test_all_Fisher as test_all_Fisher
        test_all.main(comp, likelihood, tmax=60, try_integration=try_integration, log_opt=log_opt, method=method,)
        test_all_Fisher.main(comp, likelihood, tmax=5, try_integration=try_integration,)
    elif stage == "merge-fit":
        from esr.fitting.parallel import merge_fit
        merge_fit(comp, likelihood, nblocks)
    elif stage == "match":
        if not _done(likelihood, f"merge-fit_{c}"):
            raise RuntimeError(f"{galaxy_name}: match needs merge-fit to have finished first")
        import esr.fitting.match as match
        match.main(comp, likelihood, tmax=5, try_integration=try_integration,)
    elif stage == "merge-match":
        from esr.fitting.parallel import merge_match
        import esr.fitting.combine_DL as combine_DL
        merge_match(comp, likelihood, nblocks)
        combine_DL.main(comp, likelihood)
    else:
        raise ValueError(stage)
    # Written by every block (rank is the block index here, so _mark's rank-0 test
    # does not apply).
    os.makedirs(likelihood.out_dir, exist_ok=True)
    with open(_marker(likelihood, tag), "w") as f:
        f.write("done\n")
    print(f"{galaxy_name} {tag}: done")

def run_mightee_pipeline_all_galaxies(
    data_file,
    run_name,
    fn_set="core_maths",
    try_integration=False,
    log_opt=False,
    method="DIRECT",
    comp=3,
    use_physical_scale=True,
    fn_library_dir=None,
):
    """
    Run the full 4-step pipeline (test_all -> test_all_Fisher -> match ->
    combine_DL) once per galaxy in data_file.

    MIGHTEELikelihood is fundamentally single-galaxy (_load_galaxy_data
    filters the dataframe by Galaxy == name; every array it builds --
    self.xvar, self.inc_true, etc. -- is shaped for exactly one galaxy's
    rotation curve), so there is no "load every galaxy into one likelihood"
    mode to ask for -- this loops the existing, working single-galaxy
    driver instead. Each galaxy gets its OWN run_name (base run_name,
    suffixed with the galaxy name and nested by comp): run_name maps
    directly to an output_{run_name}/ directory (via os.makedirs, so the
    nesting itself is safe), so galaxies/comps sharing one run_name would
    silently overwrite each other's chi2_comp{N}weights_{rank}.dat as the
    loop progressed, not just risk a naming collision. The rho0/rs setting
    is folded into run_name too (rhoTrue/rhoFalse), for the same reason --
    two runs of the same galaxy/comp that differ only in use_physical_scale
    would otherwise land in the identical output_{run_name}/ directory.
    Layout: output_{run_name}_{rhoTrue|rhoFalse}/{galaxy}/comp{comp}/ -- one
    top-level folder per galaxy, comps nested inside it, instead of a
    separate top-level folder per (galaxy, comp) pair.
    """

    df = pd.read_csv(data_file, sep=None, engine="python")
    galaxy_names = df["Galaxy"].unique().tolist()
    print(f"Running pipeline for {len(galaxy_names)} galaxies in {data_file} ...")

    rho_tag = "rhoTrue" if use_physical_scale else "rhoFalse"

    for i, galaxy_name in enumerate(galaxy_names, 1):
        print(f"\n=== Galaxy {i}/{len(galaxy_names)}: {galaxy_name} ===")
        run_mightee_pipeline_for_galaxy(
            galaxy_name=galaxy_name,
            comp=comp,
            data_file=data_file,
            run_name=f"{run_name}_{rho_tag}/{galaxy_name}/comp{comp}",
            fn_set=fn_set,
            try_integration=try_integration,
            log_opt=log_opt,
            method=method,
            use_physical_scale=use_physical_scale,
            fn_library_dir=fn_library_dir,
        )

    print("\nAll galaxies done.")

def _parse_args():
    p = argparse.ArgumentParser(
        description="Run the MIGHTEE ESR pipeline (test_all -> test_all_Fisher -> "
                     "match -> combine_DL) for one galaxy at one complexity. "
                     "Intended to be called once per cluster array-job task "
                     "(see submit_mightee_comp.sh) as well as for local runs."
    )
    p.add_argument("--galaxy", required=True, help="Galaxy name, must match the "
                    "'Galaxy' column in --data-file (see galaxy_names.txt).")
    p.add_argument("--comp", required=True, type=int, help="Complexity to run.")
    p.add_argument("--data-file", default=DATA_FILE,
                    help="Authoritative catalog by default -- do not point this at "
                         "rar_with_ml_direct_phot.csv or its _filtered variant, both "
                         "superseded (see README.md).")
    p.add_argument("--run-name", default="mightee", help="Base run name; the actual "
                    "run_name used is '{run-name}_rho{True|False}/{galaxy}/comp{comp}', "
                    "matching run_mightee_pipeline_all_galaxies's own nesting so output "
                    "directories look identical either way -- one top-level folder per "
                    "galaxy, with each comp nested inside it as output_{run-name}_"
                    "rho{True|False}/{galaxy}/comp{comp}/, instead of a separate "
                    "top-level folder per (galaxy, comp) pair.")
    p.add_argument("--fit-ml", action="store_true", help="Fit the stellar M/L factor f "
                    "as a third galaxy parameter (prior from RAR_MIGHTEE_total_ml_ratios_direct.txt). "
                    "Adds '_fml' to the run name so outputs never mix with runs without f.")
    p.add_argument("--fn-set", default="core_maths")
    p.add_argument("--method", default="DIRECT")
    p.add_argument("--log-opt", dest="log_opt", action="store_true", default=True)
    p.add_argument("--no-log-opt", dest="log_opt", action="store_false")
    p.add_argument("--use-physical-scale", dest="use_physical_scale", action="store_true",
                    default=True, help="Fit rho0/rs as physical-scale amplitude/scale "
                    "parameters (production default). Encoded into run_name as "
                    "'_rhoTrue' so output dirs never collide with a --no-physical-scale "
                    "run of the same galaxy/comp.")
    p.add_argument("--no-physical-scale", dest="use_physical_scale", action="store_false",
                    help="Shape-only fit, no rho0/rs. Encoded into run_name as "
                    "'_rhoFalse'.")
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR"),
                    help="Absolute path to the function_library/core_maths directory "
                    "(the ESR function library, downloaded separately -- see README). "
                    "Defaults to $ESR_FUNCTION_LIBRARY_DIR if set, otherwise to "
                    "<repo>/function_library/core_maths. Pass this explicitly in "
                    "cluster submit scripts rather than relying on addqueue/sbatch to "
                    "inherit the submitting shell's env.")
    p.add_argument("--rerun", action="store_true", help="Run even if this galaxy/comp "
                    "already has a results_pretty_{comp}.txt (combine_DL.py's own final "
                    "output) under its output directory. Without this flag, an "
                    "already-done galaxy is skipped -- lets a resubmitted array job "
                    "not re-burn allocation on finished galaxies. --rerun starts from "
                    "scratch: it first removes this galaxy/comp's stage markers, checkpoints "
                    "and partial files (without it, finished stages are skipped and an "
                    "interrupted test_all resumes from its checkpoint).")
    p.add_argument("--start-from", choices=STAGES, default="test_all",
                    help="Resume at this stage, reusing the earlier stages' output "
                         "files already in this galaxy/comp's output directory.")
    p.add_argument("--stage", choices=BLOCK_STAGES, default=None,
                    help="Independent-block mode (Slurm arrays, see submit_mightee_array_glamdring.sh): "
                         "run only this task -- 'fit' (test_all + Fisher) or 'match' for block "
                         "--block of --nblocks, or the per-galaxy 'merge-fit' / 'merge-match' "
                         "(merge-match also runs combine_DL). Without --stage the whole pipeline "
                         "runs as before (serially, or under mpirun).")
    p.add_argument("--block", type=int, default=0, help="Block index k (0..nblocks-1) for --stage fit/match.")
    p.add_argument("--nblocks", type=int, default=1, help="Number of blocks the fit or match stage is "
                    "split into; merge-fit/merge-match need the same value as the blocks they merge.")
    p.add_argument("--clean", action="store_true", help="Only remove this galaxy/comp's stage markers, "
                    "checkpoints and partial files, then exit (what --rerun does first).")
    p.add_argument("--opt-scale", type=float, default=None,
                    help="Optimiser budget multiplier for test_all (default: $ESR_OPT_SCALE or 1, "
                         "the production settings). E.g. 3 for the verify run of the top functions.")
    p.add_argument("--stop-after", choices=STAGES, default="combine",
                    help="Last stage to run (default: all). E.g. --stop-after fisher, then a "
                         "second job with --start-from match.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    # Through the environment, not test_all.OPT_SCALE: the stage modules must not be
    # imported yet (block mode), and test_all reads ESR_OPT_SCALE when it is imported.
    if args.opt_scale is not None:
        os.environ["ESR_OPT_SCALE"] = repr(args.opt_scale)
    print(f"optimiser budget: OPT_SCALE = {float(os.environ.get('ESR_OPT_SCALE', '1'))}", flush=True)
    rho_tag = "rhoTrue" if args.use_physical_scale else "rhoFalse"
    base_run_name = f"{args.run_name}_fml" if args.fit_ml else args.run_name
    run_name = f"{base_run_name}_{rho_tag}/{args.galaxy}/comp{args.comp}"
    lik_args = (args.galaxy, args.data_file, run_name, args.fn_set, args.use_physical_scale,
                args.fn_library_dir, args.fit_ml)

    if args.stage is not None:
        # Set before any stage module is imported: rank/size in esr/fitting/parallel.py.
        if args.stage in ("fit", "match"):
            os.environ["ESR_BLOCK"], os.environ["ESR_NBLOCKS"] = str(args.block), str(args.nblocks)
        else:  # merges run as an ordinary single process
            os.environ.pop("ESR_BLOCK", None)
            os.environ["ESR_NBLOCKS"] = "1"
        if args.rerun:
            raise SystemExit("--rerun is not per-task: clean the galaxy first with --clean "
                             "(submit_mightee_array_glamdring.sh does this for RERUN=1)")
        run_mightee_block(args.stage, args.galaxy, args.comp, args.data_file, run_name,
                          block=args.block, nblocks=args.nblocks, fn_set=args.fn_set,
                          log_opt=args.log_opt, method=args.method,
                          use_physical_scale=args.use_physical_scale,
                          fn_library_dir=args.fn_library_dir, fit_ml=args.fit_ml)
        raise SystemExit(0)

    from esr.fitting.parallel import comm, rank
    if args.clean or args.rerun:
        if rank == 0:
            clean_galaxy(_likelihood(*lik_args), args.comp)
        comm.Barrier()
        if args.clean:
            raise SystemExit(0)

    # Mirrors likelihood.py's own out_dir construction (like_dir = data_dir/fitting/,
    # out_dir = like_dir/output/output_{run_name}), since combine_DL.py writes
    # results_pretty_{comp}.txt there only once the full 4-stage pipeline for this
    # galaxy/comp has actually finished.
    results_marker = os.path.join(
        os.getcwd(), "fitting", "output", f"output_{run_name}",
        f"results_pretty_{args.comp}.txt",
    )
    if not args.rerun and os.path.exists(results_marker):
        print(f"Skipping {args.galaxy} comp={args.comp}: already done "
              f"({results_marker}). Pass --rerun to force.")
    else:
        run_mightee_pipeline_for_galaxy(
            galaxy_name=args.galaxy,
            comp=args.comp,
            data_file=args.data_file,
            run_name=run_name,
            fn_set=args.fn_set,
            log_opt=args.log_opt,
            method=args.method,
            use_physical_scale=args.use_physical_scale,
            fn_library_dir=args.fn_library_dir,
            start_from=args.start_from,
            fit_ml=args.fit_ml,
            stop_after=args.stop_after,
        )
