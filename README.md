# MIGHTEE_ESR

Data-driven dark-matter density profiles from **MIGHTEE-HI galaxy rotation curves**,
using **Exhaustive Symbolic Regression (ESR)**.

Rather than assuming a halo profile (NFW, Burkert, …), the code fits *every* candidate
function in an ESR function library up to a given complexity. Each candidate is a
profile shape `ρ(r) = ρ₀ f(r/r_s)`. The candidates are ranked by **minimum description
length** (MDL), which trades off goodness of fit against the information needed to
specify the function and its parameters. The best-ranked forms are the profiles the
data actually support.

> Status: active PhD research (University of Oxford). The accompanying paper is in
> preparation.

## How it works

For each galaxy and complexity (number of nodes in the function tree):

1. **Fit** (`esr/fitting/test_all.py`). Fit every candidate function to the rotation
   curve. This uses a global DIRECT search over parameter-sign combinations, followed
   by Nelder-Mead/BFGS polishing and a joint polish of the nuisance parameters
   (inclination, distance).
2. **Description length** (`esr/fitting/test_all_Fisher.py`). Compute the Fisher
   matrix and the MDL code length for each unique function, snapping parameters that
   are consistent with zero.
3. **Match** (`esr/fitting/match.py`). Extend the results to every algebraically
   equivalent rewrite of each function.
4. **Rank** (`esr/fitting/combine_DL.py`). Rank by total description length.

The physics is in `esr/fitting/dm_likelihood.py` (`MIGHTEELikelihood`). It predicts
`v_circ(r)` from the dark-matter profile plus the baryonic contribution, with priors on
inclination and distance. With `--fit-ml` it also fits a stellar mass-to-light factor
`f` that scales the stellar velocity contribution, `v_bar² = f v_star² + v_gas²`, with a
Gaussian prior centred on 1 whose width comes from each galaxy's SED-based M/L
uncertainty. [`PIPELINE_EXPLAINED.md`](PIPELINE_EXPLAINED.md) walks through
each stage in detail, including the non-obvious numerical behaviour.

Further analysis:

- `combine_all_galaxies.py`, `combine_across_comp_global.py`: population-level
  rankings across galaxies and complexities.
- `summarize_global_top.py`: de-duplicated cross-complexity ranking, with the top
  functions' rotation curves, density profiles and parameter distributions.
- `pareto_plot_mightee.py`: Pareto front (description length and -log L against
  complexity) with the standard profiles overplotted.
- `fit_standard_profiles.py`, `fit_nfw_all_galaxies.py`: fits of standard profiles
  (NFW, Burkert, pseudo-isothermal, etc.) with the same likelihood, for comparison.
- `screen_global_local.py`, `nested_global_local.py`: global/local parameter scheme.
  The screen bounds how much sharing a subset of shape parameters across all galaxies
  could lower the population DL; the nested fit refits the promising candidates.
- `screen_failed_fits.py`, `screen_rounding.py`: extra global/local candidates whose all-local
  fits failed or were affected by parameter rounding; `nested_global_local_restarts.py`
  re-fits candidates with restarts of both global and local parameters.
- `compute_fn_priors.py`, `compare_fn_priors.py`, `summarize_fn_priors.py`: language-model
  function priors (fnprior) and the rankings they give.
- `make_mightee_best_library.py`, `verify_mightee_glamdring.sh`, `converge_best_functions.py`,
  `compare_verify_galaxy.py`, `check_equivalent_forms.py`, `screen_reoptimisation.py`: re-run the
  best functions with larger optimiser budgets and check convergence.
- `final_ranking.py`, `build_mixed_ranking.py`: final all-local ranking and combined
  all-local + global/local ranking per function prior.
- `dedup.py`: duplicate rule shared by the ranking scripts (same summed -logL and same per-galaxy
  fingerprint = the same fit).
- `positivity_check.py`, `physical_all_local.py`, `apply_physical_all_local.py`: check that the
  fitted densities are non-negative and finite at every radius, re-fit those that are not, and
  rebuild the tables.
- `esr/fitting/mass_integral.py`: enclosed mass (Simpson in ln r from 1e-40 r_1, Richardson extrapolation,
  analytic power-law inner tail; rejects divergent or unresolved masses) and the physical-density rule, shared
  by the per-galaxy fitter and the re-fit code.
- `mass_integral_check.py`, `check_all_functions.py`: enclosed-mass error and physical check of the table fits
  and of every unique function in every galaxy; list the (function, galaxy) pairs to re-fit.
- `optimiser_stage_test.py`: does an extra Levenberg-Marquardt stage improve the production fits, on a random
  sample of the library.
- `check_saved_params.py`, `redo_rounding.py`: find and redo fits whose saved parameters do not
  reproduce their -logL.
- `mightee_masses.py`: halo masses (r200, M200) from the ESR functions, weighted by DL.
- `plot_inc_vs_fml.py`: fitted M/L factor against fitted inclination, per galaxy.
- `check_fml_convergence.py`, `ml_systematics_check.py`, `compare_drop_inner.py`,
  `compare_equivalent_fits.py`, `det_vs_diag.py`, `plot_vbar_exceeds_vobs.py`: diagnostic checks.
- `postprocess_mightee_glamdring.sh`: runs the combination and all plots for one run as
  a single cluster job.
- `prepare_posterior_hmc_meta.py`, `run_posterior_hmc_single.py`,
  `merge_posterior_hmc.py`, `plot_posterior_hmc.py`: HMC (NumPyro NUTS) posteriors for
  the top functions.
- `validate_fit.py`, `plot_posterior_check.py`, `check_inc_prior_vs_fit.py`:
  validation of the fits.
- `submit_*.sh`: SLURM (`sbatch`) and `addqueue` cluster submission scripts, one job
  per galaxy.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The pipeline also needs the **ESR function library** (`core_maths`), which is the list
of candidate functions at each complexity. It's distributed with ESR; see the
[ESR documentation](https://esr.readthedocs.io). Put it in `function_library/core_maths/`
in this repo, or point to it with:

```bash
export ESR_FUNCTION_LIBRARY_DIR=/path/to/function_library/core_maths
```

## Usage

Run from the repository root:

```bash
# one galaxy at complexity 5
python run_esr_mightee.py --galaxy <NAME> --comp 5 --data-file <catalogue.txt>

# every galaxy on a cluster (one job each)
COMP=5 PYTHON_BIN=$(which python3) bash submit_mightee_comp_glamdring.sh
```

Options:

- `--fit-ml` (or `FIT_ML=1` for the submit script) also fits the M/L factor `f`.
  Results go to a separate `<run>_fml` folder.
- `--no-physical-scale` (or `USE_PHYSICAL_SCALE=0`) fits the shape `f(r)` directly,
  without `rho0` and `rs`.
- `--start-from fisher|match|combine` (or `START_FROM=...`) reruns only the later stages
  from the files already written.

The fitting stage saves a checkpoint every 200 functions per MPI rank. A job resubmitted
with the same number of cores resumes from the last checkpoint. Each finished stage
leaves a marker (`.done_<stage>_comp<N>` in the output folder), so a resubmitted job
skips the stages that already finished; `--rerun` (or `RERUN=1`) starts the galaxy from
scratch. Functions already present, with identical text, at a lower complexity are not
refitted (`ESR_SKIP_PREVIOUS=0` turns this off).

### Many galaxies on a cluster: the task pool

At high complexity one job per galaxy is slow (comp 9: 28,465 functions and 772,515
rewrites per galaxy) and uses at most one core per galaxy. `submit_mightee_pool_glamdring.sh`
splits every galaxy into blocks and runs them on as many single-core workers as the
cluster gives:

```bash
ESR_FUNCTION_LIBRARY_DIR=/path/to/function_library/core_maths PYTHON_BIN=$(which python3) \
COMP=9 USE_PHYSICAL_SCALE=0 FIT_ML=1 RUN_NAME=mightee WORKERS=200 \
    bash submit_mightee_pool_glamdring.sh
```

- Per galaxy: fit blocks (test_all + Fisher on ~1000 unique functions each), a merge,
  match blocks (~2,000 rewrites each: a match process grows in memory with its rows), and a
  final merge + combine_DL. The outputs are
  the same files in the same folders as a one-job-per-galaxy run.
- Workers (a Slurm array, one core each) claim the next task whose inputs are ready, so
  the run starts on whatever cores are free and speeds up as more free up.
- To resume, or to add workers while others run, run the same command again: finished
  tasks are skipped, tasks of killed or preempted workers are taken over after 15 min,
  and an interrupted fit block resumes from its checkpoint, with any number of workers.
- Progress: `python mightee_pool.py status --pool fitting/pools/<run>_comp<N>_<rhoTag>`;
  each task's log is in that folder's `logs/`.
- On DiRAC DIaL3 (whole 128-core nodes), `submit_mightee_pool_dial.sh` runs the same pool with
  `WORKERS_PER_NODE` workers per node job (`mightee_node_dial.sh`); `ACCOUNT` and `PARTITION` are
  required, and `NODES`, `WALLTIME`, `ROWS_PER_BLOCK` (default 1000) set the size of the run. Lower
  `WORKERS_PER_NODE` if a node runs out of memory (`sacct -o MaxRSS`).
- The same blocks can be run by hand: `run_esr_mightee.py ... --stage fit --block k
  --nblocks K`, then `--stage merge-fit --nblocks K`, `--stage match --block k --nblocks M`
  and `--stage merge-match --nblocks M` (see `run_esr_mightee.py --help`).

Results are written to `fitting/output/output_<run>/<galaxy>/comp<N>/`. The final
ranking is in `results_pretty_<N>.txt`.

## Data

The MIGHTEE-HI rotation-curve catalogue is **not included**, as it is not yet public.
The code expects a text table (CSV or whitespace-separated; the delimiter is auto-detected)
with one row per radial point and these columns:

| Column | Meaning |
|---|---|
| `Galaxy` | galaxy identifier |
| `z` | redshift |
| `inc`, `inc_err` | inclination and its uncertainty (deg) |
| `Radius_arcsec` | radius (arcsec) |
| `v_circ` | observed circular velocity (km/s) |
| `v_rot_err_lo`, `v_rot_err_hi` | asymmetric velocity uncertainties |
| `v_bar_total`, `v_bar_total_err` | baryonic velocity contribution and uncertainty |

With `--fit-ml` the table also needs a `Vstar` column (stellar velocity contribution at
f = 1), and a file `RAR_MIGHTEE_total_ml_ratios_direct.txt` next to the catalogue with
columns `galaxy`, `ML_Ks_16`, `ML_Ks_50`, `ML_Ks_84` (the M/L posterior percentiles that
set the width of the prior on `f`).

Any rotation-curve sample in this format can be used.

## Repository layout

```
esr/                  modified copy of ESR (see NOTICE) with the MIGHTEE likelihood
  fitting/            fitting, Fisher/MDL, matching, ranking, verification scripts
  generation/         ESR function generation (upstream)
notebooks/            data exploration and checks (outputs cleared)
legacy/               earlier standalone drivers, kept for reference
*.py, submit_*.sh     drivers, analysis, plotting and cluster scripts
```

## Acknowledgements

- **ESR**: this project builds on ESR by Deaglan Bartlett and Harry Desmond
  ([github.com/DeaglanBartlett/ESR](https://github.com/DeaglanBartlett/ESR)); see
  [`NOTICE`](NOTICE). Please also cite Bartlett, Desmond & Ferreira (2023),
  *Exhaustive Symbolic Regression*, IEEE TEVC
  ([arXiv:2211.11461](https://arxiv.org/abs/2211.11461)).
- **MIGHTEE**: Andreea Varasteanu, for the MIGHTEE-HI rotation-curve data and
  collaboration.

## Citation

Please cite this code using [`CITATION.cff`](CITATION.cff); GitHub's "Cite this
repository" button does this for you. A paper reference will be added on publication.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
