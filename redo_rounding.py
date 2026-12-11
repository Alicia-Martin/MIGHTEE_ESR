"""Redo the fits ruined by saving the parameters with 8 digits (rounding_pairs.csv, from check_saved_params.py).

The ruined functions of each galaxy and comp are split in chunks; each chunk is a mini-library on which one core
runs the normal pipeline (test_all, Fisher, match). Then the new rows replace the old ones in the galaxy's results.

  python3 redo_rounding.py make --fn-library-dir $FULL    mini-libraries, and the time it will take
  (mpi)   redo_rounding.py run                            the fits: every core takes the next free chunk
  python3 redo_rounding.py merge                          report only: what would be replaced
  python3 redo_rounding.py merge --write                  replaces the rows (the old ones are kept in
                                                          <galaxy>/comp<N>/before_rounding_comp<N>.npz)
If the jobs are cut: with none running, rm -r mightee_redo_library/claims and launch again (finished chunks
are skipped, and half-done ones continue).
"""
import argparse, csv, os, time, traceback
import numpy as np

LIB = "mightee_redo_library"
OLD, NEW = "mightee_fml", "mightee_redo_fml"
CHUNK = 50          # functions per chunk


def rlines(p):
    with open(p) as f:
        return f.read().split("\n")[:-1]


def load_pairs(path):
    d = {}
    for r in csv.DictReader(open(path, newline=""), delimiter=";"):
        d.setdefault(int(r["comp"]), {}).setdefault(r["galaxy"], set()).add(int(r["unique_index"]))
    return d


def out_dir(run, g, c):
    return os.path.join(os.getcwd(), "fitting", "output", f"output_{run}_rhoTrue", g, f"comp{c}")


def make(a):
    pairs, hours = load_pairs(a.pairs), 0.0
    nch = 0
    assert not os.path.exists(a.lib), f'{a.lib} already exists'
    for c, gals in sorted(pairs.items()):
        d = os.path.join(a.fn_library_dir, f"compl_{c}")
        uniq, alle, sub = (rlines(os.path.join(d, f"{n}_{c}.txt")) for n in ("unique_equations", "all_equations", "inv_subs"))
        mat = np.array([int(float(x)) for x in rlines(os.path.join(d, f"matches_{c}.txt"))])
        assert len(alle) == len(sub) == len(mat), (len(alle), len(sub), len(mat))
        nfit = secs = 0
        for g, idx in gals.items():
            idx = np.array(sorted(idx))
            for k in range(0, len(idx), CHUNK):
                U = idx[k:k + CHUNK]
                rows = np.where(np.isin(mat, U))[0]
                o = os.path.join(a.lib, "chunks", f"{g}__{c}__{k // CHUNK:03d}", f"compl_{c}")
                os.makedirs(o, exist_ok=True)
                def w(n, L):
                    with open(os.path.join(o, f"{n}_{c}.txt"), "w") as f:
                        f.writelines(x + "\n" for x in L)
                w("unique_equations", [uniq[u] for u in U])
                w("all_equations", [alle[r] for r in rows])
                w("inv_subs", [sub[r] for r in rows])
                w("matches", [str(int(x)) for x in np.searchsorted(U, mat[rows])])
                for j in range(1, c):        # test_all opens the lower-complexity lists: one shared empty library
                    q = os.path.join(a.lib, "empty", f"compl_{j}")
                    os.makedirs(q, exist_ok=True)
                    open(os.path.join(q, f"unique_equations_{j}.txt"), "a").close()
                    os.symlink(q, os.path.join(os.path.dirname(o), f"compl_{j}"))
                np.savez(os.path.join(o, "original_rows.npz"), U=U, rows=rows)
                nch += 1
            t = [float(l.split()[-1]) for l in np.array(rlines(os.path.join(out_dir(OLD, g, c), f"negloglike_comp{c}.dat")), dtype=object)[idx]] \
                if os.path.exists(out_dir(OLD, g, c)) else [np.nan]
            nfit, secs = nfit + len(idx), secs + np.nansum(t)
        hours += secs / 3600
        print(f"comp {c}: {nfit} fits in {len(gals)} galaxies, {secs / 3600:.1f} core-hours when first fitted", flush=True)
    print(f"total {hours:.0f} core-hours of fitting (plus Fisher and match): about {hours / 200:.1f} h on 200 cores")
    print(f"-> {nch} chunks in {a.lib}")


def chunks(lib):
    """(name, galaxy, comp) of every chunk, low complexities first."""
    L = [(n, *n.split("__")[:2]) for n in os.listdir(os.path.join(lib, "chunks"))]
    return sorted(((n, g, int(c)) for n, g, c in L), key=lambda x: (x[2], x[0]))


def chunk_out(n):
    return os.path.join(os.getcwd(), "fitting", "output", f"output_{NEW}_rhoTrue", n)


def state(lib, n, c):
    """Stage from which the chunk has to run."""
    nl = lambda p: sum(1 for _ in open(p)) if os.path.exists(p) else -1
    with np.load(os.path.join(lib, "chunks", n, f"compl_{c}", "original_rows.npz")) as z:
        U, rows = len(z["U"]), len(z["rows"])
    d = chunk_out(n)
    return ("done" if nl(f"{d}/codelen_matches_comp{c}.dat") == rows else "match" if nl(f"{d}/derivs_comp{c}.dat") == U
            else "fisher" if nl(f"{d}/negloglike_comp{c}.dat") == U else "test_all")


def run(a):
    for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ.setdefault(v, "1")
    os.environ["ESR_SKIP_PREVIOUS"] = "0"
    os.environ["ESR_CHECKPOINT_EVERY"] = "5"          # the default, 200, is more than a chunk
    from mpi4py import MPI
    rank = MPI.COMM_WORLD.Get_rank()
    MPI.COMM_WORLD = MPI.COMM_SELF        # before importing the pipeline: each core runs it alone, on its own chunk
    import jax
    import run_esr_mightee as R
    claims = os.path.join(a.lib, "claims")
    os.makedirs(claims, exist_ok=True)
    for n, g, c in chunks(a.lib):
        try:
            os.mkdir(os.path.join(claims, n))
        except FileExistsError:
            continue
        start, t0 = state(a.lib, n, c), time.time()
        if start == "done":
            continue
        try:
            R.run_mightee_pipeline_for_galaxy(
                galaxy_name=g, comp=c, data_file=R.DATA_FILE, run_name=f"{NEW}_rhoTrue/{n}", log_opt=True,
                method="DIRECT", use_physical_scale=True, fn_library_dir=os.path.join(a.lib, "chunks", n),
                fit_ml=True, start_from=start, stop_after="match")
            print(f"=== {n} done in {(time.time() - t0) / 60:.1f} min (core {rank})", flush=True)
        except Exception:
            print(f"=== {n} FAILED\n{traceback.format_exc()}", flush=True)
        jax.clear_caches()


def merge(a):
    tot = dict(functions=0, replaced=0, kept=0, missing=0, impossible=0, edge=0, still=0)
    examples = []
    by = {}
    for n, g, c in chunks(a.lib):
        by.setdefault(c, {}).setdefault(g, []).append(n)
    for c in sorted(by):
        t = dict.fromkeys(tot, 0)
        for g, names in by[c].items():
            od = out_dir(OLD, g, c)
            bk = f"{od}/before_rounding_comp{c}.npz"
            fm, fl = f"codelen_matches_comp{c}.dat", f"negloglike_comp{c}.dat"
            Z = [np.load(os.path.join(a.lib, "chunks", n, f"compl_{c}", "original_rows.npz")) for n in names]
            U, rows = np.concatenate([z["U"] for z in Z]), np.concatenate([z["rows"] for z in Z])
            t["functions"] += len(U)
            if os.path.exists(bk):
                print(f"{g} comp {c}: already merged")
                continue
            if any(state(a.lib, n, c) != "done" for n in names):      # a galaxy is merged only when all its chunks are done
                t["missing"] += len(U)
                continue
            nm, nl, first = [], [], 0
            for n, z in zip(names, Z):
                for l in rlines(f"{chunk_out(n)}/{fm}"):
                    w = l.split()
                    w[2] = str(int(float(w[2])) + first)               # index within all the chunks of this galaxy
                    nm.append(" ".join(w))
                nl += rlines(f"{chunk_out(n)}/{fl}")
                first += len(z["U"])
            om, ol = rlines(f"{od}/{fm}"), rlines(f"{od}/{fl}")
            assert len(nm) == len(rows) and len(nl) == len(U), (g, c)
            f3 = lambda l: [float(x) for x in l.split()[:3]]
            N, O = np.array([f3(l) for l in nm]), np.array([f3(om[r]) for r in rows])
            assert np.array_equal(U[N[:, 2].astype(int)], O[:, 2].astype(int)), (g, c)
            take = []
            for k, u in enumerate(U):
                m = np.where(N[:, 2] == k)[0]
                best = lambda X: np.nanmin(np.where(np.isfinite(X[m, 0] + X[m, 1]), X[m, 0] + X[m, 1], np.inf))
                saved = float(nl[k].split()[0])
                if not len(m):                      # no row of all_equations uses this function
                    t["kept"] += 1
                    continue
                new = np.where(np.isfinite(N[m, 0]), N[m, 0], np.inf).min()
                if not saved < 1e20:                # the optimiser found no valid fit (nan or 1e30): nothing to recover
                    t["impossible"] += 1
                elif not np.isfinite(new):          # the fit has zero density at the last radius: just on the forbidden side
                    t["edge"] += 1
                    examples.append((c, "edge", g, u, saved, new))
                elif new > saved + 3:
                    t["still"] += 1
                    examples.append((c, "still", g, u, saved, new))
                if best(N) < best(O):
                    take.append((k, u, m))
                    t["replaced"] += 1
                else:
                    t["kept"] += 1
            if a.write and take:
                R = np.concatenate([m for _, _, m in take])
                np.savez_compressed(bk[:-4] + ".tmp.npz", rows=rows[R], matches=np.array([om[rows[i]] for i in R]),
                                    unique=np.array([u for _, u, _ in take]), negloglike=np.array([ol[u] for _, u, _ in take]))
                for i in R:
                    w = nm[i].split()
                    assert len(w) == len(om[rows[i]].split()), (g, c)
                    w[2] = om[rows[i]].split()[2]          # index of the function in the full library
                    om[rows[i]] = " ".join(w)
                for k, u, _ in take:
                    assert len(nl[k].split()) == len(ol[u].split()), (g, c)
                    ol[u] = nl[k]
                for name, L in ((fm, om), (fl, ol)):
                    with open(f"{od}/{name}.tmp", "w") as f:
                        f.writelines(x + "\n" for x in L)
                os.replace(bk[:-4] + ".tmp.npz", bk)       # the backup is in place before anything is overwritten
                for name in (fm, fl):
                    os.replace(f"{od}/{name}.tmp", f"{od}/{name}")
        for k in t:
            tot[k] += t[k]
        if t["functions"]:
            print(f"comp {c}: {t['functions']} fits, {t['replaced']} {'replaced' if a.write else 'would be replaced'}, "
                  f"{t['kept']} not better (old kept), {t['missing']} not finished | after match: {t['impossible']} have no valid fit, "
                  f"{t['edge']} infinite, {t['still']} worse by > 3", flush=True)
    with open("redo_not_reproduced.csv", "w") as f:
        f.write("comp;type;galaxy;unique_index;nll_optimiser;nll_match\n")
        f.writelines(";".join(map(str, e)) + "\n" for e in examples)
    print(f"-> redo_not_reproduced.csv ({len(examples)} rows)")
    print(tot, "" if a.write else "\nNothing written (add --write)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["make", "run", "merge"])
    p.add_argument("--pairs", default="rounding_pairs.csv")
    p.add_argument("--lib", default=LIB)
    p.add_argument("--fn-library-dir")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    dict(make=make, run=run, merge=merge)[a.mode](a)
