"""Compute the language-model function priors of fnprior (Bartlett et al. 2023,
formerly the `katz` package) for the ESR core_maths library, comps 1..N.

fnprior.esr_prior writes its output next to all_equations_{comp}.txt. So that
nothing is written into the library itself, this script makes a
mirror folder whose compl_{comp}/ contain symlinks to all_equations_{comp}.txt
and trees_{comp}.txt, and fnprior writes there:

    <out-lib>/compl_{comp}/logconst_{comp}.txt            sum log|c| (integer constants)
    <out-lib>/compl_{comp}/{label}_codelen_{n}_{comp}.txt  -log prior + logconst
    <out-lib>/compl_{comp}/{label}_prior_{n}_{comp}.json   manifest (config, hashes)

{label}_codelen is the replacement for aifeyn_{comp}.txt (one value per row of
all_equations). compare_fn_priors.py then re-ranks with it.

Run with MPI, e.g.:
    mpirun -np 16 python3 compute_fn_priors.py --comps 1,2,3,4,5,6,7,8,9

Several jobs can run at once on different priors, e.g. one per prior:
    python3 compute_fn_priors.py --comps 1,...,9 --priors kn --n-kn 3

By default it computes KN and Katz for n = 2 and 3 (n symbols of context, an
(n+1)-gram), four priors in all; each n has its own file ({label}_codelen_{n}_{comp}).

Needs: pip install fnprior mpi4py   (SymPy >= 1.14)
"""
import argparse
import os

from mpi4py import MPI

from fnprior import data_path
from fnprior.esr_prior import compute_logprior, get_logconst, default_label

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

GLAMDRING_FN_DIR = "$ESR_FUNCTION_LIBRARY_DIR"

# Basis the README gives for scoring ESR's core_maths library with the physics
# corpus: the corpus equations use these operators, so they must all be in the
# basis even though core_maths itself only has inv, +, -, *, /, pow.
BASIS = [["a", "x"],
         ["sqrt", "exp", "log", "sin", "cos", "arcsin", "arccos", "tanh", "inv"],
         ["+", "-", "*", "/", "pow"]]

CORPORA = {"physics": ("PhysicsEquations.csv", ";"),
           "feynman": ("FeynmanEquations.csv", ",")}


def make_mirror(src, dst, comp):
    d = os.path.join(dst, f"compl_{comp}")
    os.makedirs(d, exist_ok=True)
    for name in (f"all_equations_{comp}.txt", f"trees_{comp}.txt"):
        target, link = os.path.join(src, f"compl_{comp}", name), os.path.join(d, name)
        if not os.path.exists(target):
            raise FileNotFoundError(target)
        try:
            os.symlink(target, link)
        except FileExistsError:   # already made (e.g. by another job running at the same time)
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comps", required=True)
    p.add_argument("--fn-library-dir", default=os.environ.get("ESR_FUNCTION_LIBRARY_DIR") or GLAMDRING_FN_DIR,
                   help="Real ESR core_maths library (read only).")
    p.add_argument("--out-lib", default="fnprior_library/core_maths",
                   help="Mirror folder the prior files are written to.")
    p.add_argument("--corpus", choices=CORPORA, default="physics")
    p.add_argument("--priors", default="kn,katz",
                   help="Comma-separated: 'kn' (interpolated Kneser-Ney, discounts tuned on the "
                        "corpus) and/or 'katz' (Katz back-off, normalised).")
    p.add_argument("--n-kn", default="2,3", help="Context length(s) for KN, comma-separated "
                   "(n symbols of context, i.e. an (n+1)-gram).")
    p.add_argument("--n-katz", default="2,3", help="Context length(s) for Katz, comma-separated.")
    args = p.parse_args()

    comps = [int(c) for c in args.comps.split(",")]
    corpus_file, delim = CORPORA[args.corpus]

    configs = []
    for name in args.priors.split(","):
        if name == "kn":
            configs += [dict(n=int(n), prior_kwargs={"smoothing": "kn"}, tune="single")
                        for n in args.n_kn.split(",")]
        elif name == "katz":
            configs += [dict(n=int(n), prior_kwargs={"smoothing": "katz"}, tune=None)
                        for n in args.n_katz.split(",")]
        else:
            raise ValueError(f"unknown prior {name}")

    if rank == 0:
        for comp in comps:
            make_mirror(args.fn_library_dir, args.out_lib, comp)
    comm.Barrier()

    for comp in comps:
        if rank == 0:
            print(f"\n=== comp {comp} ===", flush=True)
        get_logconst(comp, args.out_lib)
        for c in configs:
            label = f"{default_label(c['prior_kwargs'], c['tune'])}_{args.corpus}"
            # one standardised-corpus copy per prior, so jobs run in parallel never write the same file
            std_corpus = os.path.join(args.out_lib, f"standardised_{label}_{c['n']}_{corpus_file}")
            compute_logprior(comp, c["n"], BASIS, args.out_lib, data_path(corpus_file), std_corpus,
                             input_delimiter=delim, prior_kwargs=c["prior_kwargs"],
                             label=label, tune_discounts=c["tune"])
            if rank == 0:
                print(f"  wrote compl_{comp}/{label}_codelen_{c['n']}_{comp}.txt", flush=True)


if __name__ == "__main__":
    main()
