from diffrax._step_size_controller import ConstantStepSize as ConstantStepSize
from neurorhs.configs.kineticSyns import *
from neurorhs.configs.kineticSyns import KineticSynSolver

nexp = 'neurite_explicit'
nimp = 'neurite_implicit'
sexp = 'synaptic_explitic'
simp = 'synaptic_implicit'

static = 'static'


class LarvaeSolver(diffrax.AbstractSolver):
    interpolation_cls = diffrax.LocalLinearInterpolation

    term_structure = diffrax.MultiTerm[
        Tuple[
            diffrax.AbstractTerm,
            diffrax.AbstractTerm,
            diffrax.AbstractTerm,
            diffrax.AbstractTerm,
        ]
    ]

    neurites: diffrax.AbstractSolver
    synapce: diffrax.AbstractSolver

    def __init__(self, rtol: float = 1e-3, atol: float = 1e-6):
        # Explicitly set numeric tolerances on the root finder for implicit sub-solvers
        rf = diffrax.VeryChord(rtol=rtol, atol=atol)
        linear_solver = lx.GMRES(rtol=1e-5, atol=1e-5)

        root_finder = optx.Newton(
            rtol=1e-5,
            atol=1e-5,
            linear_solver=linear_solver
        )
        self.neurites = diffrax.KenCarp4(root_finder=root_finder)
        self.synapce = diffrax.KenCarp4(root_finder=root_finder)

    def func(self, terms: diffrax.MultiTerm, t0, y0, args):
        vf0 = terms.terms[0].vf(t0, y0, args)
        vf1 = terms.terms[1].vf(t0, y0, args)
        vf2 = terms.terms[2].vf(t0, y0, args)
        vf3 = terms.terms[3].vf(t0, y0, args)
        return jax.tree_util.tree_map(
            lambda a, b, c, d: a + b + c + d, vf0, vf1, vf2, vf3
        )

    def order(self, terms):
        return 2

    def init(self, terms: diffrax.MultiTerm, t0, t1, y0, args):
        term_n = diffrax.MultiTerm(terms.terms[0], terms.terms[1])
        term_s = diffrax.MultiTerm(terms.terms[2], terms.terms[3])

        state_n = self.neurites.init(term_n, t0, t1, y0, args)
        state_s = self.synapce.init(term_s, t0, t1, y0, args)
        return (state_n, state_s)

    def step(self, terms: diffrax.MultiTerm, t0, t1, y0, args, solver_state, made_jump):
        state_n, state_s = solver_state
        dt = t1 - t0
        t_mid = t0 + dt / 2.0

        term_n = diffrax.MultiTerm(terms.terms[0], terms.terms[1])
        term_s = diffrax.MultiTerm(terms.terms[2], terms.terms[3])

        # 1. Capture y_error_n (2nd return element)
        y1, y_error_n, _, new_state_n, _ = self.neurites.step(
            term_n, t0, t_mid, y0, args, state_n, made_jump
        )

        # 2. Capture y_error_s (2nd return element)
        y2, y_error_s, _, new_state_s, _ = self.synapce.step(
            term_s, t0, t1, y1, args, state_s, made_jump
        )

        # 3. Sum sub-solver error estimates across the state PyTree

        if y_error_n is not None and y_error_s is not None:
            # Use elementwise max to prevent artificial error doubling
            y_error = jax.tree_util.tree_map(
                lambda e1, e2: jnp.maximum(jnp.abs(e1), jnp.abs(e2)),
                y_error_n,
                y_error_s
            )
        elif y_error_n is not None:
            y_error = y_error_n
        elif y_error_s is not None:
            y_error = y_error_s
        else:
            y_error = None

        new_solver_state = (new_state_n, new_state_s)
        dense_info = dict(y0=y0, y1=y2)

        # Return y_error as 2nd element
        return y2, y_error, dense_info, new_solver_state, diffrax.RESULTS.successful

import os
from pathlib import Path

def kw_args_to_str(kwargs):
    f = flatten_dict(kwargs, '.')
    s = ''
    for k, v in f.items():
        s += k + '=' + str(v) + '; '
    return s

class Experiment:
    def __init__(self, ctx, path_to_save, kwargs):
        self.root_ctx = ctx
        self.path_to_save = path_to_save
        self.mapping = self.root_ctx['root']['mapping']
        self.exp_name = self.__class__.__name__
        self.kwargs = kwargs

    @cached_property
    def args(self):
        return kw_args_to_str(self.kwargs)

    def get_path_to_save_results(self):
        path = Path(os.path.join(self.path_to_save, self.exp_name, self.args))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def run(self, initials = None):
        return True

    def get_stimula(self):
        return None