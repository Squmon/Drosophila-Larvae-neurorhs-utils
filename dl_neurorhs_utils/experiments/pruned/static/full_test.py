from dl_neurorhs_utils.configs import *
from dl_neurorhs_utils.experiments.stimula import *


class LarvaeAllAmpa2StateSimulation(kineticSynSimulationObject):
    def __init__(self, root_ctx, default_r, stimula):
        syn = Ampa2stateSynMetadata(root_ctx['root'])
        super().__init__(root_ctx, default_r, stimula, syn)
        ctx = root_ctx['root']
        num_neurites = ctx['num_nodes']['neurites']
        num_connectors = ctx['num_nodes']['connectors']

        x = root_ctx['additional_data']['x']
        y = root_ctx['additional_data']['y']
        z = root_ctx['additional_data']['z']
        r = root_ctx['additional_data']['r']
        r = jnp.nan_to_num(r, nan=default_r)

        self.initials = {
            'neurites': {
                'V': jnp.ones((num_neurites,), dtype=jnp.float32) * -65.0,
                'C': jnp.ones((num_neurites,), dtype=jnp.float32),
                'position': {
                    'x': x,
                    'y': y,
                    'z': z
                },

                'r': r,
                'ro': 1.0,
                'Na': {
                    'm': jnp.ones((num_neurites,), dtype=jnp.float32) * 0.0220,
                    'h': jnp.ones((num_neurites,), dtype=jnp.float32) * 0.9840,
                    'gNa': jnp.ones((num_neurites,), dtype=jnp.float32) * 120.0,
                    'eNa': jnp.ones((num_neurites,), dtype=jnp.float32) * 50.0,
                },
                'K': {
                    'n': jnp.ones((num_neurites,), dtype=jnp.float32) * 0.0773,
                    'gK': jnp.ones((num_neurites,), dtype=jnp.float32) * 36.0,
                    'eK': jnp.ones((num_neurites,), dtype=jnp.float32) * -77.0,
                },
                'leak': {
                    'gLeak': jnp.ones((num_neurites,), dtype=jnp.float32) * 0.3,
                    'eLeak': jnp.ones((num_neurites,), dtype=jnp.float32) * -54.4,
                }
            },
            'connectors': {
                syn.name: {
                    'P': {'C': jnp.ones(num_connectors, dtype=jnp.float32),
                          'O': jnp.zeros(num_connectors, dtype=jnp.float32), },

                    'r1': 1100.0,
                    'r2': 190.0,

                    'g': 1.0,
                    'E': jnp.zeros(num_connectors),
                    'L_max': 2.84,
                    'V_p': 2,
                    'K_p': 5,
                }
            }
        }

        self.marks = {
            'neurites': {
                'V': (nexp, nimp, sexp),
                'C': (static, ),
                'position': {
                    'x': (static, ),
                    'y': (static, ),
                    'z': (static, )
                },

                'r': (static, ),
                'ro': (static, ),
                'Na': {
                    'm': (nexp, ),
                    'h': (nexp, ),
                    'gNa': (static, ),
                    'eNa': (static, ),
                },
                'K': {
                    'n': (nexp, ),
                    'gK': (static, ),
                    'eK': (static, )
                },
                'leak': {
                    'gLeak': (static, ),
                    'eLeak': (static, )
                }
            },
            'connectors': {
                syn.name: {
                    'P': {'C': (simp, ),
                          'O': (simp, )},
                    'r1': (static, ),
                    'r2': (static, ),
                    'g': (static, ),
                    'E': (static, ),
                    'L_max': (static, ),
                    'V_p': (static, ),
                    'K_p': (static, ),
                }
            }
        }

    def get_diffrax_callable(self, solver=LarvaeSolver(), stepsize_controller=diffrax.ConstantStepSize()):
        return super().get_diffrax_callable(solver, stepsize_controller)


class NoStimula(Experiment):
    def __init__(self, ctx, path_to_save):
        super().__init__(ctx, os.path.join(path_to_save, __name__))
        stimula = self.get_stimula()
        self.simObj = LarvaeAllAmpa2StateSimulation(self.root_ctx, 10.0, stimula)

    def result_path(self, args):
        return os.path.join(self.get_path_to_save_results(args), f'results.jpz')
    
    def run(self, start, end):
        args = (start, end)
        sim = self.simObj.get_diffrax_callable()
        initials = self.simObj.initials
        sol = sim(start, end, initials, dt0=0.01, max_steps=200_000, num=100)
        self.simObj.save_results(sol, self.result_path(args))
        return True

    def get_results(self, start, end, mapping = True):
        path = self.result_path(args)
        args = (start, end)
        if os.path.exists(path):
            if mapping:
                return self.simObj.load_results_with_mapping(path)
            else:
                return self.simObj.load_results(path)
        else:
            raise Exception('no such results')

    def get_stimula(self):
        return None

class Stimula_10675427_and_11281421_from20to50_70(NoStimula):
    def get_stimula(self):
        return get_stim_pipeline_from_original_ids(
            self.mapping, 
            ((['10675427', '11281421'], get_iclamp(20, 50, 70)),
            ))