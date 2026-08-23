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
    def __init__(self, ctx, path_to_save, start_time, end_time, default_radius = 10.0, **kwargs):
        super().__init__(ctx, os.path.join(path_to_save, __name__), {
            'start_time':start_time,
            'end_time':end_time,
            'default_radius':10.0
        } | kwargs)
        stimula = self.get_stimula()
        self.simObj = LarvaeAllAmpa2StateSimulation(self.root_ctx, self.kwargs['default_radius'], stimula)
    
    def result_path(self):
        return os.path.join(self.get_path_to_save_results(), f'results.jpz')
    
    def run(self, initials = None):
        sim = self.simObj.get_diffrax_callable()
        if initials is None:
            initials = self.simObj.initials
        sol = sim(self.kwargs['start_time'], self.kwargs['end_time'], initials, dt0=0.01, max_steps=200_000, num=100)
        self.simObj.save_results(sol, self.result_path(), experiment_params = self.kwargs, experiment_name = self.exp_name, experiment_module = __name__)
        return True

    def get_results(self, mapping = True):
        path = self.result_path()
        if os.path.exists(path):
            if mapping:
                return self.simObj.load_results_with_mapping(path)
            else:
                return self.simObj.load_results(path)
        else:
            raise Exception('no such results')

    def get_stimula(self):
        return None

class Stimula_2N(NoStimula):
    def __init__(self, ctx, path_to_save, start_time, end_time, neurite1_id, neurite2_id, stim_start, stim_end, stim_aplitude):
        super().__init__(ctx, path_to_save, start_time, end_time, neurite1_id = neurite1_id, neurite2_id = neurite2_id, stim_start = stim_start, stim_end = stim_end, stim_aplitude = stim_aplitude)

    def get_stimula(self):
        return get_stim_pipeline_from_original_ids(
            self.mapping['neurites'], 
            (([self.kwargs['neurite1_id'], self.kwargs['neurite2_id']], get_iclamp(self.kwargs['stim_start'], self.kwargs['stim_end'], self.kwargs['stim_aplitude'])),
            ))