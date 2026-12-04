import config
import numpy as np


def _generate_pmi(generator):
    return generator.uniform(config.PMI_MIN,
                            config.PMI_MAX,
                            config.NUM_CASES)

def _generate_body_mass(generator):
    body_mass_values = generator.normal(config.BODY_MASS_MEAN,
                                       config.BODY_MASS_SD,
                                       config.NUM_CASES)
    outside_range = (body_mass_values < config.BODY_MASS_MIN) | (body_mass_values > config.BODY_MASS_MAX)
    while outside_range.any():
        body_mass_values[outside_range] = generator.normal(config.BODY_MASS_MEAN,
                                       config.BODY_MASS_SD,
                                       outside_range.sum())
        outside_range = (body_mass_values < config.BODY_MASS_MIN) | (body_mass_values > config.BODY_MASS_MAX)

    return body_mass_values

def _generate_ambient_temp(generator):
    return generator.uniform(config.AMBIENT_T_MIN,
                             config.AMBINET_T_MAX, 
                             config.NUM_CASES)

def _generate_corrective_factors(generator):
    return generator.choice(config.CORRECTIVE_FACTORS)

def _generate_u_amm_type(generator):
    return generator.permutation(np.repeat(["urea", "ammonium"],
                                config.NUM_CASES//2))

def _generate_rectal_temperature(pmi_value, body_mass, ambient_temp, cf):
    b = (body_mass ** (-5/8) - .0284) * (-3.24596) * np.exp(-.89959 * cf) - .0354 + .0284
    
def generate_dataset():
    init, types, heat, ions, hx, urea, alb = [
        np.random.default_rng(s) 
        for s in np.random.SeedSequence(config.SEED).spawn(7)]
    pmi_values = _generate_pmi(generator=init)
    body_mass = _generate_body_mass(generator=init)
    ambient_temp = _generate_ambient_temp(generator=init)
    cf = _generate_corrective_factors(init)
    u_amm_type = _generate_u_amm_type(generator=init)
    rectal_temperature = _generate_rectal_temperature(
        pmi_values,
        body_mass,
        ambient_temp,
        cf,
        heat)


    

    

generate_dataset()