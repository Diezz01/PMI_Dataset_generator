import config
import csv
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
    return generator.choice(config.CORRECTIVE_FACTORS, size=config.NUM_CASES)

def _generate_u_amm_type(generator):
    return generator.permutation(np.repeat(["urea", "ammonium"],
                                config.NUM_CASES//2))

def _approsimate_initial_temperature(pmi_value, body_mass, ambient_temp, cf):
    a = np.where(ambient_temp <= 23.0, 1.25, 1.11)

    b = (body_mass ** (-5/8) - .0284) * (-3.24596) * np.exp(-.89959 * cf) - .0354 + .0284

    first_term = a * np.exp(b * pmi_value)
    second_term = (1.0 - a) * np.exp(a * b * pmi_value / (a - 1.0))
    remaining_fraction = first_term + second_term

    return (ambient_temp 
            + (config.INITIAL_BODY_TEMP - ambient_temp) 
            * remaining_fraction)

def _generate_rectal_temperature(pmi_value, body_mass, ambient_temp, cf, generator):
    approx_temp = _approsimate_initial_temperature(pmi_value, body_mass, ambient_temp, cf)
    measurement_error = generator.normal(
        loc=0.0,
        scale=config.RECTAL_TEMP_NOISE_SD,
        size=approx_temp.shape
    )

    return np.round(approx_temp + measurement_error, decimals=1)

def _parse_pmi_hours(value):
    hours, _, minutes = value.strip().partition(".")
    return int(hours) + int(minutes.ljust(2, "0")) / 60

def _calibrate_potassium_ammonium():
    with config.K_NH4_STUDIES_PATH.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    pmi_hours = np.array([
        _parse_pmi_hours(row["hours_minutes"]) for row in rows
    ])

    concentrations = np.array([
        [float(row["k"]), float(row["nh4"])] for row in rows
    ])

    design = np.column_stack((np.ones_like(pmi_hours), pmi_hours))
    coefficients, _, _, _ = np.linalg.lstsq(
        design, concentrations, rcond=None
    )

    predicted = design @ coefficients
    residuals = concentrations - predicted

    return {
        "pmi_min": pmi_hours.min(),
        "pmi_max": pmi_hours.max(),
        "intercepts": coefficients[0],
        "slopes": coefficients[1],
        "covariance": np.cov(residuals, rowvar=False, ddof=0),
    }

def _generate_potassium_ammonium(pmi_value, u_amm_type, calibration, generator):
    is_ammonium = u_amm_type == "ammonium"

    effective_pmi = np.clip(
        pmi_value,
        calibration["pmi_min"],
        calibration["pmi_max"],
    )

    mean_values = (
        calibration["intercepts"]
        + effective_pmi[:, None] * calibration["slopes"]
    )

    transform = np.linalg.cholesky(calibration["covariance"])

    def draw_residuals(num_cases):
        independent_noise = generator.standard_normal((num_cases, 2))
        return independent_noise @ transform.T

    values = mean_values + draw_residuals(len(pmi_value))

    # K viene sempre utilizzato. NH4 viene utilizzato solo nel ramo ammonio.
    invalid = (values[:, 0] < 0) | (is_ammonium & (values[:, 1] < 0))

    while invalid.any():
        values[invalid] = mean_values[invalid] + draw_residuals(invalid.sum())
        invalid = (values[:, 0] < 0) | (is_ammonium & (values[:, 1] < 0))

    potassium = values[:, 0]
    ammonium = values[is_ammonium, 1]

    return potassium, ammonium

def _generate_u_amm_value(u_amm_type, ammonium, generator):
    is_ammonium = u_amm_type == "ammonium"

    log_mean = np.log(config.UREA_MEDIAN_MG_DL)
    log_sd = np.sqrt(
        2.0 * np.log(config.UREA_MEAN_MG_DL / config.UREA_MEDIAN_MG_DL)
    )

    u_am_value = generator.lognormal(
        mean=log_mean,
        sigma=log_sd,
        size=len(u_amm_type),
    )
    u_am_value[is_ammonium] = ammonium

    return u_am_value

def _generate_hypoxanthine(pmi_value, ambient_temp, generator):
    growth_rate = np.interp(
        ambient_temp,
        config.HX_REFERENCE_TEMPS_C,
        config.HX_RATES_MMOL_L_H,
    )

    growth_hours = np.minimum(pmi_value, config.HX_PLATEAU_HOURS)
    mean_hx = config.HX_INITIAL_MMOL_L + growth_rate * growth_hours

    log_variance = np.log1p(config.HX_CV ** 2)
    variation_factor = generator.lognormal(
        mean=-log_variance / 2.0,
        sigma=np.sqrt(log_variance),
        size=mean_hx.shape)

    return mean_hx * variation_factor

def _generate_albumin(num_cases, generator):
    log_mean = np.log(config.ALBUMIN_MEDIAN_G_L)
    log_sd = np.sqrt(
        2.0 * np.log(config.ALBUMIN_MEAN_G_L / config.ALBUMIN_MEDIAN_G_L))

    return generator.lognormal(
        mean=log_mean,
        sigma=log_sd,
        size=num_cases)

def _save_dataset_csv(dataset):
    if set(dataset) != set(config.DATASET_FEATURES):
        raise ValueError("Mismatch between dataset features!")

    for id in config.DATASET_FEATURES:
        if np.shape(dataset[id]) != (config.NUM_CASES,):
            raise ValueError(
                f"Column {id} must have {config.NUM_CASES} values! "
                f"Actual shape: {np.shape(dataset[id])}"
            )

    config.OUTPUT_PATH.parent.mkdir(parents=True,exist_ok=True)

    with config.OUTPUT_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(config.DATASET_FEATURES)

        columns = [dataset[name] for name in config.DATASET_FEATURES]
        for row in zip(*columns, strict=True):
            writer.writerow([
                value if name == "u_amm_type" else f"{value:.6f}"
                for name, value in zip(config.DATASET_FEATURES, row)
            ])
    

def generate_dataset():
    init, types, heat, ions, hx, urea, alb = [
        np.random.default_rng(s) 
        for s in np.random.SeedSequence(config.SEED).spawn(7)]
    
    pmi_values = _generate_pmi(generator=init)
    body_mass = _generate_body_mass(generator=init)
    ambient_temp = _generate_ambient_temp(generator=init)
    cf = _generate_corrective_factors(init)
    u_amm_type = _generate_u_amm_type(generator=types)
    rectal_temperature = _generate_rectal_temperature(
        pmi_values,
        body_mass,
        ambient_temp,
        cf,
        generator=heat)
    
    calibration = _calibrate_potassium_ammonium()

    potassium, ammonium = _generate_potassium_ammonium(
        pmi_value=pmi_values,
        u_amm_type=u_amm_type,
        calibration=calibration,
        generator=ions)

    u_am_value = _generate_u_amm_value(
        u_amm_type=u_amm_type,
        ammonium=ammonium,
        generator=urea)

    hypoxanthine = _generate_hypoxanthine(
        pmi_value=pmi_values,
        ambient_temp=ambient_temp,
        generator=hx)

    albumin = _generate_albumin(
        num_cases=len(pmi_values),
        generator=alb)
    
    dataset = {
        "pmi_hours": pmi_values,
        "body_mass_kg": body_mass,
        "ambient_temp_C": ambient_temp,
        "cf": cf,
        "rectal_temp_C": rectal_temperature,
        "potassium_mmol/L": potassium,
        "u_amm_value": u_am_value,
        "hypoxantine_mmol/L": hypoxanthine,
        "albumin": albumin,
        "u_amm_type": u_amm_type,
    }

    _save_dataset_csv(dataset=dataset)

if __name__ == "__main__":
    generate_dataset()
