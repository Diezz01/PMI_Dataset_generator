SEED = 42

NUM_CASES = 20000

DATASET_FEATURES = {
    "pmi_hours",
    "body_mass_kg",
    "rectal_temp_C",
    "ambient_temp_C",
    "cf",
    "potassium_mmol/L",
    "hypoxantine_mmol/L",
    "albumin",
    "u_amm_value",
    "u_amm_type"
}

PMI_MIN = 0
PMI_MAX = 200

AMBIENT_T_MIN = 5
AMBINET_T_MAX = 25

BODY_MASS_MIN = 45
BODY_MASS_MAX = 120
BODY_MASS_SD = 15
BODY_MASS_MEAN = 75

CORRECTIVE_FACTORS: {
    0.35,
    0.5,
    0.7,
    0.75,
    0.9,
    1,
    1.1,
    1.2,
    1.3,
    1.4,
    1.8,
    2.4
}

