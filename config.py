from pathlib import Path

SEED = 42

NUM_CASES = 20000

DATASET_FEATURES = (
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
)

INITIAL_BODY_TEMP = 37.2

PMI_MIN = 0

PMI_MAX = 200

AMBIENT_T_MIN = 5

AMBINET_T_MAX = 25

RECTAL_TEMP_NOISE_SD = 0.2  

BODY_MASS_MIN = 45

BODY_MASS_MAX = 120

BODY_MASS_SD = 15

BODY_MASS_MEAN = 75

CORRECTIVE_FACTORS = (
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
)

K_NH4_STUDIES_PATH = Path(__file__).resolve().parent / "data" / "potassium_nh4_studies.csv"

OUTPUT_PATH = Path(__file__).resolve().parent / "output" / "pmi_dataset.csv"

UREA_MEDIAN_MG_DL = 55.2

UREA_MEAN_MG_DL = 70.0

# Ipoxantina vitreale
HX_INITIAL_MMOL_L = 0.0076

HX_REFERENCE_TEMPS_C = (5.0, 10.0, 15.0, 23.0)

HX_RATES_MMOL_L_H = (0.0042, 0.0051, 0.0062, 0.0088)

HX_PLATEAU_HOURS = 24.0

HX_CV = 0.20

# Albumina vitreale
ALBUMIN_MEDIAN_G_L = 0.50

ALBUMIN_MEAN_G_L = 0.68
