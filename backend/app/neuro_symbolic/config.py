
from types import MappingProxyType

OLLAMA_BASE_URL = "http://127.0.0.1:11435"
OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"
# Full digest transcribed from the user's successful local /api/tags output.
OLLAMA_MODEL_DIGEST = "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"
CONTEXT_LENGTH = 4096
SEED = 42
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 768
REQUEST_TIMEOUT_SECONDS = 180
MAX_RESPONSE_BYTES = 2 * 1024 * 1024

MODEL_IDENTITY = MappingProxyType({
    "model_version": "v3_1_random_forest",
    "experiment_id": "v3_1_20261210_233606_6bc720ca",
    "model_sha256": "6ca317bcf32e00392b15771836b11ab75736307399a629f195f72d24362b56fb",
    "configuration_sha256": "a0488ee86c05ceab96f0b1152d16ca61a5f62374d4aa3e3fc9ac4c8e957172e2",
    "artifact_manifest_sha256": "2fa7e3a9b1643d63cb0ecaf5486400df5443ef20f60d18e6ea8770ae07d1791c",
    "prediction_target": "In-hospital mortality",
    "observation_window_hours": 24,
    "probability_method": "uncalibrated",
    "threshold": 0.10802850450870666,
    "threshold_rule": "probability >= threshold",
    "threshold_strategy": "maximum_f2",
})
REFERENCE_IDENTITY = MappingProxyType({
    "reference_run_id": "20261212_230134_3dd68155",
    "reference_csv_sha256": "0800060af14c83fd1bf759ea3b80b82ab7f4123cf3331c091ee7bae78848bd60",
    "reference_metadata_sha256": "1725b20b8ad20485e34daeaaaff033efb34e264207835493272782236ff439c8",
})
THRESHOLD = MODEL_IDENTITY["threshold"]
ADD_TOL = 1e-8
REPORT_SCHEMA_VERSION = "3.1.0"
EVIDENCE_SCHEMA_VERSION = "1.0.0"

# Expected training units documented in dissertation Table 3.3 (feature dictionary).
# This mapping is not an independent audit of the units in an individual source event.
FEATURE_UNITS = MappingProxyType({
    "heart_rate_mean": "beats/min", "heart_rate_min": "beats/min",
    "heart_rate_max": "beats/min", "resp_rate_mean": "breaths/min",
    "spo2_mean": "%", "map_mean": "mmHg", "lactate_mean": "mmol/L",
    "creatinine_mean": "mg/dL", "hemoglobin_mean": "g/dL",
    "platelets_mean": "K/µL", "wbc_mean": "K/µL",
})
FEATURES = tuple(FEATURE_UNITS)
VITALS = FEATURES[:6]
LABS = FEATURES[6:]
