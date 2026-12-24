"""Phase 10.9.7 pre-registered-style local snapshot, before feature access.

No claim of external preregistration. No outcome-based sampling; all
settings are fixed before the reserved evaluation is run.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

from . import config as c
from .neural_agent import DRAFT_OPTIONS, NeuralGenerationAgent
from .prompt_templates import PROMPT_VERSION
from .correction_prompts import CORRECTION_PROMPT_VERSION, MAX_CORRECTIONS
from .symbolic_rules import RULESET_VERSION
from .study_scoring import SCORER_VERSION
from .study_metrics import ARMS,BOOTSTRAP_REPS,BOOTSTRAP_SEED

SAMPLE_SIZE=100
SAMPLE_SEED=42031
PROTOCOL_VERSION="ns-v3.1-holdout-1.0.0"
DATASET_SHA256="00c24f564b3a30fd729904caf2d497bc44515841d8d2c1aafbb98a74169f8a85"
MANIFEST_SHA256="ca3da938982f8f256d48ffc4062ce5ffb6bbbb21356ff2f7c232193ab086650a"
EXPECTED_STAYS={"training":47769,"validation":10186,"testing":10365}
EXPECTED_PATIENTS={"training":38061,"validation":8157,"testing":8157}
APP_DIR=Path(__file__).resolve().parents[1]
PROJECT_DIR=Path(__file__).resolve().parents[3]
STUDY_DIR=(PROJECT_DIR/"models"/"experiments"/"v3_1"/c.MODEL_IDENTITY["experiment_id"]
           /"neuro_symbolic_heldout_study"/PROTOCOL_VERSION)
PROTOCOL_PATH=STUDY_DIR/"frozen_protocol.json"
PROTOCOL_HASH_PATH=STUDY_DIR/"frozen_protocol.sha256"

class StudyError(RuntimeError):
    pass

def require(condition,message):
    if not condition:
        raise StudyError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def file_hash(path):
    return digest(Path(path).read_bytes())

def now():
    return datetime.now(timezone.utc).isoformat()

def write_new(path,content):
    # Exclusive creation: no accidental overwrite or result cherry-picking.
    with Path(path).open("xb") as f:
        f.write(content)

def json_bytes(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False)+"\n").encode("utf-8")

def _rank(label,*ids):
    return digest(":".join(map(str,(SAMPLE_SEED,label,*ids))).encode("ascii"))

def sample_testing(membership,n=SAMPLE_SIZE):
    """Rank test patients by seeded SHA-256, then rank one stay per patient.

    No records or identifiers are exported; only the protocol algorithm/seed.
    """
    by_subject=defaultdict(list)
    for stay,(subject,split) in membership.items():
        if split == "testing":
            by_subject[subject].append(stay)
    require(type(n) is int and 0 < n <= len(by_subject),"Insufficient distinct held-out patients.")
    patients=sorted(by_subject,key=lambda subject:(_rank("patient",subject),subject))[:n]
    return tuple((min(by_subject[s],key=lambda stay:(_rank("stay",s,stay),stay)),s) for s in patients)

def manifest_and_sample():
    from app.agents.validate_end_to_end_v3_1 import read_manifest_bytes,parse_manifest
    raw=read_manifest_bytes()
    require(digest(raw)==MANIFEST_SHA256,"Split manifest fingerprint mismatch.")
    membership=parse_manifest(raw,EXPECTED_STAYS,EXPECTED_PATIENTS)
    selected=sample_testing(membership)
    require(len({s for _,s in selected})==SAMPLE_SIZE,"Sample patient duplication.")
    return membership,selected

def source_hashes():
    paths=sorted((APP_DIR/"neuro_symbolic").glob("*.py"))
    paths.extend(APP_DIR/name for name in (
        "ml/train_v3_1.py","ml/predict_v3_1.py","ml/data_quality_v3_1.py",
        "ml/explain_v3_1.py","agents/graph_v3_1.py","agents/state_v3_1.py",
        "agents/reasoning_agent_v3_1.py","agents/report_agent_v3_1.py",
        "agents/validate_end_to_end_v3_1.py"))
    # Include study helpers and exact existing upstream implementation sources.
    require(all(p.is_file() for p in paths),"Required source file missing.")
    return {p.relative_to(APP_DIR).as_posix():file_hash(p) for p in paths}

def live_protocol():
    from .neuro_symbolic_graph import tracing_disabled
    from app.ml import predict_v3_1 as engine,data_quality_v3_1 as quality
    require(tracing_disabled(),"Disable external tracing.")
    # Artifact verification: hashes on disk plus earlier trusted artifact loader.
    engine._verified_bytes(engine.CONFIG_DIR/"final_model_config.json",c.MODEL_IDENTITY["configuration_sha256"])
    engine._verified_bytes(engine.CONFIG_DIR/"artifact_manifest.json",c.MODEL_IDENTITY["artifact_manifest_sha256"])
    engine._verified_bytes(engine.EXPERIMENT_DIR/"random_forest.joblib",c.MODEL_IDENTITY["model_sha256"])
    predictor=engine.get_predictor()
    reference=quality._load_reference()
    require(predictor.provenance.model_sha256==c.MODEL_IDENTITY["model_sha256"]
        and reference.csv_sha256==c.REFERENCE_IDENTITY["reference_csv_sha256"]
        and reference.metadata_sha256==c.REFERENCE_IDENTITY["reference_metadata_sha256"]
        and reference.run_id==c.REFERENCE_IDENTITY["reference_run_id"],"Locked artifact mismatch.")
    local=NeuralGenerationAgent()  # verify cloud-disabled log/pinned digest; no generation
    packages={name:importlib.metadata.version(name) for name in
              ("numpy","pandas","scikit-learn","joblib","shap","langgraph","langsmith")}
    return {
        "protocol_version":PROTOCOL_VERSION,"research_only":True,
        "model":dict(c.MODEL_IDENTITY),"reference":dict(c.REFERENCE_IDENTITY),
        "dataset_sha256":DATASET_SHA256,"split_manifest_sha256":MANIFEST_SHA256,
        "expected_split_stays":EXPECTED_STAYS,"expected_split_patients":EXPECTED_PATIENTS,
        "sample_size":SAMPLE_SIZE,"sample_seed":SAMPLE_SEED,"sample_split":"testing",
        "sampling":"seeded SHA256 rank testing subject identifiers, then rank one stay within each selected subject; no replacement or label-based selection",
        "model_name":c.OLLAMA_MODEL,"model_digest":c.OLLAMA_MODEL_DIGEST,
        "ollama_version":local.server_version,"local_endpoint":c.OLLAMA_BASE_URL,
        "draft_options":DRAFT_OPTIONS,"draft_prompt_version":PROMPT_VERSION,
        "correction_prompt_version":CORRECTION_PROMPT_VERSION,
        "ruleset_version":RULESET_VERSION,"scorer_version":SCORER_VERSION,
        "maximum_correction_calls":MAX_CORRECTIONS,
        "arms":list(ARMS),"primary_endpoint":"compliant_delivery_rate",
        "primary_comparison":"verification_only versus verification_correction",
        "secondary_endpoints":["candidate and issued claim violation rates","strict evidence traceability","known citation rate",
            "explicit contradiction rate","missing field rate","effective supported coverage",
            "non-delivery and noncompliant delivery rates","correction rate","latency"],
        "bootstrap_reps":BOOTSTRAP_REPS,"bootstrap_seed":BOOTSTRAP_SEED,
        "analysis_policy":"one paired record per selected patient; all selected cases retained; invalid/failed candidate claim metrics undefined; no report has zero effective supported coverage; exact paired McNemar primary test; Wilson proportions and paired percentile bootstrap differences; secondary comparisons exploratory",
        "runtime_policy":"single sequential run, no outcome-dependent early stopping or case replacement; first-case cold effects retained; no prompt changes, retraining or calibration",
        "correction_intervention":"feedback plus required-evidence subset; not isolated feedback effect",
        "privacy_policy":"local only, external tracing disabled, no IDs, labels, raw drafts, individual predictions or patient-level reports persisted",
        "source_sha256":source_hashes(),
        "python_version":platform.python_version(),"packages":packages,
    }

def freeze():
    require(not PROTOCOL_PATH.exists() and not PROTOCOL_HASH_PATH.exists(),
            "Protocol already exists; do not overwrite it.")
    membership,selected=manifest_and_sample()
    protocol=live_protocol()
    protocol["frozen_at_utc"]=now()
    STUDY_DIR.mkdir(parents=True,exist_ok=True)
    raw=json_bytes(protocol)
    write_new(PROTOCOL_PATH,raw)
    sha=digest(raw)
    write_new(PROTOCOL_HASH_PATH,(sha+"\n").encode("ascii"))
    require(file_hash(PROTOCOL_PATH)==sha,"Protocol save verification failed.")
    print("Locked model, references, split, local LLM and code: PASSED")
    print("Fixed sample:",len(selected),"distinct testing patients; no outcomes/features read.")
    print("Frozen protocol:",PROTOCOL_PATH)
    print("Protocol SHA256:",sha)
    print("No predictions or generation performed.")

def verify_frozen():
    raw=PROTOCOL_PATH.read_bytes()
    sha=PROTOCOL_HASH_PATH.read_text(encoding="ascii").strip()
    require(digest(raw)==sha,"Frozen protocol fingerprint mismatch.")
    saved=json.loads(raw)
    require(isinstance(saved.get("frozen_at_utc"),str),"Missing freeze time.")
    expected=dict(saved)
    del expected["frozen_at_utc"]
    require(expected==live_protocol(),"Model, code, environment or study settings changed after freeze.")
    return saved,sha
