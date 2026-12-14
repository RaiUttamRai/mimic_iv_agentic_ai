from functools import lru_cache
import math

import numpy as np
import pandas as pd

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality

ADD_TOL = 1e-8
TOP_N = 5
LIMITATION = (
    "TreeSHAP describes the fitted model's prediction relative to its tree-path "
    "background expectation, not causal effects, clinical severity, or a patient's "
    "actual prognosis. The numerical component for a missing measurement describes "
    "the fitted imputation, not an observed value. Missingness effects may reflect "
    "measurement practices. Contributions are in probability units; multiplying "
    "by 100 gives percentage points. Research use only."
)


class ExplanationError(RuntimeError):
    """Explanation could not be verified; do not manufacture contributions."""


def _require(condition, message):
    if not condition:
        raise ExplanationError(message)


def _positive_class_values(raw_values, expected_value, n_features):
    """Support list-of-class arrays and modern (samples, features, classes)."""
    if isinstance(raw_values, (list, tuple)):
        _require(len(raw_values) == 2, "Expected two SHAP class arrays.")
        arrays = [np.asarray(item,dtype=float) for item in raw_values]
        _require(all(a.shape == (1,n_features) for a in arrays),
                 "Unexpected list-style SHAP shape.")
        values=arrays[1][0]
    else:
        a=np.asarray(raw_values,dtype=float)
        _require(a.shape == (1,n_features,2),f"Unexpected SHAP output shape: {a.shape}")
        values=a[0,:,1]
    base=np.asarray(expected_value,dtype=float)
    _require(base.shape==(2,),f"Unexpected SHAP expected-value shape: {base.shape}")
    _require(np.isfinite(values).all() and np.isfinite(base).all(),"Non-finite SHAP result.")
    _require(0<=float(base[1])<=1,"Positive-class SHAP baseline outside probability domain.")
    return values,float(base[1])


def _feature_mapping(transformed_names):
    """Tie each transformed name explicitly to one original feature and component."""
    expected={
        f"numeric__{name}":(name,"numerical")
        for name in engine.FEATURE_COLUMNS
    }
    expected.update({
        f"numeric__missingindicator_{name}":(name,"missing_indicator")
        for name in engine.FEATURE_COLUMNS
    })
    names=list(transformed_names)
    _require(len(names)==22 and len(set(names))==22 and set(names)==set(expected),
             "Locked transformed feature names do not match expected 11 numeric/11 indicator schema.")
    return [expected[name] for name in names]


def _direction(value):
    if value>0:
        return "increases_prediction"
    if value<0:
        return "decreases_prediction"
    return "no_change"


def _build_explanation(*, normalized, prediction, transformed_names, transformed_values,
                       class_values, baseline):
    """Convert verified SHAP vectors into JSON-compatible detailed/grouped output."""
    names=list(transformed_names)
    mapping=_feature_mapping(names)
    z=np.asarray(transformed_values,dtype=float)
    v=np.asarray(class_values,dtype=float)
    _require(z.shape==(22,) and v.shape==(22,),"Unexpected transformed vector shape.")
    _require(np.isfinite(z).all() and np.isfinite(v).all(),"Non-finite transformed/SHAP values.")
    baseline=float(baseline)
    _require(math.isfinite(baseline) and 0<=baseline<=1,"Invalid baseline probability.")
    probability=float(prediction["mortality_probability"])
    _require(math.isfinite(probability) and 0<=probability<=1,"Invalid prediction probability.")
    _require(prediction["threshold"]==engine.THRESHOLD
             and prediction["predicted_class"]==int(probability>=engine.THRESHOLD),
             "Locked classification is inconsistent.")
    detailed=[]
    components={name:{} for name in engine.FEATURE_COLUMNS}
    for transformed,(feature,component),value,phi in zip(names,mapping,z,v):
        phi=float(phi)
        components[feature][component]=phi
        detailed.append({
            "transformed_feature":transformed,
            "feature":feature,"component":component,
            "transformed_value":float(value),
            "shap_value":phi,"contribution_pp":phi*100,
            "direction":_direction(phi),"is_missing":normalized[feature] is None,
        })
    grouped=[]
    for name in engine.FEATURE_COLUMNS:
        pair=components[name]
        _require(set(pair)=={"numerical","missing_indicator"},f"Incomplete grouping: {name}")
        total=math.fsum(pair.values())
        grouped.append({
            "feature":name,"value":normalized[name],"is_missing":normalized[name] is None,
            "numerical_contribution":pair["numerical"],
            "missing_indicator_contribution":pair["missing_indicator"],
            "shap_value":total,"contribution_pp":total*100,
            "direction":_direction(total),
        })
    grouped.sort(key=lambda item:abs(item["shap_value"]),reverse=True)
    detailed_sum=math.fsum(item["shap_value"] for item in detailed)
    grouped_sum=math.fsum(item["shap_value"] for item in grouped)
    reconstruction=math.fsum((baseline,grouped_sum))
    error=abs(reconstruction-probability)
    _require(math.isclose(detailed_sum,grouped_sum,abs_tol=ADD_TOL,rel_tol=0),
             "Grouped SHAP sum does not match detailed SHAP sum.")
    _require(error<=ADD_TOL,"SHAP baseline plus contributions does not reconstruct model probability.")
    increasing=sorted((x for x in grouped if x["shap_value"]>0),
                      key=lambda x:x["shap_value"],reverse=True)[:TOP_N]
    decreasing=sorted((x for x in grouped if x["shap_value"]<0),
                      key=lambda x:x["shap_value"])[:TOP_N]
    return {
        "status":"verified",
        "method":"TreeSHAP",
        "feature_perturbation":"tree_path_dependent",
        "background":"fitted tree path sample weights; no external background records",
        "model_output":"positive_class_probability",
        "positive_class":1,
        "model_version":prediction["model_version"],
        "experiment_id":prediction["experiment_id"],
        "model_sha256":prediction["model_sha256"],
        "configuration_sha256":prediction["configuration_sha256"],
        "artifact_manifest_sha256":prediction["artifact_manifest_sha256"],
        "threshold":engine.THRESHOLD,
        "predicted_class":prediction["predicted_class"],
        "mortality_probability":probability,
        "mortality_percentage":prediction["mortality_percentage"],
        "base_probability":baseline,
        "base_percentage":baseline*100,
        "detailed_shap_sum":detailed_sum,
        "grouped_shap_sum":grouped_sum,
        "reconstructed_probability":reconstruction,
        "additivity_error":error,
        "additivity_tolerance":ADD_TOL,
        "additivity_passed":True,
        "prediction_consistency_passed":True,
        "original_feature_count":len(grouped),
        "transformed_feature_count":len(detailed),
        "grouped_contributions":grouped,
        "detailed_contributions":detailed,
        "strongest_feature":grouped[0] if grouped else None,
        "top_increasing_features":increasing,
        "top_decreasing_features":decreasing,
        "research_only":True,
        "limitations":LIMITATION,
    }


@lru_cache(maxsize=1)
def _get_tree_explainer(predictor):
    # Lazy optional import: rejected inputs never reach SHAP.
    try:
        import shap
        return shap.TreeExplainer(predictor._pipeline.named_steps["classifier"],
                                  feature_perturbation="tree_path_dependent",
                                  model_output="raw")
    except Exception as exc:
        raise ExplanationError(
            "Cannot initialize TreeSHAP. Check the existing SHAP and scikit-learn environment."
        ) from exc


def _explain_normalized(predictor,normalized,prediction):
    if (prediction.get("model_sha256")!=predictor.provenance.model_sha256
            or prediction.get("configuration_sha256")!=predictor.provenance.configuration_sha256
            or prediction.get("artifact_manifest_sha256")!=predictor.provenance.artifact_manifest_sha256
            or prediction.get("experiment_id")!=predictor.provenance.experiment_id):
        raise ExplanationError("Prediction provenance does not match the verified pipeline.")
    frame=pd.DataFrame([[np.nan if normalized[k] is None else normalized[k]
                         for k in engine.FEATURE_COLUMNS]],columns=list(engine.FEATURE_COLUMNS),dtype=float)
    try:
        # Reuse precisely the verified predictor; do not reload/re-fit the classifier.
        # Same lock as inference serializes access to the shared fitted objects.
        with predictor._predict_lock:
            fitted=predictor._pipeline
            _require(list(fitted.classes_)==[0,1],"Positive-class ordering changed.")
            pre=fitted.named_steps["preprocessor"]
            names=tuple(pre.get_feature_names_out())
            _feature_mapping(names)
            transformed=pre.transform(frame)
            if hasattr(transformed,"toarray"):
                transformed=transformed.toarray()
            transformed=np.asarray(transformed,dtype=float)
            _require(transformed.shape==(1,22) and np.isfinite(transformed).all(),
                     "Unexpected preprocessor output.")
            explainer=_get_tree_explainer(predictor)
            raw=explainer.shap_values(transformed,check_additivity=True)
            values,baseline=_positive_class_values(raw,explainer.expected_value,22)
    except ExplanationError:
        raise
    except Exception as exc:
        raise ExplanationError("TreeSHAP computation failed for the locked pipeline.") from exc
    return _build_explanation(normalized=normalized,prediction=prediction,transformed_names=names,
                              transformed_values=transformed[0],class_values=values,baseline=baseline)


def predict_and_explain_v3_1(features, *, input_mode="manual"):
    """Guard once, predict once, then explain that exact normalized input.

    Rejected input is returned without model or SHAP calls. A failed explanation
    is explicit and does not replace the genuine model probability with a guess.
    Model/reference integrity or inference errors propagate.
    """
    normalized,report=quality._assess(features,input_mode)
    if normalized is None:
        return {"status":"rejected","prediction":None,"data_quality":report,
                "explanation":None,"explanation_status":"not_performed","research_only":True}
    predictor=engine.get_predictor()
    prediction=predictor.predict(normalized)
    try:
        explanation=_explain_normalized(predictor,normalized,prediction)
    except ExplanationError as exc:
        return {"status":report["status"],"prediction":prediction,"data_quality":report,
                "explanation":None,"explanation_status":"failed",
                "explanation_error":str(exc),"research_only":True}
    return {"status":report["status"],"prediction":prediction,"data_quality":report,
            "explanation":explanation,"explanation_status":"verified","research_only":True}


def main():
    print("\nMIMIC-IV V3.1 LOCKED SHAP EXPLAINABILITY")
    print("="*60)
    predictor=engine.get_predictor()
    ref=quality.get_training_reference()
    _feature_mapping(predictor._pipeline.named_steps["preprocessor"].get_feature_names_out())
    with predictor._predict_lock:
        explainer=_get_tree_explainer(predictor)
    import shap
    print("Locked model, reference and transformed feature mapping: PASSED")
    print(f"SHAP version: {shap.__version__}")
    print(f"Model: {predictor.provenance.model_version}")
    print(f"Reference run: {ref.run_id}")
    print(f"Expected values (class 0 and class 1): {np.asarray(explainer.expected_value).tolist()}")
    print("Original features: 11 | Transformed features: 22")
    print("TreeSHAP initialized. No patient predictions performed.")
    print("Research use only.")


if __name__=="__main__":
    main()
