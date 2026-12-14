import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch
import uuid

from app.ml import predict_v3_1 as engine
from app.ml import data_quality_v3_1 as quality
from app.ml import explain_v3_1 as xai
from app.agents import graph_v3_1 as graph
from app.agents import reasoning_agent_v3_1 as reasoning
from app.agents import report_agent_v3_1 as reporter
from app.agents.validate_end_to_end_v3_1 import verify_report, compare_reports

SEED = 42
PROB_TOL = 1e-10
SHAP_TOL = xai.ADD_TOL
CONFIGS = ('standalone_ml', 'guarded_ml_shap', 'sequential_full', 'agentic_graph')
A = dict(zip(engine.FEATURE_COLUMNS, (80,65,95,16,98,85,1.2,.9,13.5,250,7.5)))
B = dict(zip(engine.FEATURE_COLUMNS, (125,100,150,30,89,60,5.5,3.2,8.5,95,20.5)))
STAY, SUBJECT = 123456789, 987654321  # Fictional identifiers; no SQL.


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_artifacts():
    """Verify disk bytes, not just cached objects."""
    engine._verified_bytes(engine.CONFIG_DIR/'final_model_config.json', engine.CONFIG_SHA256)
    engine._verify_sidecar(engine.CONFIG_DIR/'final_model_config.sha256', engine.CONFIG_SHA256)
    engine._verified_bytes(engine.CONFIG_DIR/'artifact_manifest.json', engine.ARTIFACT_MANIFEST_SHA256)
    engine._verify_sidecar(engine.CONFIG_DIR/'artifact_manifest.sha256', engine.ARTIFACT_MANIFEST_SHA256)
    engine._verified_bytes(engine.EXPERIMENT_DIR/'random_forest.joblib', engine.MODEL_SHA256)
    ref = quality._load_reference()
    require(ref.csv_sha256 == reasoning.REFERENCE_CSV_SHA256, 'Wrong reference fingerprint')
    require(engine.THRESHOLD == .10802850450870666, 'Locked threshold changed')
    return ref


def synthetic_cases(ref):
    """Predefined feature schemas and adverse cases; no invented outcome labels."""
    high = ref.ranges['lactate_mean'].p99
    tail = high + max(1., abs(high)*.1)
    require(tail <= engine.MAX_ABS_VALUE, 'Synthetic tail outside engineering bound')
    valid = {
        'synthetic_A': (A, set()),
        'synthetic_B': (B, set()),
        'missing_lactate': ({**A, 'lactate_mean': None}, {'partial_missingness'}),
        'all_vitals_missing': ({**A, **dict.fromkeys(quality.VITALS)}, {'partial_missingness','all_vitals_missing'}),
        'all_labs_missing': ({**A, **dict.fromkeys(quality.LABS)}, {'partial_missingness','all_labs_missing'}),
        'empirical_lactate_tail': ({**A, 'lactate_mean': tail}, {'above_training_p99:lactate_mean'}),
        'reordered_features': (dict(reversed(list(A.items()))), set()),
    }
    invalid = {
        'not_mapping': [],
        'missing_key': {k:v for k,v in A.items() if k != 'lactate_mean'},
        'extra_key': {**A, 'age': 70},
        'boolean': {**A, 'spo2_mean': True},
        'numeric_string': {**A, 'spo2_mean': '98'},
        'nan': {**A, 'lactate_mean': float('nan')},
        'infinity': {**A, 'lactate_mean': float('inf')},
        'negative': {**A, 'lactate_mean': -1},
        'spo2_over_100': {**A, 'spo2_mean': 101},
        'technical_bound': {**A, 'platelets_mean': 1e13},
        'inconsistent_heart_rate': {**A, 'heart_rate_min': 90},
        'all_missing': dict.fromkeys(engine.FEATURE_COLUMNS),
    }
    return valid, invalid


def standalone(payload):
    """A fair baseline: the existing predictor retains structural validation."""
    try:
        p = engine.predict_mortality_v3_1(payload)
    except engine.PredictionInputError:
        return {'status':'rejected'}
    return {'status':'prediction_only', 'prediction':p}


def guarded_shap(payload):
    """Existing direct function already provides quality assessment and SHAP."""
    return xai.predict_and_explain_v3_1(payload)


def sequential(payload, *, stop_before=None):
    """Same functional components, called directly without LangGraph.

    Deliberate stage omission never fabricates a required upstream result.
    If quality is omitted, structural validation remains in the predictor;
    no evidence envelope is constructed and all dependent stages are withheld.
    """
    if stop_before == 'quality':
        return standalone(payload)
    evidence = guarded_shap(payload)
    if evidence['status'] == 'rejected' or stop_before == 'reasoning':
        return evidence
    try:
        summary = reasoning.build_reasoning_summary_v3_1(evidence)
    except reasoning.ReasoningIntegrityError:
        return {'status':'failed'}
    result = {**evidence, 'reasoning':summary}
    if stop_before == 'report':
        return result
    try:
        report = reporter.build_report_v3_1(evidence, summary)
    except reporter.ReportIntegrityError:
        return {'status':'failed'}
    return {**result, 'status':report['status'], 'report':report}


def agentic(workflow, payload):
    result = workflow.invoke({'manual_features':payload})
    report = result.get('final_report')
    if report is None:
        return {'status':result['workflow_status'], 'graph_result':result}
    return {
        'status':result['workflow_status'], 'prediction':report['mortality_assessment'],
        'data_quality':report['data_quality'], 'explanation':report['explainability'],
        'explanation_status':report['explainability']['status'],
        'reasoning':report['reasoning'], 'report':report, 'graph_result':result,
    }


def close(a,b,tol=PROB_TOL):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,abs_tol=tol,rel_tol=0)


def warning_codes(result):
    return {w['code'] for w in (result.get('data_quality') or {}).get('warnings', [])}


def check_prediction(result):
    prediction = result.get('prediction')
    require(isinstance(prediction,dict), 'Expected prediction missing')
    p = prediction['mortality_probability']
    require(math.isfinite(p) and 0 <= p <= 1, 'Invalid probability')
    require(prediction['threshold'] == engine.THRESHOLD, 'Threshold mismatch')
    require(prediction['predicted_class'] == int(p >= engine.THRESHOLD), 'Class mismatch')
    provenance = result['report']['model_information'] if result.get('report') else prediction
    require(provenance['model_sha256'] == engine.MODEL_SHA256 and
            provenance['configuration_sha256'] == engine.CONFIG_SHA256 and
            provenance['artifact_manifest_sha256'] == engine.ARTIFACT_MANIFEST_SHA256,
            'Prediction provenance mismatch')
    return p, prediction['predicted_class']


def verified_explanation(result):
    ex = result.get('explanation')
    if not ex or result.get('explanation_status') != 'verified':
        return False
    p,_ = check_prediction(result)
    base = ex.get('baseline_probability', ex.get('base_probability'))
    require(ex['additivity_passed'] is True and ex['prediction_consistency_passed'] is True,
            'Explanation integrity flags failed')
    grouped, detailed = ex['grouped_contributions'], ex['detailed_contributions']
    require(len(grouped)==11 and {r['feature'] for r in grouped}==set(engine.FEATURE_COLUMNS), 'Grouped feature coverage')
    expected = {f'numeric__{k}' for k in engine.FEATURE_COLUMNS} | {f'numeric__missingindicator_{k}' for k in engine.FEATURE_COLUMNS}
    require(len(detailed)==22 and {r['transformed_feature'] for r in detailed}==expected, 'Detailed feature coverage')
    require(close(base+math.fsum(r['shap_value'] for r in grouped),p,SHAP_TOL) and
            close(base+math.fsum(r['shap_value'] for r in detailed),p,SHAP_TOL), 'SHAP reconstruction failed')
    return True


def compare_explanations(a,b):
    """Compare all 22 terms, all grouped terms and the base, not rounded displays."""
    left,right = a['explanation'],b['explanation']
    base = lambda x:x.get('baseline_probability',x.get('base_probability'))
    require(close(base(left),base(right),SHAP_TOL), 'SHAP baseline differs')
    differences=[]
    for section,key,fields in (
        ('grouped_contributions','feature',('shap_value','numerical_contribution','missing_indicator_contribution')),
        ('detailed_contributions','transformed_feature',('shap_value',)),
    ):
        l={r[key]:r for r in left[section]}; r={v[key]:v for v in right[section]}
        require(l.keys()==r.keys(), 'SHAP feature alignment differs')
        for k in l:
            require(l[k]['is_missing']==r[k]['is_missing'], 'Missingness attribution mismatch')
            for field in fields:
                require(close(l[k][field],r[k][field],SHAP_TOL), 'SHAP component differs')
                differences.append(abs(l[k][field]-r[k][field]))
    return max(differences,default=0.)


def fixture_loader(stay_id):
    if stay_id == STAY:
        return {'stay_id':STAY,'subject_id':SUBJECT,**A,'lactate_mean':None}
    if stay_id == STAY+1:
        return None
    if stay_id == STAY+2:
        return {'stay_id':STAY,'subject_id':SUBJECT,**A}  # bad linkage
    raise RuntimeError('Synthetic connection failure')


def evaluated(config, call, payload, predictor, valid, expected_warnings):
    """Instrument correctness separately from timing."""
    with patch.object(predictor,'predict',wraps=predictor.predict) as pc, \
         patch.object(xai,'_explain_normalized',wraps=xai._explain_normalized) as xc:
        result=call(deepcopy(payload))
    p=result.get('prediction')
    if valid:
        check_prediction(result)
        require(pc.call_count==1,'Expected exactly one model inference')
        require(xc.call_count==int(config!='standalone_ml'),'Unexpected SHAP call count')
        require(verified_explanation(result)==(config!='standalone_ml'),'Unexpected explanation availability')
        if config != 'standalone_ml':
            require(expected_warnings <= warning_codes(result),'Required data-quality warning lost')
        if config in ('sequential_full','agentic_graph'):
            require(result.get('report',{}).get('status')=='complete','Complete report missing')
            require(result['report']['research_only'] is True,'Research marker missing')
            require(json.loads(json.dumps(result['report'],allow_nan=False))==result['report'],'Report is not strict JSON')
        else:
            require(not result.get('report'),'Baseline unexpectedly returned report')
    else:
        require(result['status']=='rejected' and p is None and not result.get('report'),'Invalid input not rejected')
        require(pc.call_count==0 and xc.call_count==0,'Invalid input reached inference or SHAP')
    row={'configuration':config,'expected_valid':valid,'status':result['status'],
         'prediction_available':p is not None,'verified_explanation':verified_explanation(result) if p else False,
         'quality_assessment_available':bool(result.get('data_quality')),
         'required_warning_count':len(expected_warnings),
         'required_warnings_preserved':len(expected_warnings & warning_codes(result)),
         'reasoning_available':bool(result.get('reasoning')),
         'complete_report':bool(result.get('report') and result['report']['status']=='complete'),
         'model_calls':pc.call_count,'shap_calls':xc.call_count,'validation_passed':True}
    return result,row


def run_comparison(calls,valid,invalid,predictor,loader):
    rows=[]; max_p=max_shap=0.; class_matches=0; base_results={}
    for name,(payload,expected) in valid.items():
        results={}
        for config in CONFIGS:
            result,row=evaluated(config,calls[config],payload,predictor,True,expected)
            rows.append({'scenario':name,**row});results[config]=result
        base_results[name]=results
        base,base_class=check_prediction(results['standalone_ml'])
        for config in CONFIGS[1:]:
            p,label=check_prediction(results[config]);max_p=max(max_p,abs(base-p))
            require(close(base,p) and label==base_class,f'Prediction parity failed: {name}/{config}')
            class_matches+=1
        for config in CONFIGS[2:]:
            max_shap=max(max_shap,compare_explanations(results['guarded_ml_shap'],results[config]))
        normalized,_=engine.validate_features(payload)
        r=verify_report(results['agentic_graph']['graph_result'],'manual',normalized)
        compare_reports(results['sequential_full']['report'],r)
        print(f'{name}: all four configurations PASSED')
    for name,payload in invalid.items():
        for config in CONFIGS:
            _,row=evaluated(config,calls[config],payload,predictor,False,set())
            rows.append({'scenario':name,**row})
        print(f'{name}: rejected by all four before inference')
    require(loader.call_count==0,'Manual comparison reached synthetic loader')
    for config in CONFIGS:
        p,_=check_prediction(base_results['synthetic_A'][config]);q,_=check_prediction(base_results['reordered_features'][config])
        require(close(p,q),'Reordered feature consistency failed')
    return rows,{'maximum_probability_difference':max_p,'maximum_shap_component_difference':max_shap,
                 'class_parity_matches':class_matches,'class_parity_comparisons':len(valid)*(len(CONFIGS)-1)}


def run_ablation(calls,valid):
    """Stage isolation and fault injection, not a retrained statistical ablation."""
    rows=[]
    variants={'full_system':calls['sequential_full'],
              'without_quality_guard':lambda p:sequential(p,stop_before='quality'),
              'without_reasoning':lambda p:sequential(p,stop_before='reasoning'),
              'without_report':lambda p:sequential(p,stop_before='report')}
    # One deliberately unavailable explanation, using the actual fail-closed contract.
    def without_shap(p):
        with patch.object(xai,'_explain_normalized',side_effect=xai.ExplanationError('Injected synthetic SHAP failure')):
            return calls['sequential_full'](p)
    variants['shap_unavailable']=without_shap
    allowed={
        'full_system':(True,True,True,True,'complete'),
        'without_quality_guard':(False,False,False,False,'prediction_only'),
        'without_reasoning':(True,True,False,False,None),
        'without_report':(True,True,True,False,None),
        'shap_unavailable':(True,False,True,True,'partial'),
    }
    for name in ('missing_lactate','all_vitals_missing','all_labs_missing','empirical_lactate_tail'):
        payload,expected=valid[name];base=calls['sequential_full'](payload)
        p0,c0=check_prediction(base)
        for variant,call in variants.items():
            r=call(deepcopy(payload));p,c=check_prediction(r)
            require(close(p,p0) and c==c0,'Stage omission changed common model prediction')
            q,e,reason,report,status=allowed[variant]
            require(bool(r.get('data_quality'))==q and verified_explanation(r)==e and
                    bool(r.get('reasoning'))==reason and bool(r.get('report'))==report,'Unexpected ablation capabilities')
            if status is not None: require(r['status']==status,'Unexpected ablation status')
            if q: require(expected<=warning_codes(r),'Quality warning lost')
            if variant=='shap_unavailable':
                require(not r['report']['explainability']['grouped_contributions'] and
                        r['report']['clinical_features'] is None,'Failed explanation fabricated values')
            rows.append({'scenario':name,'variant':variant,'status':r['status'],
                         'probability_difference':abs(p-p0),'prediction_preserved':True,
                         'quality_assessment':q,'verified_explanation':e,'reasoning':reason,
                         'report_available':report,'complete_report':bool(report and r['report']['status']=='complete'),
                         'partial_report':bool(report and r['report']['status']=='partial'),
                         'required_warnings_preserved':len(expected & warning_codes(r)),'required_warnings':len(expected)})
    # Confirm the actual graph also treats a genuinely unavailable explanation explicitly.
    with patch.object(xai,'_explain_normalized',side_effect=xai.ExplanationError('Injected synthetic SHAP failure')):
        r=calls['agentic_graph'](A)
    require(r['status']=='partial' and not r['report']['explainability']['grouped_contributions'] and
            r['report']['clinical_features'] is None,'Graph SHAP failure did not yield truthful partial report')
    print('Stage isolation: 4 synthetic scenarios x 5 variants PASSED')
    print('Workflow SHAP-unavailable route: PASSED')
    return rows


def run_routing(workflow,loader,predictor):
    """Graph-specific request boundary; not claimed as comparative ML accuracy."""
    rows=[]
    def verify(name,req,status,code,lookups):
        count=loader.call_count
        with patch.object(predictor,'predict',wraps=predictor.predict) as pc:
            r=workflow.invoke(req)
        require(r['workflow_status']==status and r.get('error_code')==code and
                loader.call_count-count==lookups and pc.call_count==0 and not r.get('final_report'),
                f'Unexpected routing/failure result: {name}')
        rows.append({'scenario':name,'status':status,'synthetic_loader_calls':lookups,'model_calls':0,'passed':True})
    verify('empty_request',{},'rejected','empty_request',0)
    verify('conflicting_inputs',{'stay_id':STAY,'manual_features':A},'rejected','conflicting_inputs',0)
    verify('invalid_stay_id',{'stay_id':-1},'rejected','invalid_stay_id',0)
    verify('mode_mismatch',{'input_mode':'database','manual_features':A},'rejected','mode_mismatch',0)
    verify('internal_state_injection',{'manual_features':A,'trace':[]},'rejected','invalid_request',0)
    verify('stay_not_found',{'stay_id':STAY+1},'rejected','stay_not_found',1)
    verify('wrong_linkage',{'stay_id':STAY+2},'failed','database_linkage_error',1)
    verify('connection_failure',{'stay_id':STAY+3},'failed','database_lookup_failed',1)
    count=loader.call_count
    with patch.object(predictor,'predict',wraps=predictor.predict) as pc, patch.object(xai,'_explain_normalized',wraps=xai._explain_normalized) as xc:
        db=workflow.invoke({'stay_id':STAY}); manual=workflow.invoke({'manual_features':{**A,'lactate_mean':None}})
    require(loader.call_count-count==1 and pc.call_count==2 and xc.call_count==2,'Synthetic dual-mode call count mismatch')
    payload={**A,'lactate_mean':None}; norm,_=engine.validate_features(payload)
    left=verify_report(db,'database',norm,stay=STAY,subject=SUBJECT)
    right=verify_report(manual,'manual',norm)
    pdiff,xdiff=compare_reports(left,right)
    rows.append({'scenario':'synthetic_dual_mode_parity','status':'complete','synthetic_loader_calls':1,'model_calls':2,'passed':True})
    print('Graph routing, synthetic failures and dual-mode parity: PASSED')
    return rows,{'probability_difference':pdiff,'maximum_shap_difference':xdiff}


def run_fault_integrity(calls):
    original=xai._explain_normalized
    def corrupted(predictor,features,prediction):
        ex=deepcopy(original(predictor,features,prediction));ex['grouped_contributions'][0]['shap_value']+=.5;return ex
    rows=[]
    with patch.object(xai,'_explain_normalized',side_effect=corrupted):
        for config in ('sequential_full','agentic_graph'):
            r=calls[config](A)
            require(r['status']=='failed' and not r.get('report'),'Contradictory evidence reached report')
            rows.append({'configuration':config,'scenario':'corrupted_shap','status':'failed','passed':True})
    print('Contradictory SHAP integrity: sequential and graph rejected')
    return rows


def measure(calls,valid,repetitions):
    """Warm caches, serial requests, randomised paired configuration order."""
    for call in calls.values(): call(A)
    rng=random.Random(SEED);rows=[]
    for rep in range(repetitions):
        names=list(valid);rng.shuffle(names)
        for name in names:
            configs=list(CONFIGS);rng.shuffle(configs)
            for config in configs:
                start=perf_counter();r=calls[config](deepcopy(valid[name][0]));elapsed=perf_counter()-start
                require(r.get('prediction') is not None and r['status'] not in ('failed','rejected','partial'),'Timing run failed')
                rows.append({'configuration':config,'scenario':name,'repetition':rep+1,'seconds':elapsed})
    return rows


def summary(rows,times):
    output=[]
    for config in CONFIGS:
        v=[r for r in rows if r['configuration']==config and r['expected_valid']]
        i=[r for r in rows if r['configuration']==config and not r['expected_valid']]
        t=sorted(r['seconds'] for r in times if r['configuration']==config)
        output.append({'configuration':config,'valid_scenarios':len(v),'invalid_scenarios':len(i),
            'prediction_success_count':sum(r['prediction_available'] for r in v),
            'invalid_rejected_before_inference':sum(r['status']=='rejected' and r['model_calls']==0 for r in i),
            'verified_explanation_count':sum(r['verified_explanation'] for r in v),
            'quality_assessment_count':sum(r['quality_assessment_available'] for r in v),
            'reasoning_count':sum(r['reasoning_available'] for r in v),
            'complete_report_count':sum(r['complete_report'] for r in v),
            'required_warnings_preserved':sum(r['required_warnings_preserved'] for r in v),
            'required_warning_count':sum(r['required_warning_count'] for r in v),
            'timed_requests':len(t),'mean_seconds':statistics.mean(t) if t else None,
            'median_seconds':statistics.median(t) if t else None,
            'p95_seconds':t[math.ceil(.95*len(t))-1] if t else None})
    return output


def save_results(tables,metadata):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    root=engine.EXPERIMENT_DIR/'agentic_comparative_evaluation'/f'{stamp}_{uuid.uuid4().hex[:8]}'
    root.mkdir(parents=True,exist_ok=False)
    for filename,rows in tables.items():
        require(bool(rows),f'Empty result table: {filename}')
        with (root/filename).open('x',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    s=tables['configuration_comparison.csv'];labels=['Standalone ML','Guarded ML + SHAP','Full sequential','LangGraph agentic']
    metrics=['prediction_success_count','verified_explanation_count','quality_assessment_count','reasoning_count','complete_report_count']
    titles=['Prediction','Verified SHAP','Quality assessment','Reasoning','Complete report']
    fig,ax=plt.subplots(figsize=(11,5));width=.15
    for j,(metric,title) in enumerate(zip(metrics,titles)):
        ax.bar([i+(j-2)*width for i in range(4)],[100*r[metric]/r['valid_scenarios'] for r in s],width,label=title)
    ax.set_xticks(range(4),labels);ax.set_ylabel('Valid synthetic scenarios (%)');ax.set_ylim(0,112);ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12));ax.set_title('Functional output coverage (not model accuracy)');fig.tight_layout();fig.savefig(root/'functional_coverage.png',dpi=160,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));ax.boxplot([[r['seconds']*1000 for r in tables['timing_runs.csv'] if r['configuration']==c] for c in CONFIGS]);ax.set_xticks(range(1,5),labels);ax.set_ylabel('Warm request time (ms)');ax.set_title('Descriptive local execution time');fig.tight_layout();fig.savefig(root/'workflow_latency.png',dpi=160);plt.close(fig)
    ab=tables['ablation_results.csv'];variants=list(dict.fromkeys(r['variant'] for r in ab));keys=['quality_assessment','verified_explanation','reasoning','complete_report','partial_report'];fig,ax=plt.subplots(figsize=(10,5))
    for j,key in enumerate(keys):
        ax.bar([i+(j-2)*width for i in range(len(variants))],[sum(r[key] for r in ab if r['variant']==v) for v in variants],width,label=key.replace('_',' '))
    ax.set_xticks(range(len(variants)),[v.replace('_',' ') for v in variants],rotation=20,ha='right');ax.set_ylabel('Synthetic scenarios (out of 4)');ax.set_title('Stage omission / SHAP failure experiments');ax.legend(ncol=3);fig.tight_layout();fig.savefig(root/'stage_ablation.png',dpi=160);plt.close(fig)
    artifact_hashes={p.name:sha(p) for p in sorted(root.iterdir()) if p.is_file()}
    metadata={**metadata,'evaluation_status':'completed','run_id':root.name,'generated_at':datetime.now(timezone.utc).isoformat(),'artifact_sha256':artifact_hashes}
    path=root/'comparative_evaluation_metadata.json';path.write_text(json.dumps(metadata,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    digest=sha(path);(root/'comparative_evaluation_metadata.sha256').write_text(digest+'\n',encoding='ascii')
    require(all(sha(root/name)==h for name,h in artifact_hashes.items()),'Output artifact verification failed')
    print(f'Saved results: {root}\nMetadata SHA256: {digest}')


def run(predictor,ref,workflow,loader,repetitions,*,fixtures=False):
    require(graph._trace_disabled(),'External tracing enabled; disable before running')
    valid,invalid=synthetic_cases(ref)
    calls={'standalone_ml':standalone,'guarded_ml_shap':guarded_shap,'sequential_full':sequential,'agentic_graph':lambda p:agentic(workflow,p)}
    print('\nCOMPARATIVE FUNCTIONAL EVALUATION\n'+'='*60)
    rows,parity=run_comparison(calls,valid,invalid,predictor,loader)
    print('\nABLATION AND FAILURE HANDLING\n'+'='*60)
    ablation=run_ablation(calls,valid);faults=run_fault_integrity(calls)
    routing,route_parity=run_routing(workflow,loader,predictor)
    count=loader.call_count
    times=[] if fixtures else measure(calls,valid,repetitions)
    require(loader.call_count==count,'Manual timing accessed synthetic loader')
    s=summary(rows,times)
    print('\nCONFIGURATION COMPARISON\n'+'='*60)
    for r in s:
        timing = (f"median_ms={1000*r['median_seconds']:.3f}"
                  if r['median_seconds'] is not None else "(fixture only)")
        print(f"{r['configuration']:22s} predictions={r['prediction_success_count']}/{r['valid_scenarios']} "
              f"invalid rejected={r['invalid_rejected_before_inference']}/{r['invalid_scenarios']} "
              f"SHAP={r['verified_explanation_count']} reports={r['complete_report_count']} {timing}")
    print(f"Max probability difference: {parity['maximum_probability_difference']:.3e}")
    print(f"Max SHAP component difference: {parity['maximum_shap_component_difference']:.3e}")
    if fixtures:
        print('OFFLINE FIXTURE CONFORMANCE PASSED. No actual LangGraph, model, SHAP or timing; no artifacts saved.')
        return
    check_artifacts()
    print('Locked model, configuration and reference reverified: PASSED')
    from importlib.metadata import version
    metadata={'phase':'10.8','experiment_id':engine.EXPERIMENT_ID,'research_only':True,
        'model_sha256':engine.MODEL_SHA256,'configuration_sha256':engine.CONFIG_SHA256,'artifact_manifest_sha256':engine.ARTIFACT_MANIFEST_SHA256,
        'threshold':engine.THRESHOLD,'threshold_rule':engine.THRESHOLD_RULE,'probability_method':'uncalibrated',
        'reference_csv_sha256':ref.csv_sha256,'reference_metadata_sha256':ref.metadata_sha256,'source_sha256':sha(Path(__file__)),
        'design':{'configuration_names':list(CONFIGS),'synthetic_valid_scenarios':list(valid),'synthetic_invalid_scenarios':list(invalid),
                  'seed':SEED,'repetitions':repetitions,'timing':'warm, serial, randomised order; no call-count instrumentation in timings',
                  'probability_tolerance':PROB_TOL,'shap_tolerance':SHAP_TOL,
                  'guarded_ml_shap_includes_data_quality':True,'sequential_full_matches_functional_components_on_manual_inputs':True,
                  'ablation_design':'stage isolation and SHAP failure injection; dependent stages withheld; not classifier ablation'},
        'comparison_summary':s,'prediction_parity':parity,'synthetic_routing_parity':route_parity,
        'routing_tests_passed':sum(r['passed'] for r in routing),'contradictory_evidence_tests_passed':sum(r['passed'] for r in faults),
        'environment':{'python':sys.version,'platform':platform.platform(),'packages':{p:version(p) for p in ('numpy','pandas','scikit-learn','shap','langgraph','matplotlib')}},
        'execution_constraints':{'real_database_access':False,'held_out_predictions':False,'model_retrained':False,'threshold_changed':False,
            'probability_recalibrated':False,'production_agents_modified':False,'patient_level_reports_saved':False},
        'limitations':['Synthetic functional fixtures are not a representative clinical cohort and have no outcome labels.',
                       'No predictive accuracy improvement is inferred; all configurations use the same fitted model.',
                       'Comparisons reflect selected implementations, not inherent limitations of non-agent workflows.',
                       'Ablations withhold dependent functionality; effects are not independent causal estimates.',
                       'Timing is descriptive and environment-specific; not a production concurrency benchmark.']}
    save_results({'configuration_comparison.csv':s,'functional_cases.csv':rows,'ablation_results.csv':ablation,
                  'routing_tests.csv':routing,'integrity_fault_tests.csv':faults,'timing_runs.csv':times},metadata)
    print('\nALL PHASE 10.8 COMPARATIVE EVALUATION CHECKS PASSED\nSynthetic research use only. No retraining, held-out predictions or real database access.')


def offline_fixture_run(repetitions):
    """Reuse prior Phase 10 fixtures; never report fixture measurements as actual evidence."""
    from app.agents.test_reasoning_agent_v3_1 import fixture
    from app.agents.test_eight_agent_graph_v3_1 import NodeContractRunner
    ranges={k:quality.ReferenceRange(0,1,100 if k=='spo2_mean' else 1000,100) for k in engine.FEATURE_COLUMNS}
    ranges['lactate_mean']=quality.ReferenceRange(.6,1.8,8.66364,100)
    ref=quality.ReferenceArtifact(ranges,reasoning.REFERENCE_CSV_SHA256,quality.REFERENCE_METADATA_SHA256,quality.REFERENCE_RUN_ID)
    def p(features):
        value=.1589044041 if features['heart_rate_mean'] is None else .0222652413 if features['lactate_mean'] is None else .7287023411 if features['heart_rate_mean']==125 else .0413107121
        return fixture(features,value)['prediction']
    fake=SimpleNamespace(predict=p)
    loader=Mock(side_effect=fixture_loader);workflow=NodeContractRunner(loader)
    with patch.object(quality,'get_training_reference',return_value=ref),patch.object(engine,'get_predictor',return_value=fake), \
         patch.object(xai,'_explain_normalized',side_effect=lambda pr,f,pred:fixture(f,pred['mortality_probability'])['explanation']):
        run(fake,ref,workflow,loader,repetitions,fixtures=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures-only',action='store_true')
    parser.add_argument('--repetitions',type=int,default=5)
    args=parser.parse_args()
    require(1<=args.repetitions<=30,'Repetitions must be between 1 and 30')
    print('MIMIC-IV V3.1 AGENTIC AI COMPARATIVE EVALUATION\n'+'='*60)
    if args.fixtures_only:
        offline_fixture_run(args.repetitions);return
    require(graph._trace_disabled(),'External tracing enabled; disable before running')
    ref=check_artifacts();predictor=engine.get_predictor();quality.get_training_reference()
    xai._get_tree_explainer(predictor);loader=Mock(side_effect=fixture_loader)
    workflow=graph.build_mortality_graph_v3_1(loader)
    require(set(graph.AGENT_NAMES)<=set(workflow.get_graph().nodes),'Graph node registration mismatch')
    print('Locked model, configuration, reference, TreeSHAP and graph: PASSED')
    run(predictor,ref,workflow,loader,args.repetitions)


if __name__=='__main__':
    main()
