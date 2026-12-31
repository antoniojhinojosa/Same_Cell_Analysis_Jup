"""Population optogenetic effects, S1/S6/S7. Run in Spyder or with python.
Install once: pip install igor2 numpy pandas scipy statsmodels
No matching, source modification, or multiple-testing correction.
"""
from pathlib import Path
from itertools import combinations
import struct
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLMParams
from igor2 import packed

# EDIT THESE SETTINGS
PXP_PATH = Path(r"C:\Users\Antonio\SynologyDrive\SameCellAnalysis\RevOpto\20261212_RevOptoVIP_MLSpike.pxp")
IGOR_FOLDER = ('root', 'AllDataLoco_N2')
WAVES = {1: 'ROIDataSess1', 6: 'ROIDataSess6'} #, 7: 'ROIDataSess7'
OUTCOMES = ('DeltaAvgAmp',) #'DeltaAI'
MOUSE_COLUMN = 'Mouse'  # Igor dimension label, or zero-based column number
# Optional stable cell identifier; leave None for independently sampled populations.
# NEVER use row number as cell identity. Only set if IDs truly identify the same cells across sessions.
CELL_ID_COLUMN = None
# Optional explicit column positions if the Igor waves have missing column labels.
COLUMN_OVERRIDES = {}  # e.g. {'Mouse': 0, 'DeltaAvgAmp': 11, 'DeltaAI': 16}
OUTPUT_DIR = PXP_PATH.parent / f'{PXP_PATH.stem}_population_opto_S1S6S7_LMM'
MAXITER = 10000

def as_text(value):
    return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else str(value)

def get_named_item(mapping, wanted):
    for key, value in mapping.items():
        if as_text(key) == wanted:
            return value
    matches = [value for key, value in mapping.items() if as_text(key).casefold() == wanted.casefold()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise KeyError(f'Ambiguous case-insensitive name: {wanted!r}')
    raise KeyError(wanted)

def get_igor_folder(filesystem, folder_path):
    node = filesystem
    traversed = []
    for component in folder_path:
        try:
            node = get_named_item(node, component)
        except KeyError as exc:
            available = sorted(as_text(key) for key in node.keys())
            location = ':'.join(traversed) if traversed else '<experiment root>'
            raise KeyError(f'Folder {component!r} not found below {location}. Available names: {available}') from exc
        if not isinstance(node, dict):
            raise TypeError(f'{component!r} in the Igor path is not a data folder')
        traversed.append(component)
    return node

def version7_wave_name(data, byte_order):
    """Extract the UTF-8 long name stored at the end of a version-7 wave."""
    if len(data) < 64:
        return '<name unavailable>'
    long_name_size = struct.unpack(byte_order + 'h', data[56:58])[0]
    if not 0 < long_name_size <= len(data) - 64:
        return '<name unavailable>'
    return data[-long_name_size:].decode('utf-8', errors='replace')

def load_pxp_tolerant(path):
    """Load a PXP while reporting and skipping unsupported binary-wave versions."""
    records, skipped, folder_stack = [], [], ['root']
    root_end_markers = 0
    byte_order, initial_byte_order = None, '='
    with open(path, 'rb') as stream:
        record_number = 0
        while True:
            header_struct = packed.setup_packed_file_record_header(byte_order=initial_byte_order)
            header_bytes = bytes(stream.read(header_struct.size))
            if not header_bytes:
                break
            if len(header_bytes) < header_struct.size:
                raise ValueError('Incomplete packed-experiment record header')
            header = header_struct.unpack_from(header_bytes)
            if header['version'] and not byte_order:
                reorder = packed._need_to_reorder_bytes(header['version'])
                byte_order = initial_byte_order = packed._byte_order(reorder)
                if reorder:
                    header_struct = packed.setup_packed_file_record_header(byte_order=byte_order)
                    header = header_struct.unpack_from(header_bytes)
            data = bytes(stream.read(header['numDataBytes']))
            if len(data) < header['numDataBytes']:
                raise ValueError('Incomplete packed-experiment record data')
            record_type = packed._RECORD_TYPE.get(header['recordType'] & packed.PACKEDRECTYPE_MASK, packed._UnknownRecord)
            try:
                record = record_type(header, data, byte_order=byte_order)
                class_name = type(record).__name__
                if class_name == 'FolderStartRecord':
                    folder_stack.append(as_text(record.null_terminated_text))
                elif class_name == 'FolderEndRecord':
                    if len(folder_stack) == 1:
                        # Preserve igor2's implicit root when Igor closes it.
                        root_end_markers += 1
                        record_number += 1
                        continue
                    folder_stack.pop()
                records.append(record)
            except ValueError as exc:
                message = str(exc)
                if 'invalid binary wave version:' not in message:
                    raise
                wave_name = version7_wave_name(data, byte_order) if message.endswith(': 7') else '<name unavailable>'
                skipped.append({'record_number': record_number, 'wave_name': wave_name, 'igor_folder': ':'.join(folder_stack), 'reason': message})
            record_number += 1
    if len(folder_stack) != 1:
        raise ValueError('Unclosed Igor folders: ' + ':'.join(folder_stack))
    if root_end_markers:
        print(f'Ignored {root_end_markers} closing marker(s) for the implicit root folder.')
    return records, packed._build_filesystem(records), pd.DataFrame(
        skipped, columns=['record_number', 'wave_name', 'igor_folder', 'reason'])

def column_labels(payload, axis, size):
    raw = payload.get('labels', [])
    if axis >= len(raw) or len(raw[axis]) == 0:
        return ['']*size
    labels = [as_text(x).replace('\x00','').strip() for x in raw[axis]]
    if len(labels) == size+1:
        labels = labels[1:]
    elif len(labels) > size:
        labels = labels[-size:]
    return labels + ['']*max(0,size-len(labels))


def read_table(filesystem, session, wave_name):
    folder = get_igor_folder(filesystem, IGOR_FOLDER)
    payload = get_named_item(folder, wave_name).wave['wave']
    data = np.asarray(payload['wData'], dtype=float)
    if data.ndim != 2:
        raise ValueError(f'{wave_name}: expected rows=cells, columns=properties; found {data.shape}')
    labels = column_labels(payload, 1, data.shape[1])
    lookup = {label.casefold(): i for i,label in enumerate(labels) if label}
    def index_for(spec):
        if isinstance(spec, (int,np.integer)):
            index = int(spec)
        elif spec in COLUMN_OVERRIDES:
            index = int(COLUMN_OVERRIDES[spec])
        elif str(spec).casefold() in lookup:
            index = lookup[str(spec).casefold()]
        else:
            raise KeyError(f'{wave_name}: column {spec!r} missing. Available labels: '
                           f'{list(enumerate(labels))}. Set COLUMN_OVERRIDES if needed.')
        if not 0 <= index < data.shape[1]:
            raise IndexError(f'{wave_name}: column {index} outside wave')
        return index
    frame = pd.DataFrame({'mouse':data[:,index_for(MOUSE_COLUMN)], 'session':session,
                          'source_wave':wave_name, 'source_row':np.arange(len(data))})
    for outcome in OUTCOMES:
        frame[outcome] = data[:,index_for(outcome)]
    if CELL_ID_COLUMN is not None:
        frame['cell'] = data[:,index_for(CELL_ID_COLUMN)]
        valid = np.isfinite(frame.mouse) & np.isfinite(frame.cell)
        if frame.loc[valid].duplicated(['mouse','cell']).any():
            raise ValueError(f'{wave_name}: duplicate cell IDs within mouse')
    return frame


def fit_pair(all_data, outcome, first, second):
    data = all_data[all_data.session.isin([first,second])].copy()
    ok = np.isfinite(data.mouse) & np.isfinite(data[outcome])
    if CELL_ID_COLUMN is not None:
        ok &= np.isfinite(data.cell)
    excluded = int((~ok).sum())
    data = data.loc[ok].copy()
    before_pairing = len(data)
    if CELL_ID_COLUMN is not None:
        present = data.groupby(['mouse','cell']).session.transform('nunique')
        data = data.loc[present.eq(2)].copy()
    row = dict(outcome=outcome, contrast=f'S{first}_vs_S{second}',
               effect_definition=f'S{second} minus S{first}',
               cells_first=int(data.session.eq(first).sum()),
               cells_second=int(data.session.eq(second).sum()), mice=int(data.mouse.nunique()),
               invalid_rows_excluded=excluded, unpaired_rows_excluded=before_pairing-len(data),
               adjustment='none', converged=False, effect=np.nan, standard_error=np.nan,
               ci_low=np.nan, ci_high=np.nan, raw_p=np.nan,
               model='outcome ~ second + (1|mouse)' + (' + (1|cell within mouse)' if CELL_ID_COLUMN is not None else ''))
    for session in [first,second]:
        values=data.loc[data.session.eq(session),outcome]
        row[f'S{session}_mean']=values.mean()
        row[f'S{session}_SEM']=values.sem()  # descriptive SEM across cells
        row[f'S{session}_mice']=int(data.loc[data.session.eq(session),'mouse'].nunique())
    if data.mouse.nunique()<2 or min(row['cells_first'],row['cells_second'])<2:
        row['fit_status']='insufficient data'
        return row
    data['value']=data[outcome]
    data['second']=(data.session==second).astype(float)
    # Standardization helps numerical conditioning; reported estimates return to original units.
    centre=float(data.value.mean()); scale=float(data.value.std())
    if not np.isfinite(scale) or scale<=0:
        row['fit_status']='zero/undefined outcome variance'
        return row
    data['value']=(data.value-centre)/scale
    random_cell=CELL_ID_COLUMN is not None
    schedule=[(m,None,'default') for m in ['lbfgs','bfgs','cg','powell']]
    for mouse_var,cell_var in [(0.001,.001),(.001,.1),(.001,1),(.1,.001),(.1,.1),(.1,1),(1,.1),(1,1),(10,1)]:
        params=MixedLMParams.from_components(cov_re=np.array([[mouse_var]]),
                    vcomp=np.array([cell_var]) if random_cell else np.empty(0))
        for method in ['lbfgs','bfgs']:
            schedule.append((method,params,f'mouse={mouse_var}, cell={cell_var}'))
    attempts=[];good=[];best_ll=-np.inf;best_start=None
    for method,initial,description in schedule:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                kwargs = {'vc_formula':{'cell':'0 + C(cell)'}} if random_cell else {}
                fit=smf.mixedlm('value ~ second',data,groups=data.mouse,re_formula='1',**kwargs).fit(
                    reml=False,method=method,maxiter=MAXITER,disp=False,
                    start_params=initial.copy() if initial is not None else None)
                cov=fit.cov_params().loc[['Intercept','second'],['Intercept','second']].to_numpy(float)
                ll=float(fit.llf)
                usable=(fit.converged and np.isfinite(fit.params).all() and np.isfinite(ll)
                        and np.isfinite(fit.bse['second']) and fit.bse['second']>0
                        and np.isfinite(fit.pvalues['second']) and np.isfinite(cov).all()
                        and np.linalg.eigvalsh(cov).min()>0
                        and not any('not positive definite' in str(w.message).lower() or
                                    'covariance is singular' in str(w.message).lower() for w in caught))
            messages=' | '.join(str(w.message) for w in caught)
            attempts.append(f'{method} ({description}): converged={fit.converged}; usable={usable}; llf={ll}; {messages}')
            if np.isfinite(ll) and np.isfinite(fit.params).all() and ll>best_ll:
                best_ll=ll;best_start=fit.params_object.copy()
            if usable:good.append((ll,fit,messages,method))
            if sum(abs(x[0]-best_ll)<1e-5 for x in good)>=2:break
        except Exception as exc:
            attempts.append(f'{method} ({description}): {type(exc).__name__}: {exc}')
    row['optimizer_attempts']=' || '.join(attempts)
    row['attempt_count']=len(attempts)
    good=[g for g in good if g[0]>=best_ll-1e-5]
    if not good:
        row['fit_status']='fit failed; inspect optimizer_attempts'
        return row
    _,fit,messages,method=max(good,key=lambda x:x[0])
    ci=fit.conf_int().loc['second']*scale
    row.update(converged=True,fit_status='ok',effect=float(fit.params['second']*scale),
               standard_error=float(fit.bse['second']*scale),raw_p=float(fit.pvalues['second']),
               ci_low=float(ci.iloc[0]),ci_high=float(ci.iloc[1]),optimizer=method,warnings=messages,
               mouse_variance=float(fit.cov_re.iloc[0,0]*scale**2),
               residual_variance=float(fit.scale*scale**2))
    if random_cell:row['cell_variance']=float(fit.vcomp[0]*scale**2)
    return row


def significance_stars(p_value, converged=True):
    if not converged or not np.isfinite(p_value):
        return 'fit failed'
    return '***' if p_value < .001 else '**' if p_value < .01 else '*' if p_value < .05 else 'ns'


def make_readable_summary(data, results):
    rows=[]
    for outcome in OUTCOMES:
        row={'Outcome':outcome}
        for session in sorted(WAVES):
            values=data.loc[data.session.eq(session) & np.isfinite(data.mouse),outcome]
            values=values[np.isfinite(values)]
            row[f'S{session} mean ± SEM']=f'{values.mean():.4f} ± {values.sem():.4f}' if len(values) else 'no data'
            row[f'S{session} cells']=len(values)
        for first,second in combinations(sorted(WAVES),2):
            contrast=f'S{first}_vs_S{second}'
            match=results.loc[results.outcome.eq(outcome) & results.contrast.eq(contrast)]
            if len(match)!=1:
                row[f'S{first}–S{second} p']='not available'
                row[f'S{first}–S{second} stars']='not available'
                continue
            result=match.iloc[0]
            stars=significance_stars(result.raw_p,bool(result.converged))
            row[f'S{first}–S{second} p']=f'{result.raw_p:.4g}' if stars!='fit failed' else 'fit failed'
            row[f'S{first}–S{second} stars']=stars
        rows.append(row)
    return pd.DataFrame(rows)


def save_readable_summary(data, results):
    summary=make_readable_summary(data,results)
    summary.to_csv(OUTPUT_DIR/'population_opto_summary.csv',index=False,encoding='utf-8-sig')
    note=('Mean ± SEM across finite cell values with valid mouse IDs. '
          'Stars refer to the pairwise mouse-adjusted LMM, not tests of each session against zero. '
          '* p < 0.05; ** p < 0.01; *** p < 0.001; ns p ≥ 0.05. '
          'Two-sided, unadjusted p-values; no Holm correction. '
          'Fit failed is not equivalent to ns.')
    if CELL_ID_COLUMN is not None:
        note+=' Means describe all available cells per session; model cohorts contain only paired cells for each contrast.'
    html=('<!doctype html><meta charset="utf-8"><title>Population optogenetic results</title>'
          '<style>body{font:15px Arial;margin:32px;color:#222}table{border-collapse:collapse}'
          'th,td{border:1px solid #bbb;padding:12px;text-align:center}th{background:#ddd}'
          'tr:nth-child(even){background:#f4f4f4}p{max-width:1100px;line-height:1.5}</style>'
          '<h2>Population optogenetic effects: S1, S6 and S7</h2>'
          +summary.to_html(index=False,border=0)+'<p>'+note+'</p>')
    (OUTPUT_DIR/'population_opto_summary.html').write_text(html,encoding='utf-8')
    print('\nSESSION MEANS ± SEM AND PAIRWISE SIGNIFICANCE\n')
    print(summary.to_string(index=False))
    print('\n'+note)
    return summary


def main():
    print(f"Running {__file__}\nLoading {PXP_PATH.resolve()}", flush=True)
    if not PXP_PATH.is_file():raise FileNotFoundError(PXP_PATH)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    try:
        _,filesystem=packed.load(str(PXP_PATH))
    except ValueError as exc:
        if 'invalid binary wave version:' not in str(exc):raise
        _,filesystem,skipped=load_pxp_tolerant(PXP_PATH)
        skipped.to_csv(OUTPUT_DIR/'skipped_unsupported_waves.csv',index=False)
        print(f'Skipped {len(skipped)} unsupported wave(s); required waves must still be present.')
    data=pd.concat([read_table(filesystem,s,w) for s,w in WAVES.items()],ignore_index=True)
    rows=[]
    for outcome in OUTCOMES:
        for first,second in combinations(sorted(WAVES),2):
            print(f'Fitting {outcome}: S{first} vs S{second} ...',flush=True)
            rows.append(fit_pair(data,outcome,first,second))
    results=pd.DataFrame(rows)
    data.to_csv(OUTPUT_DIR/'population_opto_input_values.csv',index=False)
    results.to_csv(OUTPUT_DIR/'population_opto_all_pairwise_LMM.csv',index=False)
    save_readable_summary(data, results)
    print('Effect is second session minus first. All p-values are two-sided and unadjusted.')
    print('Source waves are already Pos-filtered; finite outcome values are used independently.')
    print('Mouse IDs must identify the same animals consistently in every input wave.')
    print('Results:',OUTPUT_DIR)
    return results

if __name__ == '__main__':
    results=main()
