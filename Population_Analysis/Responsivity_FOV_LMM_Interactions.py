"""Responsivity: separate condition-by-session LMMs and within-condition LMMs.
Mouse is the only random effect; the FOVs selected by Igor are unchanged.
Requires igor2, pandas, numpy, statsmodels. No multiple-comparison adjustment.
Run GatherResponsivityPop() and save each experiment first.
"""
from pathlib import Path
import struct
import warnings

from igor2 import packed
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Set False for experiments without a control cohort (e.g. VIP, SST, PV).
INCLUDE_CTRL = True

# Fill in the paths for the included conditions, then run the script.
# CTRL_PATH is ignored when INCLUDE_CTRL = False.
CTRL_PATH = r"C:\Users\Antonio\SynologyDrive\SameCellAnalysis\Control\20260923_PC_Ctrl_Ca_SameCell.pxp"
HAB_PATH = r"C:\Users\Antonio\SynologyDrive\SameCellAnalysis\Habituation\20260922_PC_Hab_Ca_SameCell.pxp"
REW_PATH = r"C:\Users\Antonio\SynologyDrive\SameCellAnalysis\Reward\20260922_PC_Rew_Ca_SameCell.pxp"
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


def read_wave(folder, name):
    try:
        record = get_named_item(folder, name)
    except KeyError as exc:
        raise ValueError(f'Missing wave {name}. Run the FOV gather procedure and resave the PXP.') from exc
    data = np.asarray(record.wave['wave']['wData'])
    if data.ndim != 1:
        raise ValueError(f'Expected a 1D wave for {name}, got {data.shape}.')
    return data


def read_counts(filesystem):
    folder = get_igor_folder(filesystem, ('root', 'ResponsivityPerFOVPaired'))
    first, second = 1, 6
    # Require successful Igor summary, not stale/unpaired output from an aborted run.
    means = read_wave(folder, 'AvgCellsPerFOV').astype(float)
    if means.shape != (2,) or not np.isfinite(means).all():
        raise ValueError('Run the paired Igor procedure successfully and save the experiment.')
    rows = []
    for session in (first, second):
        suffix = f'_S{session}'
        counts = read_wave(folder, 'ResponsiveN' + suffix).astype(float)
        fov = read_wave(folder, 'FOV' + suffix).astype(float)
        mouse = [as_text(x).strip() for x in read_wave(folder, 'MouseID' + suffix)]
        if (not np.isfinite(counts).all() or (counts < 0).any()
                or not np.equal(counts, np.floor(counts)).all()
                or not np.isfinite(fov).all() or (fov < 0).any()
                or not np.equal(fov, np.floor(fov)).all()
                or any(not x for x in mouse)):
            raise ValueError(f'Invalid paired Igor data in S{session}.')
        rows.append(pd.DataFrame(dict(mouse=mouse, session=session,
                                     fov=fov.astype(int), responsive_count=counts)))
    if len(rows[0]) != len(rows[1]) or not rows[0].mouse.equals(rows[1].mouse):
        raise ValueError('Igor paired waves are not aligned.')
    for frame in rows:
        if frame.duplicated(['mouse', 'fov']).any():
            raise ValueError('Duplicate original FOV IDs within a session.')
        frame['paired_fov'] = np.arange(len(frame))
        frame['second_session'] = frame.session.eq(second).astype(int)
        frame['included'] = True
        frame['status'] = 'paired in Igor'
    if not np.allclose(means, [frame.responsive_count.mean() for frame in rows]):
        raise ValueError('Igor summary does not match paired counts.')
    return pd.concat(rows, ignore_index=True), first, second


def fit_counts(data, first, second):
    pairs = data[['mouse', 'paired_fov']].drop_duplicates()
    n_mice = pairs.mouse.nunique()
    if n_mice < 2 or len(pairs) < 3:
        raise ValueError('Need at least two mice and three paired FOVs to fit this LMM.')
    # Mouse random intercept only.
    model = smf.mixedlm(
        'responsive_count ~ second_session', data, groups=data.mouse,
        re_formula='1',
    )
    attempts = []
    for method in ('powell', 'lbfgs', 'bfgs'):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fit = model.fit(reml=True, method=method, maxiter=2000, disp=False)
            term = 'second_session'
            effect, se, pvalue = fit.params[term], fit.bse_fe[term], fit.pvalues[term]
            low, high = fit.conf_int().loc[term]
            notes = ' | '.join(str(item.message) for item in caught)
            attempts.append(f'{method}: converged={fit.converged}; {notes}')
            if fit.converged and se > 0 and np.isfinite([effect, se, pvalue, low, high]).all():
                return {
                    'first_session': first, 'second_session': second,
                    'mice': n_mice, 'paired_fovs': len(pairs), 'fov_session_rows': len(data),
                    'model': 'count ~ session + (1|mouse)',
                    'first_mean_count': data.loc[data.second_session.eq(0), 'responsive_count'].mean(),
                    'first_sem_count': data.loc[data.second_session.eq(0), 'responsive_count'].sem(),
                    'second_mean_count': data.loc[data.second_session.eq(1), 'responsive_count'].mean(),
                    'second_sem_count': data.loc[data.second_session.eq(1), 'responsive_count'].sem(),
                    'significant_at_0_05': bool(pvalue < 0.05),
                    'second_minus_first_cells_per_fov': effect, 'standard_error': se,
                    'ci_95_low': low, 'ci_95_high': high, 'wald_p_two_sided': pvalue,
                    'optimizer': method, 'fit_messages': ' || '.join(attempts),
                }
        except (ValueError, np.linalg.LinAlgError) as exc:
            attempts.append(f'{method}: {exc}')
    raise RuntimeError('No converged LMM with finite uncertainty. ' + ' || '.join(attempts))



def fit_interaction(data, treatment, reference="Ctrl"):
    # Mouse keys must be condition-specific for independent cohorts.
    d = data.loc[data.condition.isin([reference, treatment])].copy()
    d['treatment'] = d.condition.eq(treatment).astype(int)
    d['mouse_group'] = d.condition + ':' + d.mouse
    for condition in (reference, treatment):
        subset = d.loc[d.condition.eq(condition)]
        if subset.mouse.nunique() < 2 or subset.paired_fov.nunique() < 3:
            raise ValueError(f'{condition}: need at least two mice and three paired FOVs.')
    model = smf.mixedlm('responsive_count ~ second_session * treatment', d,
                        groups=d.mouse_group, re_formula='1')
    term = 'second_session:treatment'
    attempts = []
    for method in ('powell', 'lbfgs', 'bfgs'):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fit = model.fit(reml=True, method=method, maxiter=2000, disp=False)
            effect, se, pvalue = fit.params[term], fit.bse_fe[term], fit.pvalues[term]
            low, high = fit.conf_int().loc[term]
            attempts.append(f'{method}: converged={fit.converged}; ' +
                            ' | '.join(str(w.message) for w in caught))
            if fit.converged and se > 0 and np.isfinite([effect, se, pvalue, low, high]).all():
                return dict(comparison=f'{treatment} vs {reference}',
                            interaction_cells_per_fov=effect, standard_error=se,
                            ci_95_low=low, ci_95_high=high, wald_p_two_sided=pvalue,
                            optimizer=method, fit_messages=' || '.join(attempts),
                            model='count ~ session * condition + (1|mouse)')
        except (ValueError, np.linalg.LinAlgError) as exc:
            attempts.append(f'{method}: {exc}')
    raise RuntimeError('No converged interaction LMM with finite uncertainty. ' + ' || '.join(attempts))


def main():
    paths = {'Hab': HAB_PATH, 'Rew': REW_PATH}
    if INCLUDE_CTRL:
        paths = {'Ctrl': CTRL_PATH, **paths}
    for condition, path in paths.items():
        if not path or not Path(path).is_file():
            raise ValueError(f'Set {condition.upper()}_PATH to a saved .pxp file at the top of the script.')
    if len({Path(p).resolve() for p in paths.values()}) != len(paths):
        raise ValueError('Supply distinct experiment files for all included conditions.')
    frames = []
    for condition, path in paths.items():
        print(f'Loading {condition}: {path}')
        # Tolerant reader preserves implicit-root handling from previous script.
        _, filesystem, skipped = load_pxp_tolerant(Path(path))
        if len(skipped):
            print(f'Skipped {len(skipped)} unsupported waves; required waves must be readable.')
        d, first, second = read_counts(filesystem)
        d['condition'] = condition
        frames.append(d)
    data = pd.concat(frames, ignore_index=True)
    print('\nRandom effects: mouse only (no FOV random effect).')
    print('\nWithin-condition LMMs (unadjusted two-sided Wald p-values)')
    individual = []
    for condition, d in data.groupby('condition', sort=False):
        print(f'\n{condition}: {d.paired_fov.nunique()} paired FOVs across {d.mouse.nunique()} mice')
        for session in (1, 6):
            vals = d.loc[d.session.eq(session), 'responsive_count']
            print(f'S{session}: {vals.mean():.2f} ± {vals.sem():.2f} cells/FOV (mean ± SEM)')
        try:
            result = fit_counts(d, 1, 6)
            individual.append(dict(condition=condition, **result))
            print(f"S6 − S1: {result['second_minus_first_cells_per_fov']:.3g} cells/FOV "
                  f"(95% CI {result['ci_95_low']:.3g} to {result['ci_95_high']:.3g}); "
                  f"Wald p = {result['wald_p_two_sided']:.6g}")
            print(result['fit_messages'])
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            individual.append(dict(condition=condition, error=str(exc)))
            print(f'LMM unavailable: {exc}')
    print('\nSession × condition interactions (unadjusted two-sided Wald p-values)')
    interactions = []
    comparisons = [('Hab', 'Ctrl'), ('Rew', 'Ctrl')] if INCLUDE_CTRL else []
    comparisons.append(('Rew', 'Hab'))
    for treatment, reference in comparisons:
        try:
            result = fit_interaction(data, treatment, reference)
            interactions.append(result)
            print(f"\n{treatment} vs {reference}: (S6 − S1) {treatment} − (S6 − S1) {reference} = "
                  f"{result['interaction_cells_per_fov']:.3g} cells/FOV "
                  f"(95% CI {result['ci_95_low']:.3g} to {result['ci_95_high']:.3g}); "
                  f"interaction Wald p = {result['wald_p_two_sided']:.6g}")
            print(result['fit_messages'])
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            interactions.append(dict(comparison=f'{treatment} vs {reference}', error=str(exc)))
            print(f'{treatment} vs {reference} interaction unavailable: {exc}')
    if INCLUDE_CTRL:
        output = Path(CTRL_PATH).parent / 'responsivity_condition_interactions_mouse_only'
    else:
        output = Path(HAB_PATH).parent / f'{Path(HAB_PATH).stem}_responsivity_condition_interactions_mouse_only'
    output.mkdir(exist_ok=True)
    data.to_csv(output / 'fov_counts.csv', index=False)
    pd.DataFrame(individual).to_csv(output / 'individual_lmm.csv', index=False)
    pd.DataFrame(interactions).to_csv(output / 'interaction_lmm.csv', index=False)
    print(f'\nResults: {output}')


if __name__ == '__main__':
    main()
