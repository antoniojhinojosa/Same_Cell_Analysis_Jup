r"""Fit a session LMM to Igor per-FOV responsive-cell counts.

Install with: python -m pip install igor2 pandas statsmodels
Press Play in your editor to choose a saved Igor experiment.
Optional command line: python Responsivity_FOV_LMM_S1S6S7_VIP.py "C:\path\experiment.pxp"
Save the packed experiment after running GatherResponsivityPop() in Igor.
Pairing assumes the same FOV number identifies the same physical field across
sessions. If it changes, supply FOV_MAP with explicit session-2 to session-1 IDs.
"""

import argparse
from pathlib import Path
import struct
import warnings

from igor2 import packed
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Leave as None to choose a file each time you press Play.
PXP_PATH = None  # e.g. Path(r"C:\data\experiment.pxp")
# 0 = standard folder; 1 = run the saved _Pos and _Neg folders together.
VIP = 0
# (mouse ID, second-session FOV) -> first-session FOV. Others pair by number.
FOV_MAP = {}
SUMMARY = ("root", "ResponsivityPop", "FOVSummary")
COMPARISON = ("root", "ResponsivityPop", "Comparison")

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
    long_name_size = struct.unpack((byte_order or '=') + 'h', data[56:58])[0]
    if not 0 < long_name_size <= len(data) - 64:
        return '<name unavailable>'
    return data[-long_name_size:].decode('utf-8', errors='replace')

def load_pxp(path):
    """Read standard and long Igor folder names in a single pass."""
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
            record_code = header['recordType'] & packed.PACKEDRECTYPE_MASK
            if record_code == 101:
                # Igor writes long folder names as a length followed by the name bytes.
                if len(data) < 4:
                    raise ValueError(f'Incomplete long folder record {record_number}')
                name_size = struct.unpack_from(initial_byte_order + 'I', data)[0]
                name = data[4:]
                if not name or len(name) != name_size or b'\0' in name:
                    raise ValueError(f'Invalid long folder name in record {record_number}')
                # Give igor2 the folder-start record it expects, with the full name.
                record_code = 9
                data = name + b'\0'
                header = dict(header, recordType=record_code, numDataBytes=len(data))
            record_type = packed._RECORD_TYPE.get(record_code, packed._UnknownRecord)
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


def vip_folders(filesystem, second):
    root = get_igor_folder(filesystem, ('root',))
    names = {as_text(name).casefold(): as_text(name) for name in root}
    stem = 'ResponsivityPerFOVPaired'
    session_stem = f'{stem}_S1S{second}'
    stems = (stem, session_stem) if second == 6 else (session_stem,)
    return {
        label: next((names[key] for base in stems
                     if (key := f'{base}_{label}'.casefold()) in names), None)
        for label in ('Pos', 'Neg')
    }


def saved_comparisons(filesystem):
    root = get_igor_folder(filesystem, ('root',))
    names = {as_text(name).casefold() for name in root}
    available = []
    if names.intersection({'responsivityperfovpaired', 'responsivityperfov'}):
        available.append(6)
    if 'responsivityperfovpaired_s1s7' in names:
        available.append(7)
    return available


def read_counts(filesystem, comparison_session=None, paired_folder=None):
    root = get_igor_folder(filesystem, ('root',))
    paired_name = 'ResponsivityPerFOVPaired'
    compact = None
    second = comparison_session or 6
    if paired_folder is not None:
        compact = get_igor_folder(filesystem, ('root', paired_folder))
        paired_output = True
    elif second == 7:
        compact = get_igor_folder(filesystem, ('root', paired_name + '_S1S7'))
        paired_output = True
    elif paired_name.casefold() in {as_text(name).casefold() for name in root}:
        compact = get_named_item(root, paired_name)
        paired_output = True
    else:
        paired_output = False
        try:
            compact = get_named_item(root, 'ResponsivityPerFOV')
        except KeyError:
            pass

    if compact is not None:
        first = 1
        rows = []
        for session in (first, second):
            suffix = f'_S{session}'
            counts = read_wave(compact, 'ResponsiveN' + suffix).astype(float)
            fov = read_wave(compact, 'FOV' + suffix).astype(float)
            mouse = [as_text(value).strip() for value in read_wave(compact, 'MouseID' + suffix)]
            measured = counts[~np.isnan(counts)]
            if (not np.isfinite(fov).all() or (fov < 0).any()
                    or not np.equal(fov, np.floor(fov)).all()
                    or not np.isfinite(measured).all() or (measured < 0).any()
                    or not np.equal(measured, np.floor(measured)).all()
                    or any(not identifier for identifier in mouse)):
                raise ValueError(f'Invalid mouse ID, field number or count in S{session}.')
            rows.append(pd.DataFrame({
                'mouse': mouse, 'session': session, 'fov': fov.astype(int),
                'responsive_count': counts,
            }))
        data = pd.concat(rows, ignore_index=True)
        valid = data.responsive_count.notna()
    else:
        summary = get_igor_folder(filesystem, SUMMARY)
        comparison = get_igor_folder(filesystem, COMPARISON)
        sessions = read_wave(comparison, 'SessionNumbers').astype(float)
        if (len(sessions) != 2 or not np.isfinite(sessions).all()
                or len(set(sessions)) != 2 or not np.equal(sessions, np.floor(sessions)).all()):
            raise ValueError('Expected two distinct integer values in Comparison:SessionNumbers.')
        first, second = map(int, sessions)

        data = pd.DataFrame({
            'mouse': [as_text(x).strip() for x in read_wave(summary, 'MouseID')],
            'session': read_wave(summary, 'Session'),
            'fov': read_wave(summary, 'FOV'),
            'responsive_count': read_wave(summary, 'ResponsiveN'),
            'valid_cells': read_wave(summary, 'ValidN'),
        })
        numeric = data.drop(columns='mouse')
        values = numeric.to_numpy(dtype=float)
        if (not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all()
                or (values < 0).any() or data.mouse.eq('').any()
                or (data.responsive_count > data.valid_cells).any()):
            raise ValueError('Invalid mouse ID, session, FOV or count in FOVSummary.')
        data[numeric.columns] = numeric.astype(int)
        if not data.session.isin([first, second]).all():
            raise ValueError('FOVSummary contains a session outside Comparison:SessionNumbers. Regather in Igor.')

        valid = data.valid_cells.gt(0)

    if comparison_session is not None and (first, second) != (1, comparison_session):
        raise ValueError(f'The file contains S{first}–S{second} rather than S1–S{comparison_session}.')

    data['second_session'] = data.session.eq(second).astype(int)
    if paired_output:
        if not rows[0].mouse.equals(rows[1].mouse) or rows[1].duplicated(['mouse', 'fov']).any():
            raise ValueError('The paired Igor waves have inconsistent mouse IDs or duplicate later FOVs. Regather in Igor.')
        data['paired_fov'] = np.tile(rows[0].fov.to_numpy(), 2)
    else:
        data['paired_fov'] = [
            FOV_MAP.get((mouse, fov), fov) if is_second else fov
            for mouse, fov, is_second in zip(data.mouse, data.fov, data.second_session)
        ]
    keys = ['mouse', 'paired_fov']
    if data.duplicated(keys + ['session']).any():
        raise ValueError('Duplicate mouse/FOV/session rows. Check the Igor source filter and FOV_MAP.')
    data['included'] = False
    data['status'] = np.where(valid, 'no valid counterpart', 'no valid cells')
    pair_sizes = data.loc[valid].groupby(keys)['session'].transform('size')
    data.loc[pair_sizes.index[pair_sizes.eq(2)], ['included', 'status']] = [True, 'included']
    return data, first, second


def fit_counts(data, first, second):
    pairs = data[['mouse', 'paired_fov']].drop_duplicates()
    n_mice = pairs.mouse.nunique()
    if n_mice < 2 or len(pairs) < 3:
        raise ValueError('Need at least two mice and three paired FOVs to fit this LMM.')
    if data.sort_values("second_session").groupby(["mouse", "paired_fov"]).responsive_count.diff().dropna().nunique() < 2:
        raise ValueError('All paired count differences are identical. An LMM standard error is not estimable.')

    model = smf.mixedlm(
        'responsive_count ~ second_session', data, groups=data.mouse, re_formula='1',
    )
    attempts = []
    for method in ('lbfgs', 'powell', 'bfgs'):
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


def choose_experiment():
    from tkinter import Tk, filedialog

    window = Tk()
    try:
        window.withdraw()
        filename = filedialog.askopenfilename(
            parent=window,
            title="Select the Igor packed experiment",
            filetypes=[("Igor packed experiments", "*.pxp")],
        )
    finally:
        window.destroy()
    return Path(filename) if filename else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pxp', type=Path, nargs='?', default=PXP_PATH)
    parser.add_argument('--second-session', type=int, choices=(6, 7))
    args = parser.parse_args()
    if VIP not in (0, 1):
        parser.error("Set VIP to 0 or 1.")
    path = args.pxp if args.pxp is not None else choose_experiment()
    if path is None:
        print("No file selected.")
        return
    if not path.is_file():
        parser.error('Supply the path to the saved Igor packed experiment (.pxp).')
    _, filesystem, skipped = load_pxp(path)
    if skipped.empty:
        skipped = None
    else:
        print(f'Skipped {len(skipped)} unsupported wave(s). Required waves must be readable.')

    second = args.second_session
    if second is None:
        if VIP == 1:
            available = [session for session in (6, 7) if all(vip_folders(filesystem, session).values())]
            if not available:
                parser.error('No complete VIP comparison found. Save both _Pos and _Neg folders '
                             'for S1–S6 or S1–S7 in the experiment.')
        else:
            available = saved_comparisons(filesystem)
        if len(available) == 2:
            from tkinter import Tk, messagebox

            window = Tk()
            try:
                window.withdraw()
                use_s7 = messagebox.askyesnocancel(
                    'Choose responsivity comparison',
                    'This experiment contains both comparisons. Use S1–S7? '
                    'Choose No for S1–S6.',
                    parent=window,
                )
            finally:
                window.destroy()
            if use_s7 is None:
                return
            second = 7 if use_s7 else 6
        elif available:
            second = available[0]
    if VIP == 0:
        run_comparison(path, filesystem, skipped, second)
        return

    folders = vip_folders(filesystem, second)
    missing = [label for label, folder in folders.items() if folder is None]
    if missing:
        parser.error(f'S1–S{second} is missing its saved VIP folder(s): {", ".join(missing)}. '
                     'Gather both classes in Igor and save the experiment.')
    failures = []
    for label, folder in folders.items():
        try:
            run_comparison(path, filesystem, skipped, second, folder, label)
        except (KeyError, ValueError, RuntimeError) as exc:
            failures.append(f'VIP {label}: {exc}')
    if failures:
        parser.exit(1, '\n'.join(failures) + '\n')


def run_comparison(path, filesystem, skipped, second, paired_folder=None, label=None):
    data, first, second = read_counts(filesystem, second, paired_folder)
    output = path.parent / f'{path.stem}_responsivity_fov_lmm_S{first}S{second}'
    if paired_folder is not None:
        print(f'\nVIP {label}: root:{paired_folder}')
        output = output.with_name(f'{output.name}_{label}')
    output.mkdir(exist_ok=True)
    if skipped is not None:
        skipped.to_csv(output / 'skipped_igor_waves.csv', index=False)
    data.to_csv(output / 'fov_counts.csv', index=False)
    result_path = output / 'lmm_result.csv'
    # Remove results from a previous run before fitting the current data.
    result_path.unlink(missing_ok=True)
    result = fit_counts(data.loc[data.included].copy(), first, second)
    if paired_folder is not None:
        result.update(responsivity_class=label, igor_output_folder=paired_folder)
    pd.DataFrame([result]).to_csv(result_path, index=False)
    print(f"Paired FOVs: {result['paired_fovs']} across {result['mice']} mice.")
    print(f"Excluded FOV-session rows: {(~data.included).sum()}. See fov_counts.csv.")
    for label, session in (('first', first), ('second', second)):
        print(f"S{session}: {result[f'{label}_mean_count']:.2f} ± "
              f"{result[f'{label}_sem_count']:.2f} cells/FOV (mean ± SEM across paired FOVs).")
    significance = "significant" if result['significant_at_0_05'] else "not significant"
    print(f"LMM: Wald p = {result['wald_p_two_sided']:.4g} ({significance} at α = 0.05).")
    print(f"S{second} − S{first}: {result['second_minus_first_cells_per_fov']:.3g} cells/FOV "
          f"(95% CI {result['ci_95_low']:.3g} to {result['ci_95_high']:.3g}).")
    if result['fit_messages']:
        print(result['fit_messages'])
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
