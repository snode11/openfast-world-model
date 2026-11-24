"""Opt-in physics for owned NREL 5MW FAST.Farm cases."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PHYSICS_KEYS = ("tower_flex", "dynamic_stall", "tower_shadow", "blade_torsion")
BEAMDYN_FILES = ("NRELOffshrBsline5MW_BeamDyn.dat", "NRELOffshrBsline5MW_BeamDyn_Blade.dat")
BEAMDYN_NODES = (1, 10, 19, 28, 37, 49)
BEAMDYN_PROFILE_FILE = Path(__file__).parent / "simulators/fastfarm/inputs/template/BeamDyn_profiles.json"
_BEAMDYN_PROFILE_BYTES = BEAMDYN_PROFILE_FILE.read_bytes()
_BEAMDYN_PROFILES = json.loads(_BEAMDYN_PROFILE_BYTES)
BEAMDYN_PROFILE_SHA256 = hashlib.sha256(_BEAMDYN_PROFILE_BYTES).hexdigest()
BEAMDYN_REFERENCE_DT = _BEAMDYN_PROFILES["profiles"]["reference"]["DT"]
BEAMDYN_DT = _BEAMDYN_PROFILES["profiles"]["fast"]["DT"]
BEAMDYN_FIDELITY_KEY = "blade_torsion_fidelity"
_COMPACT_PROFILE_BYTES = BEAMDYN_PROFILE_FILE.with_name('BeamDyn_compact24.json').read_bytes()
_COMPACT_PROFILE = json.loads(_COMPACT_PROFILE_BYTES)
_COMPACT_PROFILE_SHA256 = hashlib.sha256(_COMPACT_PROFILE_BYTES).hexdigest()
BEAMDYN_FIDELITIES = (*_BEAMDYN_PROFILES['profiles'], 'compact24')
BEAMDYN_BLADE_SHA256 = "b6031e7e0ebc1b31d905454f0c1aa1af8edd01e2f7882c60047a19bdbdb44138"
TOWER_DOFS = ("TwFADOF1", "TwFADOF2", "TwSSDOF1", "TwSSDOF2")
UA_PARAMETER_KEY = "dynamic_stall_parameters"
UA_PARAMETER_SETS = ("official", "polar_consistent")
UA_BUNDLE = Path(__file__).parent / "simulators/fastfarm/inputs/polar_consistent/Airfoils"
UA_FIELDS = (
    "alpha0 alpha1 alpha2 eta_e C_nalpha T_f0 T_V0 T_p T_VL b1 b2 b5 "
    "A1 A2 A5 S1 S2 S3 S4 Cn1 Cn2 St_sh Cd0 Cm0 k0 k1 k2 k3 k1_hat "
    "x_cp_bar UACutout filtCutOff"
).split()
UA_DEFAULTS = set("eta_e T_f0 T_V0 T_p T_VL b1 b2 b5 A1 A2 A5 St_sh x_cp_bar UACutout filtCutOff".split())


def normalize_physics(options=None):
    if options is None:
        options = {}
    if not isinstance(options, dict) or set(options) - set(PHYSICS_KEYS) - {UA_PARAMETER_KEY, BEAMDYN_FIDELITY_KEY}:
        raise ValueError("physics must contain only " + ", ".join((*PHYSICS_KEYS, UA_PARAMETER_KEY, BEAMDYN_FIDELITY_KEY)))
    if any(type(value) is not bool for key, value in options.items() if key in PHYSICS_KEYS):
        raise ValueError("physics options must be boolean true/false")
    selection = options.get(UA_PARAMETER_KEY, "official")
    if not isinstance(selection, str) or selection not in UA_PARAMETER_SETS:
        raise ValueError("physics.dynamic_stall_parameters must be official or polar_consistent")
    result = {key: options.get(key, False) for key in PHYSICS_KEYS}
    if selection != "official":
        if not result['dynamic_stall']:
            raise ValueError("polar_consistent requires dynamic_stall=True")
        result[UA_PARAMETER_KEY] = selection
    fidelity = options.get(BEAMDYN_FIDELITY_KEY, "fast")
    if not isinstance(fidelity, str) or fidelity not in BEAMDYN_FIDELITIES:
        raise ValueError("physics.blade_torsion_fidelity must be reference, fast or compact24")
    if fidelity != "fast":
        if not result['blade_torsion']:
            raise ValueError(f"{fidelity} fidelity requires blade_torsion=True")
        result[BEAMDYN_FIDELITY_KEY] = fidelity
    return result


def _reference(parent, value, root):
    path = (parent / str(value).strip('"')).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Physics input must belong to the generated case: {path}")
    return path


def _polar_consistent_airfoils(ad, ad_path, root, cache, staged, apply):
    """Stage a verified derived bundle without adding files to default cases."""
    from .simul_utils import FASTInputFile
    manifest_raw = (UA_BUNDLE / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest.get('schema') != 'polar-consistent-ua.v1':
        raise ValueError("Unsupported polar-consistent UA manifest")
    names = []
    for value in ad['AFNames']:
        current = _reference(ad_path.parent, value, root)
        original_name = current.name.replace('_polar_consistent.dat', '.dat')
        entry = manifest['files'].get(original_name)
        if entry is None:
            raise ValueError(f"Unsupported polar-consistent airfoil: {current.name}")
        original = current.with_name(original_name)
        if hashlib.sha256(original.read_bytes()).hexdigest() != entry['input_sha256']:
            raise ValueError(f"Official polar input hash mismatch: {original.name}")
        source = UA_BUNDLE / original_name
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != entry['output_sha256']:
            raise ValueError(f"Derived UA bundle hash mismatch: {source.name}")
        target = current.with_name(original.stem + '_polar_consistent.dat')
        if target.is_file():
            if hashlib.sha256(target.read_bytes()).hexdigest() != entry['output_sha256']:
                raise ValueError(f"Derived case airfoil hash mismatch: {target.name}")
        elif apply:
            staged[target] = content
            cache[target] = FASTInputFile(str(source))
        else:
            raise ValueError(f"Missing polar-consistent case airfoil: {target.name}")
        names.append('"' + str(target.relative_to(ad_path.parent)) + '"')
    return names, hashlib.sha256(manifest_raw).hexdigest()


def _ua_inputs(ad, ad_path, root, read, names=None):
    if int(ad['UAMod']) != 3 or ad['FLookup'] is not True:
        raise ValueError("dynamic_stall requires template UAMod=3 and FLookup=True")
    if ad['CavitCheck'] is not False:
        raise ValueError("dynamic_stall requires CavitCheck=False")
    files = list(ad['AFNames'] if names is None else names)
    if len(files) != int(ad['NumAFfiles']) or not files:
        raise ValueError("AeroDyn AFNames must match NumAFfiles")
    result = []
    for name in files:
        path = _reference(ad_path.parent, name, root)
        af = read(path)
        # This option supports the single-table NREL 5MW template.
        if int(af['NumTabs']) != 1 or af['InclUAdata'] is not True:
            raise ValueError(f"{path.name}: one table with InclUAdata=True is required")
        for key in UA_FIELDS:
            try:
                value = af[key]
                default = str(value).strip('"').lower() == 'default'
                valid = (key in UA_DEFAULTS if default else
                         type(value) is not bool and math.isfinite(float(value)))
            except (KeyError, TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(f"{path.name}: missing or invalid UA parameter {key}; coefficients are not synthesized")
        table = np.asarray(af['AFCoeff'], dtype=float)
        if (table.ndim != 2 or table.shape[0] != int(af['NumAlf']) or
                table.shape[1] < 4 or not np.isfinite(table).all() or
                not np.all(np.diff(table[:, 0]) > 0)):
            raise ValueError(f"{path.name}: invalid airfoil coefficient table")
        zero_lift = float(af['C_nalpha']) == 0
        if zero_lift and not np.all(table[:, 1] == 0):
            raise ValueError(f"{path.name}: zero C_nalpha requires a nonlifting section")
        result.append(dict(file=str(path.relative_to(root)), ua_parameters_present=True,
                           nonlifting_section=zero_lift))
    return result


def _tower_nodes(ad, ed):
    table = np.asarray(ad['TowProp'], dtype=float)
    if (table.ndim != 2 or table.shape[0] != int(ad['NumTwrNds']) or
            table.shape[0] < 2 or table.shape[1] < 3 or not np.isfinite(table).all() or
            not np.all(np.diff(table[:, 0]) > 0) or not np.all(table[:, 1] > 0) or
            not np.all(table[:, 2] > 0) or table[0, 0] > float(ed['TowerBsHt']) or
            table[-1, 0] < float(ed['TowerHt'])):
        raise ValueError("Invalid AeroDyn tower nodes: require increasing elevations, positive diameter/Cd and full tower coverage")
    return dict(count=len(table), elevation_m=[float(table[0, 0]), float(table[-1, 0])])


def _beamdyn_inputs(primary, primary_path, ed, farm, root, read, cache, apply, fidelity):
    """Support the verified straight NREL 5MW model, including its reference twist."""
    from .simul_utils import FASTInputFile
    profile = _COMPACT_PROFILE if fidelity == 'compact24' else _BEAMDYN_PROFILES['profiles'][fidelity]
    dt = profile["DT"]
    template = Path(__file__).parent / "simulators/fastfarm/inputs/template/5MW_Baseline"
    if hashlib.sha256((template / BEAMDYN_FILES[0]).read_bytes()).hexdigest() != '59935bb4b29a8789dad8fb5f1284af98ca14570a19b4c86b20b326ebb6ca847d':
        raise ValueError("BeamDyn reference geometry differs from the verified input")
    target = root / '5MW_Baseline'
    staged = {}
    for name in BEAMDYN_FILES:
        path = target / name
        if not path.is_file():
            if not apply:
                raise ValueError(f"Missing BeamDyn input: {path}")
            staged[path] = (template / name).read_bytes()
            cache[path] = FASTInputFile(str(template / name))
    bd_path, blade_path = (target / name for name in BEAMDYN_FILES)
    bd, blade = read(bd_path), read(blade_path)
    raw = staged.get(blade_path)
    if raw is None:
        raw = blade_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BEAMDYN_BLADE_SHA256:
        raise ValueError("blade_torsion requires the verified NREL 5MW BeamDyn sectional properties")
    reference = FASTInputFile(str(template / BEAMDYN_FILES[0]))
    for key in reference.keys():
        if key not in ('-', 'OutFmt', 'NNodeOuts', 'OutNd', 'OutList') and not np.array_equal(bd[key], reference[key]):
            raise ValueError(f"Unsupported BeamDyn geometry/integration setting: {key}")
    if (float(ed['TipRad']) != 63. or float(ed['HubRad']) != 1.5 or int(ed['NumBl']) != 3):
        raise ValueError("blade_torsion requires the NREL 5MW three-blade 61.5 m geometry")
    for interval in (float(farm['DT_High']), float(farm['DT_Low'])):
        if not math.isclose(interval / dt, round(interval / dt), abs_tol=1e-6):
            raise ValueError(f"BeamDyn DT={dt:g} s must divide both FAST.Farm coupling intervals")
    # Six property stations on the trapezoidal output mesh include root and tip.
    spans = np.asarray(blade['BeamProperties']['span'])[np.asarray(BEAMDYN_NODES) - 1]
    nodes = list(BEAMDYN_NODES)
    blade_name = BEAMDYN_FILES[1]
    if fidelity == 'compact24':
        keep = profile['reference_stations']
        nodes = [keep.index(gauge) + 1 for gauge in BEAMDYN_NODES]
        blade_name = 'NRELOffshrBsline5MW_BeamDyn_Blade24.dat'
        section_path = target / blade_name
        if section_path.exists():
            section_bytes = section_path.read_bytes()
        elif apply:
            subset = FASTInputFile(str(template / BEAMDYN_FILES[1]))
            subset['BeamProperties'] = {key: data[np.asarray(keep)-1] for key, data in subset['BeamProperties'].items()}
            subset['station_total'] = len(keep)
            section_bytes = subset.toString().encode('utf-8')
            staged[section_path] = section_bytes
            cache[section_path] = subset
        else:
            raise ValueError('Missing compact24 BeamDyn material table')
        if hashlib.sha256(section_bytes).hexdigest() != profile['section_sha256']:
            raise ValueError('Unexpected compact24 sectional stiffness or mass')
        if section_path.exists():
            read(section_path)
        bd_path = target / 'NRELOffshrBsline5MW_BeamDyn24.dat'
        if bd_path.exists():
            bd = read(bd_path)
            for key in reference.keys():
                if key not in ('-', 'OutFmt', 'NNodeOuts', 'OutNd', 'OutList', 'BldFile') and not np.array_equal(bd[key], reference[key]):
                    raise ValueError(f'Unsupported compact24 integration setting: {key}')
        elif apply:
            staged[bd_path] = (template / BEAMDYN_FILES[0]).read_bytes()
            bd = FASTInputFile(str(template / BEAMDYN_FILES[0]))
            cache[bd_path] = bd
        else:
            raise ValueError('Missing compact24 BeamDyn geometry')
    checks = dict(nodes=nodes, span_fraction=spans.tolist(),
                  radius_from_root_m=(spans * 61.5).tolist(), dt_seconds=dt, fidelity=fidelity,
                  profile_definition_sha256=_COMPACT_PROFILE_SHA256 if fidelity == 'compact24' else BEAMDYN_PROFILE_SHA256,
                  model='OpenFAST/r-test v3.5.3 NREL 5MW straight blade')
    changes = {primary_path: dict(CompElast=2, DT=dt,
                                 **{f'BDBldFile({b})': f'"../5MW_Baseline/{bd_path.name}"' for b in (1, 2, 3)}),
               bd_path: dict(NNodeOuts=len(nodes), OutNd=nodes,
                             OutFmt='"ES17.9E3"')}
    if fidelity == 'compact24':
        changes[bd_path]['BldFile'] = f'"{blade_name}"'
    outputs = [f'N{g}RD{axis}r' for g in range(1, len(BEAMDYN_NODES) + 1) for axis in 'xyz']
    existing = {word.strip('"').upper() for line in bd['OutList'] for word in line.replace(',', ' ').split()}
    changes[bd_path]['OutList'] = list(bd['OutList']) + [name for name in outputs if name.upper() not in existing]
    return changes, staged, checks

def configure_physics(farm_path, options=None, *, substructure=None, apply=False):
    """Validate before writes; report actual parameters and hashes of referenced inputs.

    False options preserve template bytes. Enabled options patch generated inputs
    only. Inspecting never writes, including when every option is false.
    """
    from .simul_utils import FASTInputFile
    options = normalize_physics(options)
    from .fastfarm_substructure import normalize_substructure, validate_combination, plan_turbine
    substructure = normalize_substructure(substructure)
    validate_combination(substructure, options)
    farm_path = Path(farm_path).resolve()
    root = farm_path.parent.parent
    cache = {}

    def read(path):
        if path not in cache:
            cache[path] = FASTInputFile(str(path))
        return cache[path]

    farm = read(farm_path)
    pending = {}
    turbines = []
    staged = {}
    offshore_paths = set()
    if substructure is not None:
        from .fastfarm_direction import direction_state
        direction = direction_state(farm_path, farm)['transform']
        validate_combination(substructure, options, direction=direction['direction_deg'])
        if not np.allclose(direction['translation_m'], 0., rtol=0., atol=1.e-8):
            raise ValueError('OC3 wave phases require a fixed site origin when rotating the farm')
        if apply:
            pending[farm_path] = dict(Mod_WaveField=2)
        elif int(farm['Mod_WaveField']) != 2:
            raise ValueError("OC3 requires Mod_WaveField=2")
    for index, row in enumerate(farm['WindTurbines'], 1):
        primary_path = _reference(farm_path.parent, row[3], root)
        primary = read(primary_path)
        if substructure is None and (int(primary["CompHydro"]) or int(primary["CompSub"])):
            raise ValueError("An offshore case requires its explicit substructure configuration")
        changes, checks = {}, {}
        if substructure is not None:
            ed_path, ad_path, changes, marine_staged, checks['substructure'], paths = plan_turbine(
                index, primary, primary_path, farm, root, substructure, options, read, cache, apply,
                direction['rotation_deg'])
            staged.update(marine_staged)
            offshore_paths.update(paths)
        else:
            ed_path = _reference(primary_path.parent, primary['EDFile'], root)
            ad_path = _reference(primary_path.parent, primary['AeroFile'], root)
        ed, ad = read(ed_path), read(ad_path)
        if any(options.values()) and (int(primary['CompElast']) not in ((1, 2) if options['blade_torsion'] else (1,)) or int(primary['CompAero']) != 2):
            raise ValueError("Opt-in physics requires supported ElastoDyn/BeamDyn and AeroDyn v15 (CompAero=2)")
        if options['dynamic_stall']:
            selected_names = None
            if options.get(UA_PARAMETER_KEY) == 'polar_consistent':
                selected_names, bundle_hash = _polar_consistent_airfoils(
                    ad, ad_path, root, cache, staged, apply)
                changes.setdefault(ad_path, {})['AFNames'] = selected_names
                checks['ua_parameter_set'] = dict(name='polar_consistent', manifest_sha256=bundle_hash)
            elif any('_polar_consistent.dat' in str(name) for name in ad['AFNames']):
                raise ValueError("Derived airfoils require explicit polar_consistent physics identity")
            checks['airfoils'] = _ua_inputs(ad, ad_path, root, read, selected_names)
        if options['tower_shadow']:
            checks['tower_nodes'] = _tower_nodes(ad, ed)
        if options['tower_flex']:
            tower = read(_reference(ed_path.parent, ed['TwrFile'], root))
            for axis in ('FA', 'SS'):
                for mode in (1, 2):
                    coefficients = [float(tower[f'Tw{axis}M{mode}Sh({power})']) for power in range(2, 7)]
                    if not all(map(math.isfinite, coefficients)) or not any(coefficients):
                        raise ValueError("Tower bending requires finite, nonzero mode shapes")
        if options['blade_torsion']:
            bd_changes, bd_staged, checks['beamdyn'] = _beamdyn_inputs(
                primary, primary_path, ed, farm, root, read, cache, apply,
                options.get(BEAMDYN_FIDELITY_KEY, "fast"))
            for path, fields in bd_changes.items():
                changes.setdefault(path, {}).update(fields)
            staged.update(bd_staged)
        if options['tower_flex']:
            changes[ed_path] = {key: True for key in TOWER_DOFS}
        if options['dynamic_stall'] or options['tower_shadow']:
            changes.setdefault(ad_path, {})
            if options['dynamic_stall']:
                changes[ad_path]['AFAeroMod'] = 2
            if options['tower_shadow']:
                changes[ad_path].update(TwrPotent=1, TwrShadow=1)
        for path, updates in changes.items():
            if apply:
                pending.setdefault(path, {}).update(updates)
            elif any(not np.array_equal(read(path)[key], value) for key, value in updates.items()):
                raise ValueError(f"Requested physics does not match generated input: {path.name}")
        turbines.append(dict(primary=str(primary_path.relative_to(root)), checks=checks,
                             elastodyn=ed, aerodyn=ad, primary_input=primary))
    for path, content in staged.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    for path, updates in pending.items():
        data = read(path)
        if any(not np.array_equal(data[key], value) for key, value in updates.items()):
            for key, value in updates.items():
                data[key] = value
            if substructure is not None and path.name.endswith('_HydroDyn.dat'):
                from .fastfarm_substructure import write_wave_fields
                write_wave_fields(path, updates)
            else:
                data.write(str(path))
    for turbine in turbines:
        ed, ad = turbine.pop('elastodyn'), turbine.pop('aerodyn')
        primary = turbine.pop('primary_input')
        turbine['actual'] = {**{key: bool(ed[key]) for key in TOWER_DOFS},
                             **{key: int(ad[key]) for key in ('AFAeroMod', 'UAMod', 'TwrPotent', 'TwrShadow')},
                             'TwrAero': bool(ad['TwrAero'])}
        if substructure is not None:
            from .fastfarm_substructure import PLATFORM_DOFS
            turbine['actual'].update({key: bool(ed[key]) for key in PLATFORM_DOFS})
            turbine['actual'].update({key: primary[key] for key in ('CompHydro', 'CompSub', 'CompMooring', 'WtrDpth', 'WtrDens', 'DT')})
            turbine['actual'].update(TowerBsHt=float(ed['TowerBsHt']), PtfmRefzt=float(ed['PtfmRefzt']))
        if options['blade_torsion']:
            turbine['actual'].update(CompElast=int(primary['CompElast']), DT=float(primary['DT']))
    inputs = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(set(cache) | offshore_paths)}
    record = dict(schema='fastfarm-physics.v1', requested=options, turbines=turbines, inputs_sha256=inputs)
    if substructure is not None:
        record['substructure'] = dict(requested=substructure, Mod_WaveField=int(farm['Mod_WaveField']),
                                      hydrodynamics='configured', controller='project DISCON',
                                      wave_field='phase_adjusted_shared_realization')
    record['identity'] = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    return record


def write_physics_record(farm_path, record):
    """Persist opt-in case identity without timestamps or absolute paths."""
    target = Path(farm_path).with_suffix('.physics.json')
    temporary = target.with_suffix('.json.tmp')
    try:
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
