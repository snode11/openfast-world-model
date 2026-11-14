"""Opt-in physics for owned NREL 5MW FAST.Farm cases."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PHYSICS_KEYS = ("tower_flex", "dynamic_stall", "tower_shadow", "blade_torsion")
BEAMDYN_FILES = ("NRELOffshrBsline5MW_BeamDyn.dat", "NRELOffshrBsline5MW_BeamDyn_Blade.dat")
BEAMDYN_NODES = (1, 10, 19, 28, 37, 49)
BEAMDYN_DT = 0.00125  # Below the official 0.0015 s and divides the 0.1 s farm high step.
BEAMDYN_BLADE_SHA256 = "b6031e7e0ebc1b31d905454f0c1aa1af8edd01e2f7882c60047a19bdbdb44138"
TOWER_DOFS = ("TwFADOF1", "TwFADOF2", "TwSSDOF1", "TwSSDOF2")
UA_FIELDS = (
    "alpha0 alpha1 alpha2 eta_e C_nalpha T_f0 T_V0 T_p T_VL b1 b2 b5 "
    "A1 A2 A5 S1 S2 S3 S4 Cn1 Cn2 St_sh Cd0 Cm0 k0 k1 k2 k3 k1_hat "
    "x_cp_bar UACutout filtCutOff"
).split()
UA_DEFAULTS = set("eta_e T_f0 T_V0 T_p T_VL b1 b2 b5 A1 A2 A5 St_sh x_cp_bar UACutout filtCutOff".split())


def normalize_physics(options=None):
    if options is None:
        options = {}
    if not isinstance(options, dict) or set(options) - set(PHYSICS_KEYS):
        raise ValueError("physics must contain only " + ", ".join(PHYSICS_KEYS))
    if any(type(value) is not bool for value in options.values()):
        raise ValueError("physics options must be boolean true/false")
    return {key: options.get(key, False) for key in PHYSICS_KEYS}


def _reference(parent, value, root):
    path = (parent / str(value).strip('"')).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Physics input must belong to the generated case: {path}")
    return path


def _ua_inputs(ad, ad_path, root, read):
    if int(ad['UAMod']) != 3 or ad['FLookup'] is not True:
        raise ValueError("dynamic_stall requires template UAMod=3 and FLookup=True")
    if ad['CavitCheck'] is not False:
        raise ValueError("dynamic_stall requires CavitCheck=False")
    files = list(ad['AFNames'])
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


def _beamdyn_inputs(primary, primary_path, ed, farm, root, read, cache, apply):
    """Support the verified straight NREL 5MW model, including its reference twist."""
    from .simul_utils import FASTInputFile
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
        if not math.isclose(interval / BEAMDYN_DT, round(interval / BEAMDYN_DT), abs_tol=1e-6):
            raise ValueError("BeamDyn DT=0.00125 s must divide both FAST.Farm coupling intervals")
    # Six property stations on the trapezoidal output mesh include root and tip.
    spans = np.asarray(blade['BeamProperties']['span'])[np.asarray(BEAMDYN_NODES) - 1]
    checks = dict(nodes=list(BEAMDYN_NODES), span_fraction=spans.tolist(),
                  radius_from_root_m=(spans * 61.5).tolist(), dt_seconds=BEAMDYN_DT,
                  model='OpenFAST/r-test v3.5.3 NREL 5MW straight blade')
    changes = {primary_path: dict(CompElast=2, DT=BEAMDYN_DT,
                                 **{f'BDBldFile({b})': f'"../5MW_Baseline/{BEAMDYN_FILES[0]}"' for b in (1, 2, 3)}),
               bd_path: dict(NNodeOuts=len(BEAMDYN_NODES), OutNd=list(BEAMDYN_NODES),
                             OutFmt='"ES17.9E3"')}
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
        validate_combination(substructure, options, direction=direction_state(farm_path, farm)['transform']['direction_deg'])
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
                index, primary, primary_path, farm, root, substructure, options, read, cache, apply)
            staged.update(marine_staged)
            offshore_paths.update(paths)
        else:
            ed_path = _reference(primary_path.parent, primary['EDFile'], root)
            ad_path = _reference(primary_path.parent, primary['AeroFile'], root)
        ed, ad = read(ed_path), read(ad_path)
        if any(options.values()) and (int(primary['CompElast']) not in ((1, 2) if options['blade_torsion'] else (1,)) or int(primary['CompAero']) != 2):
            raise ValueError("Opt-in physics requires supported ElastoDyn/BeamDyn and AeroDyn v15 (CompAero=2)")
        if options['dynamic_stall']:
            checks['airfoils'] = _ua_inputs(ad, ad_path, root, read)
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
                primary, primary_path, ed, farm, root, read, cache, apply)
            changes.update(bd_changes)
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
