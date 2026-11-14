"""Opt-in physics for owned NREL 5MW FAST.Farm cases."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PHYSICS_KEYS = ("tower_flex", "dynamic_stall", "tower_shadow")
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


def configure_physics(farm_path, options=None, *, apply=False):
    """Validate before writes; report actual parameters and hashes of referenced inputs.

    False options preserve template bytes. Enabled options patch generated inputs
    only. Inspecting never writes, including when every option is false.
    """
    from .simul_utils import FASTInputFile
    options = normalize_physics(options)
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
    for row in farm['WindTurbines']:
        primary_path = _reference(farm_path.parent, row[3], root)
        primary = read(primary_path)
        ed_path = _reference(primary_path.parent, primary['EDFile'], root)
        ad_path = _reference(primary_path.parent, primary['AeroFile'], root)
        ed, ad = read(ed_path), read(ad_path)
        if any(options.values()) and (int(primary['CompElast']) != 1 or int(primary['CompAero']) != 2):
            raise ValueError("Opt-in physics requires ElastoDyn (CompElast=1) and AeroDyn v15 (CompAero=2)")
        checks = {}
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
        changes = {}
        if options['tower_flex']:
            changes[ed_path] = {key: True for key in TOWER_DOFS}
        if options['dynamic_stall'] or options['tower_shadow']:
            changes[ad_path] = {}
            if options['dynamic_stall']:
                changes[ad_path]['AFAeroMod'] = 2
            if options['tower_shadow']:
                changes[ad_path].update(TwrPotent=1, TwrShadow=1)
        for path, updates in changes.items():
            if apply:
                pending.setdefault(path, {}).update(updates)
            elif any(read(path)[key] != value for key, value in updates.items()):
                raise ValueError(f"Requested physics does not match generated input: {path.name}")
        turbines.append(dict(primary=str(primary_path.relative_to(root)), checks=checks,
                             elastodyn=ed, aerodyn=ad))
    for path, updates in pending.items():
        data = read(path)
        if any(data[key] != value for key, value in updates.items()):
            for key, value in updates.items():
                data[key] = value
            data.write(str(path))
    for turbine in turbines:
        ed, ad = turbine.pop('elastodyn'), turbine.pop('aerodyn')
        turbine['actual'] = {**{key: bool(ed[key]) for key in TOWER_DOFS},
                             **{key: int(ad[key]) for key in ('AFAeroMod', 'UAMod', 'TwrPotent', 'TwrShadow')},
                             'TwrAero': bool(ad['TwrAero'])}
    inputs = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(cache)}
    record = dict(schema='fastfarm-physics.v1', requested=options, turbines=turbines, inputs_sha256=inputs)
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
