"""OC3 fixed-bottom inputs and wave settings for generated FAST.Farm cases."""
import hashlib
import json
import math
import re
from pathlib import Path

MODEL = 'oc3_monopile'
TEMPLATE = Path(__file__).parent / 'simulators/fastfarm/inputs/oc3_monopile'
REFERENCE_CASE = '5MW_OC3Mnpl_DLL_WTurb_WavesIrr'
PREFIX = 'NRELOffshrBsline5MW_OC3Monopile_'
PLATFORM_DOFS = ('PtfmSgDOF', 'PtfmSwDOF', 'PtfmHvDOF', 'PtfmRDOF', 'PtfmPDOF', 'PtfmYDOF')
PLATFORM_OUTPUTS = ('PtfmSurge', 'PtfmSway', 'PtfmHeave', 'PtfmRoll', 'PtfmPitch', 'PtfmYaw')


def normalize_substructure(value):
    """None means onshore; enabled configurations explicitly specify the sea state."""
    if value is None:
        return None
    required = {'model', 'hs_m', 'tp_s', 'direction_deg', 'seed'}
    if not isinstance(value, dict) or set(value) - (required | {'water_depth_m'}) or required - set(value):
        raise ValueError('substructure requires model, hs_m, tp_s, direction_deg, seed; water_depth_m is optional')
    if value['model'] != MODEL:
        raise ValueError('substructure.model must be oc3_monopile')
    result = dict(value)
    for key, lo, hi in (('hs_m', 0., 6.), ('tp_s', 4., 20.), ('direction_deg', -180., 180.),
                        ('water_depth_m', 20., 20.)):
        number = value.get(key, 20.)
        if type(number) not in (float, int) or not lo <= number <= hi or not math.isfinite(number):
            raise ValueError(f'substructure.{key} must be finite in [{lo}, {hi}]')
        result[key] = float(number)
    if result['direction_deg'] <= -180.:
        raise ValueError('substructure.direction_deg must be in (-180, 180]')
    if type(value['seed']) is not int or not -(2**31) <= value['seed'] < 2**31:
        raise ValueError('substructure.seed must be a signed 32-bit integer')
    return result


def validate_combination(substructure, physics, *, direction=270.):
    if substructure is None:
        return
    if not physics.get('tower_flex'):
        raise ValueError('OC3 monopile requires physics.tower_flex=true for the reference offshore tower')
    from .fastfarm_direction import normalize_direction
    normalize_direction(direction)


def solver_wave_direction(site_direction, rotation):
    angle = (site_direction + rotation) % 360.
    return angle - 360. if angle > 180. else angle


def wave_rotation_inputs(farm_path):
    """Read and verify the active fixed-bottom model before an episode rotates its coordinate frame."""
    from .simul_utils import FASTInputFile
    from .fastfarm_physics import configure_physics
    path = Path(farm_path).resolve()
    farm = FASTInputFile(str(path))
    primaries = [path.parent / row[3].strip('"') for row in farm['WindTurbines']]
    primary = FASTInputFile(str(primaries[0]))
    if not int(primary['CompHydro']):
        return None
    record_path = path.with_suffix('.physics.json')
    record = json.loads(record_path.read_text(encoding='utf-8'))
    sea = record['substructure']['requested']
    configure_physics(path, record['requested'], substructure=sea)
    files = []
    for fst_path in primaries:
        data = FASTInputFile(str(fst_path))
        files.append((fst_path.parent / data['HydroFile'].strip('"')).resolve())
    return record['requested'], sea, files


def reference_manifest():
    manifest = json.loads((TEMPLATE / 'provenance.json').read_text(encoding='utf-8'))
    for item in manifest['files']:
        content = (TEMPLATE / item['file']).read_bytes()
        if hashlib.sha256(content).hexdigest() != item['stored_sha256']:
            raise ValueError(f'OC3 reference input digest mismatch: {item["file"]}')
    return manifest


def plan_turbine(index, primary, primary_path, farm, root, config, physics, read, cache, apply, rotation_deg):
    """Stage a complete reference structure; no disk writes until all turbines validate."""
    from .simul_utils import FASTInputFile
    manifest = reference_manifest()
    staged, changes = {}, {}
    paths = {}
    for item in manifest['files']:
        if item.get('role') == 'license':
            continue
        source = TEMPLATE / item['file']
        if item['file'].startswith(REFERENCE_CASE + '/'):
            if source.suffix == '.fst':
                continue
            destination = root / 'OC3' / f'WT{index}' / source.name
        else:
            destination = root / 'OC3' / item['file']
        destination = destination.resolve()
        if not destination.is_relative_to(root):
            raise ValueError("OC3 inputs must belong to the generated case")
        paths[item['file']] = destination
        if not destination.is_file():
            if not apply:
                raise ValueError(f'Missing generated OC3 input: {destination}')
            staged[destination] = source.read_bytes()
            if source.suffix == '.dat':
                cache[destination] = FASTInputFile(str(source))
        elif source.name not in {PREFIX + name + '.dat' for name in ('ElastoDyn', 'AeroDyn15', 'HydroDyn')}:
            if hashlib.sha256(destination.read_bytes()).hexdigest() != item['stored_sha256']:
                raise ValueError(f'Generated OC3 reference input differs: {item["file"]}')
    ed_path, ad_path, hd_path, sd_path = [root / 'OC3' / f'WT{index}' / (PREFIX + name + '.dat')
                                       for name in ('ElastoDyn', 'AeroDyn15', 'HydroDyn', 'SubDyn')]
    ed, hd = read(ed_path), read(hd_path)
    servo_path = (primary_path.parent / primary['ServoFile'].strip('"')).resolve()
    if not servo_path.is_relative_to(root):
        raise ValueError('OC3 ServoDyn input must belong to the generated case')
    servo = read(servo_path)
    dll_path = (servo_path.parent / servo['DLL_FileName'].strip('"')).resolve()
    if not dll_path.is_relative_to(root):
        raise ValueError('OC3 controller must belong to the generated case')
    controller = TEMPLATE.parent.parent / 'servo_dll/DISCON_WT1.dll'
    if hashlib.sha256(dll_path.read_bytes()).digest() != hashlib.sha256(controller.read_bytes()).digest():
        raise ValueError('OC3 requires the project DISCON controller')
    paths['controller'] = dll_path
    ref_primary = FASTInputFile(str(TEMPLATE / REFERENCE_CASE / (REFERENCE_CASE + '.fst')))
    if float(farm['TMax']) > float(hd['WaveTMax']):
        raise ValueError('OC3 simulation exceeds the reference WaveTMax=3630 s; repeated wave records are not supported')
    for key in ('DT_High', 'DT_Low'):
        ratio = float(farm[key]) / float(ref_primary['DT'])
        if not math.isclose(ratio, round(ratio), abs_tol=1e-6):
            raise ValueError('OC3 DT=0.005 s must divide the FAST.Farm coupling intervals')
    if any(ed[key] is not True for key in PLATFORM_DOFS) or float(ed['TowerBsHt']) != 10. or float(ed['PtfmRefzt']) != 10.:
        raise ValueError('OC3 requires the offshore tower, 10 m interface and all six platform DOFs')
    # Marine geometry, constitutive properties and Morison coefficients are immutable.
    for path, kind in ((hd_path, 'HydroDyn'), (sd_path, 'SubDyn')):
        expected = FASTInputFile(str(TEMPLATE / REFERENCE_CASE / (PREFIX + kind + '.dat')))
        mutable = {'WaveHs', 'WaveTp', 'WaveDir', 'WaveSeed(1)'} if kind == 'HydroDyn' else set()
        import numpy as np
        for key in expected.keys():
            if key not in mutable and not np.array_equal(read(path)[key], expected[key]):
                raise ValueError(f'OC3 {kind} reference parameter differs: {key}')
    primary_updates = {key: ref_primary[key] for key in
                       ('CompHydro', 'CompSub', 'CompMooring', 'WtrDens', 'WtrDpth', 'MSL2SWL', 'DT', 'InterpOrder', 'NumCrctn')}
    primary_updates.update({key: '"' + ('../' + path.relative_to(root).as_posix()) + '"'
                            for key, path in (('EDFile', ed_path), ('AeroFile', ad_path),
                                              ('HydroFile', hd_path), ('SubFile', sd_path))})
    changes[primary_path] = primary_updates
    wave_solver_deg = solver_wave_direction(config['direction_deg'], rotation_deg)
    changes[hd_path] = dict(WaveHs=config['hs_m'], WaveTp=config['tp_s'],
                            WaveDir=wave_solver_deg, **{'WaveSeed(1)': config['seed']})
    # The scene physics switches own these aerodynamic choices; marine geometry is from r-test.
    changes[ad_path] = dict(AFAeroMod=2 if physics['dynamic_stall'] else 1,
                            TwrPotent=int(physics['tower_shadow']), TwrShadow=int(physics['tower_shadow']), TwrAero=False)
    checks = dict(model=MODEL, reference_commit=manifest['commit'], water_depth_m=20.,
                  wave_field='phase_adjusted_shared_realization', wave_seed=config['seed'],
                  wave_site_deg=config['direction_deg'], wave_solver_deg=wave_solver_deg,
                  platform_reference_height_m=10., mudline_joint_height_m=-20.0001,
                  reference_inputs_sha256={item['file']: item['stored_sha256'] for item in manifest['files']})
    return ed_path, ad_path, changes, staged, checks, list(paths.values())


def write_wave_fields(path, updates):
    """Preserve all hydrodynamic tables and source bytes outside the requested scalars."""
    content = path.read_bytes().decode('utf-8')
    for key, value in updates.items():
        pattern = r'(?m)^(\s*)\S+([ \t]+' + re.escape(key) + r'(?=[ \t]))'
        content, count = re.subn(pattern, lambda m: m[1] + str(value) + m[2], content)
        if count != 1:
            raise ValueError(f'Expected exactly one HydroDyn field: {key}')
    path.write_bytes(content.encode('utf-8'))
