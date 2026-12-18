"""Scalar and equation comparison for the indexed Minerva test split."""
from decimal import Decimal, ROUND_HALF_UP, localcontext
from functools import lru_cache
import inspect
import re

import sympy as sp
from latex2sympy2_extended import latex2sympy
from latex2sympy2_extended.latex2sympy2 import ConversionConfig

REL_TOL = Decimal('1e-6')

# Expected units of unitless reference strings, read from the problems (or the
# convention used in their reference, e.g. solar masses in 22). A missing entry
# permits a bare scalar but never authorizes discarding a supplied unit.
REFERENCE_UNITS = {
    'cm': [0, 13, 16, 18, 37, 42, 47, 197], 'erg/s': [1, 10, 15, 23],
    'deg': [2, 195], 'm/s^2': [4], 'arcsec': [6, 14, 21, 31, 34],
    'pc': [7, 40], 'angstrom': [9, 20, 52, 152, 154, 161, 234], 'km/s': [11],
    'rad': [17, 44, 50], 'g': [236], 'solar mass': [22], 'um': [24, 225],
    'yr': [26, 43, 57, 59, 145, 229, 233], 'solar luminosity': [46],
    'bit/s': [55], 'kcal/m^2/yr': [56, 58], 'ferrets': [60],
    'rad/s': [75, 120, 130, 133], 's': [84, 128], 'm/s': [121, 135, 158, 163, 171, 183, 194],
    'F': [129], 'Gyr': [140], 'min': [143, 144], 'stars': [136],
    'nm': [146, 147, 188], 'cm^-1': [149, 166], 'amu': [150],
    'm': [151, 153, 156, 174, 178, 179, 184, 191, 192, 198, 200, 208, 218, 267],
    'eV': [157, 159, 181, 189, 212, 221, 227, 232, 241, 266, 271], 'V': [160, 164, 203],
    'Hz': [172, 180, 214], 'g/mol': [168, 176, 196, 211], 'kJ': [175],
    'atoms/m': [182, 238], 'cm^2/s': [186], 'cm^-3': [187, 206, 222, 240],
    'g/cm^3': [190], 'pm': [201], 'Celsius': [199, 202, 205, 209, 213, 217, 226, 230],
    'day': [204], 'kJ/mol': [210, 219], 'atoms/m^2': [215], 'cm^3/mol': [216],
    'kg': [220], 'm^-1': [223], 'mL': [224], 'mol': [228], 'J/mol': [235],
    'M': [239], '%': [231, 242], 'bushels': [246], 'dollar/bushel': [253],
    'cent': [257], 'dollar/can': [258], 'photons': [263], 'J': [264], 'kg*m/s': [265],
}
REFERENCE_UNIT = {i: u for u, ids in REFERENCE_UNITS.items() for i in ids}

# Unit pairs are (dimension, scale), on shared bases within each dimension.
# Count labels are collapsed only where the question specifies that count.
UNIT_GROUPS = {
    'length': {'m':'1','km':'1e3','cm':'1e-2','mm':'1e-3','um':'1e-6','nm':'1e-9','pm':'1e-12',
               'angstrom':'1e-10','pc':'3.0856775814913673e16','kpc':'3.0856775814913673e19',
               'Mpc':'3.0856775814913673e22'},
    'speed': {'m/s':'1','km/s':'1e3','cm/s':'1e-2'},
    'acceleration': {'m/s^2':'1','cm/s^2':'1e-2'},
    'angle': {'arcsec':'1','arcmin':'60','deg':'3600','rad':'206264.8062470963551564733573'},
    'volume': {'m^3':'1','L':'1e-3','cm^3':'1e-6','mL':'1e-6','bushels':'0.03523907016688'},
    'energy': {'J':'1','kJ':'1e3','erg':'1e-7','eV':'1.602176634e-19','keV':'1.602176634e-16'},
    'power': {'W':'1','kW':'1e3','erg/s':'1e-7','solar luminosity':'3.828e26'},
    'mass': {'g':'1','kg':'1e3','mg':'1e-3','amu':'1.6605390666e-24','solar mass':'1.98847e33'},
    'frequency': {'Hz':'1','kHz':'1e3','MHz':'1e6','GHz':'1e9','s^-1':'1','1/s':'1'},
    'angular frequency': {'rad/s':'1'},
    'inverse length': {'m^-1':'1','cm^-1':'100','1/m':'1','1/cm':'100'},
    'time': {'s':'1','ms':'1e-3','min':'60','h':'3600','day':'86400','yr':'31557600',
             'Myr':'31557600e6','Gyr':'31557600e9'},
    'volume density': {'cm^-3':'1e6','1/cm^3':'1e6','m^-3':'1','1/m^3':'1',
                       'atoms/cm^3':'1e6','atoms/m^3':'1','pairs/cm^3':'1e6','vacancies/cm^3':'1e6'},
    'linear density': {'atoms/m':'1','atoms/cm':'100'},
    'areal density': {'atoms/m^2':'1','atoms/cm^2':'1e4'},
    'mass density': {'g/cm^3':'1e3','kg/m^3':'1'},
    'diffusivity': {'m^2/s':'1','cm^2/s':'1e-4'},
    'molarity': {'M':'1','mol/L':'1','mol/m^3':'1e-3','mM':'1e-3'},
    'molar mass': {'g/mol':'1','kg/mol':'1e3'},
    'molar energy': {'J/mol':'1','kJ/mol':'1e3'},
    'molar volume': {'cm^3/mol':'1','m^3/mol':'1e6','L/mol':'1e3'},
    'momentum': {'kg*m/s':'1','g*cm/s':'1e-5','N*s':'1','J*s/m':'1'},
    'voltage': {'V':'1','mV':'1e-3','kV':'1e3'}, 'capacitance': {'F':'1','uF':'1e-6','nF':'1e-9','pF':'1e-12'},
    'percent': {'%':'1'}, 'currency': {'dollar':'1','cent':'1e-2'},
}
UNITS = {u: (dim, Decimal(scale)) for dim, group in UNIT_GROUPS.items() for u, scale in group.items()}
for u in REFERENCE_UNITS:
    UNITS.setdefault(u, (u, Decimal(1)))
ALIASES = {
    'ergs':'erg', 'watts':'W', 'joules':'J', 'kilojoules':'kJ', 'meters':'m', 'metres':'m',
    'angstroms':'angstrom','ångström':'angstrom','ångströms':'angstrom','Å':'angstrom',
    'arcseconds':'arcsec','arcsecond':'arcsec','arc seconds':'arcsec','arc second':'arcsec',
    '″':'arcsec','"':'arcsec','degrees':'deg','degree':'deg','°':'deg','rad/s':'rad/s',
    'radians':'rad','radian':'rad','micron':'um','microns':'um','seconds':'s','sec':'s','second':'s',
    'years':'yr','year':'yr','yrs':'yr','minutes':'min','minute':'min','mins':'min',
    'hours':'h','hr':'h','hrs':'h','days':'day','volts':'V','volt':'V','moles':'mol','mole':'mol',
    'grams':'g','parsecs':'pc','bits':'bit','cent(s)':'cent','cents':'cent','dollars':'dollar',
    'percent':'%','kgm/s':'kg*m/s','kgms^-1':'kg*m/s','kgs^-1m':'kg*m/s',
    'degC':'Celsius','°C':'Celsius','M_sun':'solar mass','L_sun':'solar luminosity',
    'M_\\odot':'solar mass','L_\\odot':'solar luminosity', 'M_⊙':'solar mass','L_⊙':'solar luminosity',
}
SUPERSCRIPT = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺', '0123456789-+')
NUM = r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)'
# Whole decimal or explicit signed power of ten.
# The suffix must independently parse as an approved unit.
NUMBER = re.compile(rf'(?P<coef>{NUM})(?:\s*[eE]\s*(?P<e>[+-]?\d{{1,3}})|\s*(?:\\times|\\cdot|[×·⋅*x])\s*10\s*(?:\^\s*(?:\{{\s*(?P<p>[+-]?\d{{1,3}})\s*\}}|(?P<q>[+-]?\d{{1,3}}))|\*\*\s*(?P<r>[+-]?\d{{1,3}})))?\s*(?P<unit>.*)', re.S)
SPACING = re.compile(r'\\(?:[,!;: ]|quad\b|qquad\b)')


def clean(s):
    s = s.strip().replace('−', '-').replace('{,}', ',').replace('$', '')
    s = re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+', lambda m: '^{' + m[0].translate(SUPERSCRIPT) + '}', s)
    s = SPACING.sub(' ', s).replace('~', ' ')
    return re.sub(r'\\(?:left|right)(?![A-Za-z])', '', s).strip()


@lru_cache(maxsize=32768)
def unit(s):
    s = re.sub(r'\\(?:text|mathrm|textrm|operatorname|mbox)\s*\{([^{}]*)\}', r' \1 ', s)
    s = re.sub(r'\\(?:mu|micro)\s*', 'u', s).replace('µ', 'u').replace('μ', 'u')
    s = re.sub(r'\\(?:AA|angstrom)\b', 'angstrom', s).replace(r'\%', '%')
    s = re.sub(r'\^\s*\{?\s*\\circ\s*\}?', '°', s)
    s = re.sub(r'\^\s*\{?\s*\\prime\s*\\prime\s*\}?', '″', s)
    s = s.replace('{', '').replace('}', '').strip().rstrip('.').strip()
    s = re.sub(r'\\(?:cdot|times)\s*|[·⋅]', '*', s).lstrip('* ')
    s = re.sub(r'\s*/\s*', '/', s)
    s = re.sub(r'\s*\^\s*', '^', s)
    s = re.sub(r' +', ' ', s)
    s = ALIASES.get(s, s)
    if s not in UNITS:
        s = ''.join(ALIASES.get(t, t) for t in re.split(r'([/* ]+)', s))
        s = s.replace(' ', '').replace('*', '')
        s = ALIASES.get(s, s)
        # Common products of inverse powers, e.g. erg s^-1, cm s^-1.
        s = re.sub(r'^([A-Za-z]+)(s|min|yr)\^-1$', r'\1/\2', s)
        s = re.sub(r'^([A-Za-z]+\^\d)(s|yr)\^-1$', r'\1/\2', s)
        s = re.sub(r'^(\w+)(m|cm)\^(\d)(yr|s)\^-1$', r'\1/\2^\3/\4', s)
    if s.startswith('(') and s.endswith(')'):
        return unit(s[1:-1])
    return s if s in UNITS or not s else None


# Assignment prefixes can label a measured quantity; arbitrary equations
# (e.g. 2x = 3) and chained equalities cannot become scalar predictions.
LABEL = re.compile(r'(?:[A-Za-z]|\\[A-Za-z]+|[Δλπωθτν])(?:_\s*(?:[A-Za-z0-9]|\{[A-Za-z0-9_ \\{}]+\}))?')


@lru_cache(maxsize=32768)
def scalar(s):
    s = clean(s)
    if '=' in s:
        lhs, _, s = s.partition('=')
        if not LABEL.fullmatch(lhs.strip()):
            return None
        s = s.strip()
    if len(s) > 300:
        return None
    m = NUMBER.fullmatch(s)
    if not m:
        return None
    u = unit(m['unit'])
    if u is None:
        return None
    coef = m['coef'].replace(',', '')
    mantissa = Decimal(coef)
    exponent = next((m[k] for k in 'epqr' if m[k] is not None), '0')
    n = Decimal(coef + 'e' + exponent.replace(' ', ''))
    sig = len(mantissa.as_tuple().digits)
    # Unitless integers encode all displayed digits. Treat the exponent in 3e8
    # as explicit precision, and keep trailing fractional zeros in 24.310.
    return n, sig, u


def compare_scalar(idx, gold, pred):
    g, digits, gu = gold
    p, _, pu = pred
    gu = gu or REFERENCE_UNIT.get(idx, '')
    pu = pu or gu
    with localcontext() as ctx:
        ctx.prec = 80
        if pu != gu:
            if not gu or UNITS[gu][0] != UNITS[pu][0]:
                return False
            p = p * UNITS[pu][1] / UNITS[gu][1]
        if g == p:
            return True
        if g != 0 and p != 0 and abs(p - g) <= REL_TOL * max(abs(g), abs(p)):
            return True
        if g != 0 and p != 0:
            sig = max(digits, 2)
            def rounded(n):
                return n.quantize(Decimal(1).scaleb(n.adjusted() - sig + 1), rounding=ROUND_HALF_UP)
            if rounded(g) == rounded(p):
                return True
    return False


_CONFIG_KWARGS = {'interpret_as_mixed_fractions': False}
if 'lowercase_symbols' in inspect.signature(ConversionConfig).parameters:
    _CONFIG_KWARGS['lowercase_symbols'] = False
CONFIG = ConversionConfig(**_CONFIG_KWARGS)
VAR = r'(?:[A-Za-z]|\\[A-Za-z]+)(?:_\{[A-Za-z0-9]+\}|_[A-Za-z0-9])?'
DERIV = re.compile(r'\\(?:dfrac|tfrac|frac)\{\s*d\s*(?:\^\s*\{?(2)\}?)?\s*(' + VAR + r')\s*(?:\(t\))?\s*\}\{\s*d\s*t\s*(?:\^\s*\{?(2)\}?)?\s*\}(?:\s*\(t\))?')
DOT = re.compile(r'\\(d?dot)\s*\{(' + VAR + r')\}(?:\s*\(t\))?')
PRIME = re.compile(r'(' + VAR + r')\s*(?:\^\s*\{?\s*(\\prime(?:\s*\\prime)?)\s*\}?|(\'{1,2}))(?:\s*\(t\))?')
NONZERO_PARAMS = {89: ('V',), 119: ('m',), 125: ('I',), 131: ('L', 'C'), 132: ('l', 'm')}
TIME_VARS = {27: ('M',), 62: ('x', 'y'), 64: ('x',), 89: ('x',), 119: ('v', 'f'),
             125: (r'\omega', 'T'), 131: ('v_i', 'v_o'), 132: (r'\theta', 'f')}


def eq_side(idx, s):
    # Use atomic derivative symbols to align d/dt, primes and Newton's dots.
    def marker(var, order):
        var = var.replace('\\', '').replace('{', '').replace('}', '').replace('_', 'sub')
        return r'\variable{deriv' + str(order) + var + '}'
    s = DERIV.sub(lambda m: marker(m[2], 2 if m[1] else 1) if m[1] == m[3] else m[0], s)
    s = DOT.sub(lambda m: marker(m[2], len(m[1])-2), s)
    s = PRIME.sub(lambda m: marker(m[1], m[2].count(r'\prime') if m[2] else len(m[3])), s)
    for name in TIME_VARS.get(idx, ()):
        name_regex = re.escape(name).replace('_', r'_\s*\{?') + (r'\}?' if '_' in name else '')
        s = re.sub(name_regex + r'\s*\(\s*t\s*\)', lambda _: name, s)
    if re.search(r'[,;<>≈≠]|\\(?:text|operatorname|begin|approx|pm)\b', s):
        raise ValueError('Unsupported equation side')
    result = latex2sympy(s, conversion_config=CONFIG)
    if not isinstance(result, sp.Expr) or result.has(sp.nan, sp.oo, -sp.oo, sp.zoo):
        raise ValueError('Unsupported equation side')
    return result


@lru_cache(maxsize=8192)
def equation(idx, raw):
    s = clean(raw).replace('&', '')
    if s.count('=') != 1 or len(s) > 320:
        return None
    try:
        lhs, rhs = [eq_side(idx, side) for side in s.split('=')]
        # xreplace and subtraction can evaluate a fraction; record raw poles first.
        poles = {p.base for side in (lhs, rhs) for p in side.atoms(sp.Pow) if p.exp.is_negative}
        decimals = {n: sp.Rational(str(n)) for side in (lhs, rhs) for n in side.atoms(sp.Float)}
        normal = sp.cancel(lhs.xreplace(decimals) - rhs.xreplace(decimals))
        if normal != 0 and normal.free_symbols:
            return normal, poles
    except Exception:  # latex2sympy raises plain Exception for malformed LaTeX.
        pass
    return None


@lru_cache(maxsize=8192)
def equivalent_eq(idx, g, p):
    g, p = equation(idx, g), equation(idx, p)
    if g is None or p is None:
        return False
    g, gold_poles = g
    p, pred_poles = p
    positive = NONZERO_PARAMS.get(idx, ())
    for base in pred_poles - gold_poles:
        base = base.xreplace({s: sp.Symbol(str(s), positive=True) for s in base.free_symbols if str(s) in positive})
        if base.is_nonzero is not True:
            return False
    ratio = sp.cancel(p/g)
    if not {str(s) for s in ratio.free_symbols} <= set(positive):
        return False
    ratio = ratio.xreplace({s: sp.Symbol(str(s), positive=True) for s in ratio.free_symbols})
    return ratio.is_real is True and ratio.is_finite is True and ratio.is_zero is False


@lru_cache(maxsize=32768)
def matches(index: int, solution: str, prediction: str) -> bool:
    g, p = scalar(solution), scalar(prediction)
    if g is not None and p is not None:
        return compare_scalar(index, g, p)
    return '=' in solution and equivalent_eq(index, solution, prediction)
