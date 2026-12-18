"""Parameter CSV reader for property packages.

The CSV format is ``Parameter,Value,Units,Description``, one parameter per row. Units are
space-separated tokens of a unit symbol and an optional integer exponent, e.g. ``J mol-1 K-1``,
``m2 s-1`` or ``Pa s``; ``-`` is dimensionless.
"""

import csv
import re
from os import PathLike

from pyomo.core.base.units_container import _PyomoUnit
from pyomo.environ import units as pyunits

_TOKEN = re.compile(r"^([A-Za-z]+)(-?\d+)?$")


def parse_units(text: str) -> _PyomoUnit:
    """Convert a CSV unit string to Pyomo units.

    Parameters
    ----------
    text : str
        Unit string, e.g. ``"J mol-1 K-1"``; ``"-"`` or empty for dimensionless.

    Returns
    -------
    pyomo.core.base.units_container._PyomoUnit
        Pyomo units expression.

    Raises
    ------
    ValueError
        If a token is not a unit symbol with an optional integer exponent.
    """
    text = text.strip()
    if text in ("", "-"):
        return pyunits.dimensionless
    result = pyunits.dimensionless
    for token in text.split():
        match = _TOKEN.match(token)
        if match is None:
            raise ValueError(f"Cannot parse unit token {token!r} in {text!r}")
        symbol, exponent = match.groups()
        unit = getattr(pyunits, symbol)
        result = result * (unit if exponent is None else unit ** int(exponent))
    return result


def read_parameters(path: str | PathLike) -> dict[str, tuple[float, _PyomoUnit]]:
    """Read a parameter CSV.

    Parameters
    ----------
    path : str or os.PathLike
        CSV file with columns ``Parameter,Value,Units,Description``.

    Returns
    -------
    dict of str to tuple of (float, Pyomo units)
        Parameter name to ``(value, units)``, the form accepted by IDAES ``parameter_data``.

    Raises
    ------
    ValueError
        If a name is repeated or a unit string cannot be parsed.
    """
    params: dict[str, tuple[float, _PyomoUnit]] = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row or not row[0].strip():
                continue
            name = row[0].strip()
            if name in params:
                raise ValueError(f"Parameter {name!r} repeated in {path}")
            params[name] = (float(row[1]), parse_units(row[2]))
    return params
