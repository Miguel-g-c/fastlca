"""EcoSpold 1, the XML format of ecoinvent 2 and of the BAFU databases, and the check of BAFU's
published results.

A `dataset` with number N is a process, and its reference product is product N. In each of its
exchanges, one of two elements says what it is:

    outputGroup 0             the reference product
    inputGroup 1, 2, 3 or 5   an input: the number of the exchange is that of the product
    outputGroup 1, 2 or 3     a by-product. Allocated datasets have none: only counted
    any other                 an elementary flow, from nature (inputGroup) or to it
"""

import io
import math
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import click
import numpy as np
import polars as pl
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..matrix import Exchanges, Matrices, sum_exchanges

LOGNORMAL = "1"

# kg CO2-eq per kg, IPCC AR6, 100 years: the main greenhouse gases, by the names of BAFU
GREENHOUSE_GASES = {
    "Carbon dioxide": 1.0,
    "Carbon dioxide, fossil": 1.0,
    "Carbon dioxide, land transformation": 1.0,
    "Methane": 29.8,
    "Methane, fossil": 29.8,
    "Methane, land transformation": 29.8,
    "Methane, biogenic": 27.0,
    "Dinitrogen monoxide": 273.0,
    "Sulfur hexafluoride": 24300.0,
}

# the products whose unit is another one in BAFU's results, and how many of the published unit
# it has: kWh in MJ, km in m, ha in m2, m-years (`my`) in km-years, g in kg
UNITS = {"kWh": 3.6, "km": 1000.0, "ha": 10000.0, "my": 0.001, "g": 0.001}

TOLERANCES = (0.001, 0.01, 0.05, 0.2)


def processes(archive: Path) -> Iterator[ET.Element]:
    """The `dataset` elements, the files sorted by name."""
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".xml"):
                continue
            for _, element in ET.iterparse(io.BytesIO(z.read(name))):
                if _tag(element) == "dataset":
                    yield element
                    element.clear()


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]  # without its namespace


def _sigma(exchange: ET.Element) -> float:
    """The standard deviation of ln(amount). The file has the square of the geometric standard
    deviation, which spans 95% of the values."""
    if exchange.get("uncertaintyType") != LOGNORMAL:
        return 0.0
    spread = exchange.get("standardDeviation95")
    if spread is None:
        raise click.ClickException("a lognormal exchange has no standardDeviation95")
    return math.log(float(spread)) / 2


def build(archive: Path) -> Matrices:
    technosphere, elementary = [], []  # (row, number of the process, amount, sigma)
    products: dict[int, tuple[str, str, str]] = {}  # number: name, location, unit
    flows: dict[tuple[str, ...], int] = {}  # what identifies a flow: its row in B
    counts = Counter()
    for process in processes(archive):
        number = int(process.attrib["number"])
        products.setdefault(number, ("", "", ""))
        for exchange in process.iter():
            if _tag(exchange) != "exchange":
                continue
            groups = {_tag(child): (child.text or "").strip() for child in exchange}
            source, target = groups.get("inputGroup"), groups.get("outputGroup")
            get = exchange.attrib.get
            amount = float(get("meanValue") or 0.0)
            if target in ("1", "2", "3"):
                counts["by-products, left out"] += 1
                continue
            is_input = source in ("1", "2", "3", "5")
            kind = "technosphere" if target == "0" or is_input else "elementary"
            counts[f"{kind} exchanges"] += 1
            # only type 1, lognormal, gets a sigma
            counts[f"{kind} exchanges of uncertaintyType {get('uncertaintyType', 'none')}"] += 1
            if target == "0":
                technosphere.append((number, number, amount, _sigma(exchange)))
                products[number] = (get("name", ""), get("location", ""), get("unit", ""))
            elif is_input:
                row = int(exchange.attrib["number"])
                technosphere.append((row, number, -amount, _sigma(exchange)))
            else:
                names = (get(key, "") for key in ("name", "category", "subCategory", "unit"))
                flow = (*names, "in" if source else "out")
                elementary.append((flows.setdefault(flow, len(flows)), number, amount))

    numbers = sorted(products)
    index = {number: k for k, number in enumerate(numbers)}
    n = len(numbers)
    linked = [e for e in technosphere if e[0] in index]
    counts["inputs that no process makes, left out"] = len(technosphere) - len(linked)
    counts["technosphere exchanges with a sigma"] = sum(sigma > 0 for *_, sigma in linked)
    rows, cols, amounts, sigmas = zip(*linked, strict=True)
    exchanges = Exchanges(
        row=np.array([index[r] for r in rows]),
        col=np.array([index[c] for c in cols]),
        amount=np.array(amounts),
        sigma=np.array(sigmas),
    )
    flow_rows, emitters, emitted = zip(*elementary, strict=True)
    return Matrices(
        technosphere=sum_exchanges(exchanges.amount, exchanges.row, exchanges.col, (n, n)),
        biosphere=sum_exchanges(
            emitted, flow_rows, [index[c] for c in emitters], (len(flows), n), keep_zeros=True
        ),
        characterization=greenhouse_gases(flows),
        exchanges=exchanges,
        products=[products[number] for number in numbers],
        flows=list(flows),
        counts=dict(sorted(counts.items())),
    )


def greenhouse_gases(flows: dict[tuple[str, ...], int]) -> sp.csr_matrix:
    """C, with one indicator: the main greenhouse gases that go to the air."""
    factors = np.zeros((1, len(flows)))
    for (name, category, _, _, direction), row in flows.items():
        if direction == "out" and category == "emissions to air":
            factors[0, row] = GREENHOUSE_GASES.get(name, 0.0)
    return sp.csr_matrix(factors)


def published_gwp100(archive: Path) -> dict[str, float]:
    """BAFU's GWP100 of each product, by its name and location."""
    with zipfile.ZipFile(archive) as z:
        (workbook,) = [name for name in z.namelist() if name.endswith(".xlsx")]
        # the second sheet has the results, and its first row is a title
        table = pl.read_excel(z.read(workbook), sheet_id=2, read_options={"header_row": 1})
    column = next(name for name in table.columns if name.startswith("GWP 100"))
    table = table.select("Product", pl.col(column).cast(pl.Float64)).drop_nulls()
    return dict(table.iter_rows())


def verify(results: Path, matrices: Matrices, expected: tuple[float, ...]) -> str | None:
    """Compares the greenhouse gases of every product, c B A^-1, with BAFU's GWP100. `expected`:
    the share of the products, in percent, within each of the TOLERANCES when the pipeline was
    written."""
    if not results.exists():
        return None
    published = published_gwp100(results)
    b, c = matrices.biosphere, matrices.characterization
    assert b is not None and c is not None
    intensities = spla.spsolve(matrices.technosphere.T.tocsc(), (c @ b).toarray()[0])
    ratios, unmatched, near_zero = [], 0, 0
    for (name, location, unit), intensity in zip(matrices.products, intensities, strict=True):
        reference = published.get(f"{name} - {location}" if location else name)
        if reference is None:
            unmatched += 1
        elif abs(reference) <= 1e-12:
            near_zero += 1
        else:
            ratios.append(intensity / UNITS.get(unit, 1.0) / reference)
    difference = np.abs(np.array(ratios) - 1)
    shares = [100 * np.mean(difference < tolerance) for tolerance in TOLERANCES]
    found = " / ".join(f"{share:.1f}" for share in shares)
    if any(share < least - 0.1 for share, least in zip(shares, expected, strict=True)):
        wanted = " / ".join(f"{share:.1f}" for share in expected)
        raise click.ClickException(
            f"{found}% of the products are within 0.1 / 1 / 5 / 20% of BAFU's GWP100, and "
            f"{wanted}% were when this pipeline was written"
        )
    return (
        f"of {len(ratios):,} products, {found}% have greenhouse gases within 0.1 / 1 / 5 / 20% of "
        f"BAFU's GWP100. Left out: {unmatched} whose name differs in the workbook, {near_zero} "
        "with a published result near 0"
    )
