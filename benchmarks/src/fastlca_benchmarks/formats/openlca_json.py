"""An archive in openLCA's JSON format (olca-schema 2) as matrices. The rules follow openLCA's,
and the README files of USLCI and the LCA Commons say them in words. The result was not compared
with openLCA."""

import json
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import scipy.sparse as sp

from ..matrix import Matrices, sum_exchanges

PRODUCT, WASTE, ELEMENTARY = "PRODUCT_FLOW", "WASTE_FLOW", "ELEMENTARY_FLOW"
CAUSAL = "CAUSAL_ALLOCATION"
ALLOCATION_METHODS = ("PHYSICAL_ALLOCATION", "ECONOMIC_ALLOCATION", CAUSAL)


@dataclass(frozen=True)
class Column:
    """A process and the flow it provides: a column of A, and the row with the same index."""

    process: str
    flow: str
    # the exchange of that flow, when the process has several and is allocated between them
    exchange: int | None = None


class Archive:
    def __init__(self, path: Path) -> None:
        with zipfile.ZipFile(path) as z:
            self.flows = _read(z, "flows")
            self.processes = _read(z, "processes")
            self.categories = _read(z, "lcia_categories")
            self.methods = _read(z, "lcia_methods")
            self.units = {
                unit["@id"]: float(unit.get("conversionFactor", 1.0))
                for group in _read(z, "unit_groups").values()
                for unit in group.get("units", [])
            }

    def flow_type(self, exchange: dict) -> str | None:
        flow = exchange["flow"]
        return self.flows.get(flow["@id"], {}).get("flowType", flow.get("flowType"))

    def is_provider(self, exchange: dict) -> bool:
        """An output of a product, or an input of waste that the process treats."""
        waste = self.flow_type(exchange) == WASTE
        product = self.flow_type(exchange) == PRODUCT
        is_input = bool(exchange.get("isInput"))
        return not exchange.get("isAvoidedProduct") and (waste if is_input else product)


def _read(z: zipfile.ZipFile, folder: str) -> dict[str, dict]:
    names = [n for n in z.namelist() if n.startswith(f"{folder}/") and n.endswith(".json")]
    return {item["@id"]: item for item in (json.loads(z.read(name)) for name in names)}


def _property_factor(flow: dict, property_id: str | None) -> float | None:
    for item in flow.get("flowProperties", []):
        if item["flowProperty"]["@id"] == property_id:
            return float(item.get("conversionFactor", 1.0))
    return None


def build(path: Path, methods: Path) -> Matrices:
    """A and B from the archive `path`, and C from the methods in the archive `methods`."""
    archive, counts = Archive(path), Counter()
    columns = _columns(archive, counts)
    index = {(c.process, c.flow): k for k, c in enumerate(columns)}
    flows: dict[str, int] = {}  # id: row of B
    technosphere, elementary = [], []  # (row, column, amount)
    for k, column in enumerate(columns):
        process = archive.processes[column.process]
        factors = _allocation_factors(process, column.flow)
        for exchange in process.get("exchanges", []):
            flow = exchange["flow"]["@id"]
            amount = _reference_amount(archive, exchange, counts)
            if column.exchange is not None:
                if archive.is_provider(exchange):
                    if exchange["internalId"] != column.exchange:
                        continue  # another product: it has a column of its own
                else:
                    amount *= _share(process, factors, exchange, counts)
            if archive.flow_type(exchange) == ELEMENTARY:
                row = flows.setdefault(flow, len(flows))
                elementary.append((row, k, -amount if exchange.get("isInput") else amount))
                continue
            if archive.is_provider(exchange) and flow == column.flow:
                row = k
            else:
                row = _provider(archive, index, exchange, counts)
            if row is not None:
                technosphere.append((row, k, _sign(archive, exchange) * amount))

    n = len(columns)
    rows, cols, amounts = zip(*technosphere, strict=True)
    flow_rows, flow_cols, flow_amounts = zip(*elementary, strict=True)
    return Matrices(
        technosphere=sum_exchanges(amounts, rows, cols, (n, n)),
        biosphere=sum_exchanges(flow_amounts, flow_rows, flow_cols, (len(flows), n)),
        characterization=_characterization(archive, Archive(methods), flows, counts),
        products=columns,
        flows=list(flows),
        counts=dict(sorted(counts.items())),
    )


def _columns(archive: Archive, counts: Counter) -> list[Column]:
    columns = []
    for process_id, process in sorted(archive.processes.items()):
        provided = [e for e in process.get("exchanges", []) if archive.is_provider(e)]
        method = process.get("defaultAllocationMethod")
        has_factors = any(
            f.get("allocationType") == method for f in process.get("allocationFactors", [])
        )
        if not provided:
            counts["processes left out, they provide nothing"] += 1
        elif len(provided) > 1 and method in ALLOCATION_METHODS and has_factors:
            counts["processes allocated between their products"] += 1
            columns += [Column(process_id, e["flow"]["@id"], e["internalId"]) for e in provided]
        else:
            if len(provided) > 1:
                counts["processes with co-products and no allocation"] += 1
            reference = (e for e in provided if e.get("isQuantitativeReference"))
            columns.append(Column(process_id, next(reference, provided[0])["flow"]["@id"]))
    return columns


def _reference_amount(archive: Archive, exchange: dict, counts: Counter) -> float:
    """The amount in the reference unit of the flow."""
    unit = archive.units.get(exchange.get("unit", {}).get("@id"))
    flow = archive.flows.get(exchange["flow"]["@id"])
    factor: float | None = 1.0
    if flow and exchange.get("flowProperty"):
        factor = _property_factor(flow, exchange["flowProperty"]["@id"])
    if unit is None or factor is None:
        counts["exchanges with a unit that the archive lacks, taken as 1"] += 1
    amount = float(exchange.get("amount", 0.0))
    return amount * (1.0 if unit is None else unit) / (1.0 if factor is None else factor)


def _allocation_factors(process: dict, product: str) -> dict[int | None, float]:
    """The factors of one product: by exchange if they are causal, else a single one."""
    method = process.get("defaultAllocationMethod")
    return {
        f.get("exchange", {}).get("internalId") if method == CAUSAL else None: float(
            f.get("value", 0.0)
        )
        for f in process.get("allocationFactors", [])
        if f.get("allocationType") == method and f["product"]["@id"] == product
    }


def _share(process: dict, factors: dict, exchange: dict, counts: Counter) -> float:
    """The part of an exchange that belongs to the product with these factors."""
    if process.get("defaultAllocationMethod") != CAUSAL:
        return factors.get(None, 0.0)
    factor = factors.get(exchange["internalId"])
    if factor is None:
        counts["exchanges without their causal factor, taken as 1"] += 1
        return 1.0
    return factor


def _sign(archive: Archive, exchange: dict) -> float:
    """What a process provides is positive: a product it makes, or waste it treats. What it
    takes from others is negative. An avoided product counts the other way."""
    provides = (archive.flow_type(exchange) == WASTE) == bool(exchange.get("isInput"))
    return 1.0 if provides != bool(exchange.get("isAvoidedProduct")) else -1.0


def _provider(archive: Archive, index: dict, exchange: dict, counts: Counter) -> int | None:
    """The row of the process that an exchange is linked to; None: it is left out."""
    flow = exchange["flow"]["@id"]
    if archive.is_provider(exchange):
        # of a process without allocation factors, whose column is that of another product
        counts["co-products left out, no allocation"] += 1
        return None
    provider = exchange.get("defaultProvider", {}).get("@id")
    row = index.get((provider, flow))
    if row is not None:
        counts["exchanges linked to a process"] += 1
    elif provider is None:
        counts["exchanges cut off: no default provider"] += 1
    elif provider not in archive.processes:
        counts["exchanges cut off: the default provider is not in the archive"] += 1
    else:
        counts["exchanges cut off: the default provider does not provide the flow"] += 1
    return row


def _characterization(
    archive: Archive, methods: Archive, flows: dict[str, int], counts: Counter
) -> sp.csr_matrix:
    """C: the impact categories of every method, by the flows of B."""
    units = archive.units | methods.units
    categories = [c["@id"] for m in methods.methods.values() for c in m.get("impactCategories", [])]
    entries: dict[tuple[int, int], float] = {}
    for row, category in enumerate(categories):
        for factor in methods.categories[category].get("impactFactors", []):
            flow = factor["flow"]["@id"]
            if factor.get("location"):
                counts["factors left out: for one region"] += 1
            elif flow in flows and (row, flows[flow]) not in entries:  # the first one counts
                item = archive.flows.get(flow) or methods.flows.get(flow, {})
                unit = units.get(factor.get("unit", {}).get("@id"), 1.0)
                by = _property_factor(item, factor.get("flowProperty", {}).get("@id")) or 1.0
                entries[row, flows[flow]] = float(factor.get("value", 0.0)) * by / unit
    rows, cols = zip(*entries, strict=True)
    shape = (len(categories), len(flows))
    return sum_exchanges(list(entries.values()), rows, cols, shape, keep_zeros=True).tocsr()
