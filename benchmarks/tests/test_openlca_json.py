import json

import pytest

from fastlca_benchmarks.formats import openlca_json


def flow(flow_id: str, kind: str, **more) -> dict:
    mass = {"flowProperty": {"@id": "mass"}, "conversionFactor": 1.0}
    return {"@id": flow_id, "flowType": kind, "flowProperties": [mass]} | more


def line(internal_id: int, flow_id: str, amount: float, *, unit: str = "kg", **more) -> dict:
    return {
        "internalId": internal_id,
        "flow": {"@id": flow_id},
        "amount": amount,
        "unit": {"@id": unit},
        "flowProperty": {"@id": "mass"},
    } | more


def process(process_id: str, *exchanges: dict, **more) -> dict:
    return {"@id": process_id, "exchanges": list(exchanges)} | more


UNITS = {"@id": "units of mass", "units": [{"@id": "kg"}, {"@id": "t", "conversionFactor": 1000}]}
FLOWS = [
    flow("power", "PRODUCT_FLOW"),
    flow("heat", "PRODUCT_FLOW"),
    flow("ash", "WASTE_FLOW"),
    flow("co2", "ELEMENTARY_FLOW"),
    flow("ore", "ELEMENTARY_FLOW"),
]


def convert(write_zip, *processes: dict, categories: tuple[dict, ...] = ()):
    method = {"@id": "method", "impactCategories": [{"@id": c["@id"]} for c in categories]}
    folders = {
        "flows": FLOWS,
        "unit_groups": [UNITS],
        "processes": processes,
        "lcia_methods": [method],
        "lcia_categories": categories or [],
    }
    files = {
        f"{folder}/{item['@id']}.json": json.dumps(item)
        for folder, items in folders.items()
        for item in items
    }
    path = write_zip(files)
    return openlca_json.build(path, methods=path)


GWP = {"@id": "gwp", "impactFactors": [{"flow": {"@id": "co2"}, "value": 1.0}]}
CO2 = line(9, "co2", 1.0)


def test_openlca_links_products_and_waste_to_the_default_provider(write_zip):
    m = convert(
        write_zip,
        process(
            "1 plant",
            line(1, "power", 1.0),
            line(2, "ash", 0.002, unit="t", defaultProvider={"@id": "2 landfill"}),
            line(3, "ore", 3.0, isInput=True),
            CO2,
        ),
        process(
            "2 landfill",
            line(1, "ash", 4.0, isInput=True),
            line(2, "power", 0.5, isInput=True, defaultProvider={"@id": "1 plant"}),
            line(3, "power", 0.25, isInput=True, isAvoidedProduct=True)
            | {"defaultProvider": {"@id": "1 plant"}},
            line(4, "heat", 7.0, isInput=True),  # no default provider
            line(5, "heat", 7.0, isInput=True, defaultProvider={"@id": "1 plant"}),
            line(6, "heat", 7.0, isInput=True, defaultProvider={"@id": "elsewhere"}),
        ),
        process("3 nothing", CO2),
        categories=(GWP,),
    )
    # 0.002 t of ash are 2 kg, an output that the landfill treats. The landfill takes 0.5 of
    # power, and the 0.25 it avoids count the other way
    assert m.technosphere.toarray().tolist() == [[1, -0.25], [-2, 4]]
    assert m.biosphere is not None
    assert m.flows == ["ore", "co2"]
    assert m.biosphere.toarray().tolist() == [[-3, 0], [1, 0]]
    assert m.counts["exchanges cut off: no default provider"] == 1
    assert m.counts["exchanges cut off: the default provider does not provide the flow"] == 1
    assert m.counts["exchanges cut off: the default provider is not in the archive"] == 1
    assert m.counts["processes left out, they provide nothing"] == 1


@pytest.mark.parametrize(
    ("method", "factors", "power", "heat"),
    [
        (
            "PHYSICAL_ALLOCATION",
            [
                {"product": {"@id": "power"}, "value": 0.75},
                {"product": {"@id": "heat"}, "value": 0.25},
            ],
            6.0,
            2.0,
        ),
        # causal factors are per exchange, and one that is missing counts as 1
        (
            "CAUSAL_ALLOCATION",
            [{"product": {"@id": "power"}, "value": 0.5, "exchange": {"internalId": 9}}],
            4.0,
            8.0,
        ),
    ],
)
def test_openlca_allocates_a_process_between_its_products(write_zip, method, factors, power, heat):
    both = process(
        "1 plant",
        line(1, "power", 1.0),
        line(2, "heat", 5.0),
        line(9, "co2", 8.0),
        defaultAllocationMethod=method,
        allocationFactors=[f | {"allocationType": method} for f in factors],
    )
    m = convert(write_zip, both, categories=(GWP,))
    assert m.technosphere.toarray().tolist() == [[1, 0], [0, 5]]
    assert m.biosphere is not None
    assert m.biosphere.toarray().tolist() == [[power, heat]]


def test_openlca_leaves_out_co_products_without_allocation(write_zip):
    reference = line(2, "heat", 5.0, isQuantitativeReference=True)
    m = convert(
        write_zip, process("1 plant", line(1, "power", 1.0), reference, CO2), categories=(GWP,)
    )
    assert [c.flow for c in m.products] == ["heat"]
    assert m.technosphere.toarray().tolist() == [[5]]
    assert m.counts["co-products left out, no allocation"] == 1


def test_openlca_characterization(write_zip):
    factors = [
        {"flow": {"@id": "co2"}, "value": 9.0, "location": {"@id": "CH"}},  # for one region
        {"flow": {"@id": "co2"}, "value": 2.0, "unit": {"@id": "t"}},
        {"flow": {"@id": "co2"}, "value": 5.0},  # a second factor of the flow
        {"flow": {"@id": "ore"}, "value": 1.0},  # no process has the flow
    ]
    plant = process("1 plant", line(1, "power", 1.0), CO2)
    m = convert(write_zip, plant, categories=({"@id": "gwp", "impactFactors": factors},))
    assert m.characterization is not None
    assert m.characterization.toarray().tolist() == [[0.002]]
