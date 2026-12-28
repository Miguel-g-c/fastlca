import math

from fastlca_benchmarks.formats import ecospold1


def ecospold(number: int, *exchanges: str) -> str:
    return (
        '<ecoSpold xmlns="http://www.EcoInvent.org/EcoSpold01">'
        f'<dataset number="{number}"><flowData>{"".join(exchanges)}</flowData></dataset></ecoSpold>'
    )


def exchange(number: int, name: str, amount: float, group: str, more: str = "") -> str:
    kind = "outputGroup" if group.startswith("out") else "inputGroup"
    return (
        f'<exchange number="{number}" name="{name}" location="CH" unit="kg" '
        f'meanValue="{amount}" {more}><{kind}>{group[-1]}</{kind}></exchange>'
    )


def test_ecospold1(write_zip):
    spread = 'uncertaintyType="1" standardDeviation95="4"'
    air = 'category="emissions to air" uncertaintyType="0"'
    files = {
        # not in the order of the numbers, which is that of the columns
        "a.xml": ecospold(
            20,
            exchange(20, "steel", 1, "out0"),
            exchange(10, "coal", 2, "in5", spread),
            exchange(10, "coal", 0.5, "in1"),  # a second exchange of the same entry
            exchange(99, "nothing makes it", 7, "in5"),
            exchange(21, "slag", 3, "out2"),
            exchange(501, "Methane, fossil", 0.1, "out4", air),
        ),
        "b.XML": ecospold(
            10,
            exchange(10, "coal", 4, "out0"),
            exchange(501, "Methane, fossil", 0.3, "out4", air),
            exchange(502, "Coal, in ground", 5, "in4", 'category="resource"'),
        ),
        "notes.txt": "not a dataset",
    }
    m = ecospold1.build(write_zip(files))
    assert m.products == [("coal", "CH", "kg"), ("steel", "CH", "kg")]
    assert m.technosphere.toarray().tolist() == [[4, -2.5], [0, 1]]
    assert m.biosphere is not None and m.characterization is not None and m.exchanges is not None
    assert [(name, direction) for name, *_, direction in m.flows] == [
        ("Methane, fossil", "out"),
        ("Coal, in ground", "in"),
    ]
    assert m.biosphere.toarray().tolist() == [[0.3, 0.1], [5, 0]]
    assert m.characterization.toarray().tolist() == [[29.8, 0]]
    assert m.exchanges.amount.tolist() == [1, -2, -0.5, 4]
    assert m.exchanges.sigma.tolist() == [0, math.log(4) / 2, 0, 0]
    assert m.counts["inputs that no process makes, left out"] == 1
    assert m.counts["by-products, left out"] == 1
    assert m.counts["technosphere exchanges with a sigma"] == 1
