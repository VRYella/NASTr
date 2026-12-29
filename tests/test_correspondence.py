import pandas as pd
from types import SimpleNamespace
from nustruct_core.correspondence import (
    build_helix_correspondence, selected_correspondence, engine_rows_for_levels,
)

class Residue:
    def __init__(self, chain, resseq, icode, resname, base):
        self.chain, self.resseq, self.icode = chain, resseq, icode
        self.resname, self.base = resname, base
        self.label = f"{chain}:{base}{resseq}{icode}"

class Pair:
    def __init__(self, i, j):
        self.i, self.j = i, j
        self.name = f"{i.base}-{j.base}"
        self.is_wc, self.antiparallel, self.score = True, True, 1.2


def test_correspondence_uses_full_residue_identity_and_both_strands():
    a=Residue("A",10,"","DA","A")
    t=Residue("B",24,"A","DT","T")
    helix=SimpleNamespace(pairs=[Pair(a,t)])
    table=build_helix_correspondence(helix)
    assert len(table)==2
    assert table.iloc[0].residue_label=="A:DA10"
    assert table.iloc[1].residue_label=="B:DT24A"
    selected=selected_correspondence(table,"B:DT24A")
    assert len(selected)==2 and selected.helix_level.iloc[0]==1


def test_engine_rows_preserve_engine_specific_tables_and_levels():
    hr=SimpleNamespace(helix=SimpleNamespace(nbp=3), results={
        "3DNA":{"bp":pd.DataFrame({"bp":[1,2],"Buckle":[1.,2.]}),
                "step":pd.DataFrame({"step":[1],"Twist":[34.]}),
                "helical":pd.DataFrame({"step":[1],"h-Twist":[35.]}),
                "groove":pd.DataFrame({"step":[1],"minor_PP":[5.2]})},
        "Curves+":{"bp":pd.DataFrame({"bp":[1,2],"Buckle":[1.1,2.1]})},
    })
    out=engine_rows_for_levels(hr,[2])
    assert out[("3DNA","base_pair")]["bp"].tolist()==[2]
    assert out[("Curves+","base_pair")]["bp"].tolist()==[2]
    assert out[("3DNA","step")]["step"].tolist()==[1]
    assert out[("3DNA","helical")]["step"].tolist()==[1]
    assert out[("3DNA","groove")]["step"].tolist()==[1]
