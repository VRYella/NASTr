"""Auditable mapping between parsed nucleotide residues, detected base pairs,
helix levels, and engine parameter rows.

Mappings are based on residue identity (chain, author residue number,
insertion code, residue name), never on coordinate-array position alone.
"""
from __future__ import annotations
import pandas as pd


def residue_key(res):
    return (str(res.chain).strip(), int(res.resseq), str(res.icode).strip(), str(res.resname).strip().upper())


def build_helix_correspondence(helix, engine_results=None):
    """Return one row per helix base-pair level and both strand residues."""
    rows=[]
    for level, pair in enumerate(helix.pairs, 1):
        for strand, res in ((1, pair.i), (2, pair.j)):
            rows.append({
                "helix_level": level, "strand": strand,
                "chain": str(res.chain).strip(), "resseq": int(res.resseq),
                "icode": str(res.icode).strip(), "resname": str(res.resname).strip(),
                "base": str(res.base), "residue_key": residue_key(res),
                "residue_label": f"{str(res.chain).strip()}:{str(res.resname).strip()}{int(res.resseq)}{str(res.icode).strip()}", "pair_name": pair.name,
                "is_watson_crick": bool(pair.is_wc), "antiparallel": bool(pair.antiparallel),
                "pair_score": float(pair.score),
            })
    table=pd.DataFrame(rows)
    if table.empty:
        table.attrs["mapping_status"]="NO_BASE_PAIRS"
        return table
    table.attrs["mapping_status"]="IDENTITY_MAPPED"
    table.attrs["mapping_note"]="Helix levels follow the detected helix.pairs order; engine row levels are joined only where their documented indexing matches."
    return table


def selected_correspondence(table, residue_label):
    if table is None or table.empty or not residue_label:
        return table.iloc[0:0].copy() if isinstance(table,pd.DataFrame) else pd.DataFrame()
    hit=table[table.residue_label.astype(str)==str(residue_label)]
    if hit.empty: return hit
    levels=hit.helix_level.unique()
    return table[table.helix_level.isin(levels)].copy()


def engine_rows_for_levels(helix_result, levels):
    """Extract engine rows linked to selected base-pair and adjacent step levels.

    Pair tables are joined on their 1-based ``bp`` index. Step/helical and
    3DNA groove tables are indexed by 1-based ``step``; Curves+ axis/groove
    tables retain their native integer/half-integer ``level`` coordinates.
    """
    out={}
    wanted={int(x) for x in levels}
    n_bp=int(getattr(getattr(helix_result,"helix",None),"nbp",0))
    adjacent={x for k in wanted for x in (k-1,k) if 1 <= x < n_bp}
    for engine, result in (getattr(helix_result,"results",{}) or {}).items():
        if not isinstance(result,dict): continue
        specs=(("base_pair","bp","bp",wanted),("step","step","step",adjacent),
               ("helical","helical","step",adjacent),("groove","groove","step",adjacent),
               ("axis","axis","level",wanted))
        for kind, frame, col, indices in specs:
            df=result.get(frame)
            if not isinstance(df,pd.DataFrame) or df.empty or col not in df.columns or not indices: continue
            numeric=pd.to_numeric(df[col],errors="coerce")
            mask=numeric.isin(indices)
            if mask.any(): out[(engine,kind)]=df.loc[mask].copy()
        # Curves+ groove widths/depths are reported at half-integer levels.
        # Preserve that native coordinate and select the two steps adjacent to
        # the clicked pair (k-0.5 and k+0.5), without integer coercion.
        if engine=="Curves+":
            df=result.get("groove")
            if isinstance(df,pd.DataFrame) and "level" in df.columns and wanted:
                native_levels={v+offset for v in wanted for offset in (-0.5,0.5)}
                mask=pd.to_numeric(df["level"],errors="coerce").isin(native_levels)
                if mask.any(): out[(engine,"groove")]=df.loc[mask].copy()
    return out


def map_atom_record_to_residue(record, residues):
    """Resolve a molecular atom record to the parsed residue by full identity."""
    key=(str(record.get("chain","")).strip(),int(record.get("resseq",0)),
         str(record.get("icode","")).strip(),str(record.get("resname","")).strip().upper())
    for idx,res in enumerate(residues):
        if residue_key(res)==key: return idx,res
    return None,None
