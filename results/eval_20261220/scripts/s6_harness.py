"""Rebuild S4/S5 candidate edges from the canonical DB passages and re-run the real S6/S7 gate."""
import sqlite3, shutil, tempfile, sys
from pathlib import Path
from collections import Counter
PACK = Path(__file__).resolve().parents[1] / "pack"
sys.path.insert(0, str(PACK))
from archipelago.src.ingestion.pipeline import ArchipelagoIngestionEngine

DB = PACK / "archipelago/data/db/archipelago_f2_canonical.sqlite"

def load_records(con):
    con.row_factory = sqlite3.Row
    recs = {}
    for r in con.execute("""SELECT s.source_id, s.domain, s.modality, s.content_sha256, r.resource_id, r.title, r.bib_metadata_text
                            FROM sources s JOIN resources r ON r.source_id=s.source_id"""):
        recs[r["source_id"]] = dict(r)
    psg = {}
    for p in con.execute("SELECT * FROM passages ORDER BY passage_id"):
        psg.setdefault(p["resource_id"], []).append(dict(p))
    return recs, psg

def candidate_edges_for(eng, rec, passages):
    parsed = {"record": {"source_id": rec["source_id"], "domain": rec["domain"], "modality": rec["modality"],
                         "title": rec["title"], "content_sha256": rec["content_sha256"],
                         "bib_metadata_text": rec.get("bib_metadata_text") or ""},
              "res_id": rec["resource_id"], "passages": passages}
    _m, _map, cands = eng._extract_concepts_and_relations_from_parsed(parsed)
    return cands

def build_engine(tmpdir):
    db = Path(tmpdir) / "c.sqlite"; shutil.copy2(DB, db)
    return ArchipelagoIngestionEngine(db, Path(tmpdir) / "art")

def rebuild_all(eng):
    recs, psg = load_records(sqlite3.connect(str(eng.db_path)))
    cands = []
    for sid, rec in recs.items():
        cands += candidate_edges_for(eng, rec, psg.get(rec["resource_id"], []))
    return recs, psg, cands

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        eng = build_engine(td)
        recs, psg, cands = rebuild_all(eng)
        rels, *_ = eng._stage_s6_qualify_relationships(cands, 1)
        con = sqlite3.connect(str(DB)); con.row_factory = sqlite3.Row
        db_states = {r["relationship_id"]: r["qualification_state"] for r in con.execute("SELECT relationship_id, qualification_state FROM relationships")}
        new_states = {r["relationship_id"]: r["qualification_state"] for r in rels}
        print("candidates", len(cands), "db rels", len(db_states), "rebuilt rels", len(new_states))
        print("db states", Counter(db_states.values())); print("rebuilt", Counter(new_states.values()))
        common = set(db_states) & set(new_states)
        print("common", len(common), "state mismatches", sum(db_states[k]!=new_states[k] for k in common), "only_db", len(set(db_states)-set(new_states)), "only_new", len(set(new_states)-set(db_states)))
