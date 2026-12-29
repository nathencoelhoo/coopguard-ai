import json, pathlib, sys
import pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smart_contract_sim import Contract, economics, mint_passport

def test_tier1_needs_24_readings():
    c = Contract()
    for k in range(23): c.evaluate(1, k, .7, 5)
    assert not c.ledger
    c.evaluate(1, 23, .7, 5)
    assert c.ledger[0]["fn"] == "IssueTier1BiosecurityVoucher"

def test_tier2_needs_risk_and_verified_do_crash():
    c = Contract()
    c.evaluate(1, 0, .9, 5); c.evaluate(1, 1, .9, 3)
    assert not c.ledger
    c.evaluate(1, 2, .9, 3); c.evaluate(1, 3, .9, 3)
    assert len(c.ledger) == 1 and len(c.ledger[0]["endorsers"]) == 3

def test_economics_and_passport():
    e = economics()
    assert e["final_margin"] == 42.0 and round(e["mortality"]["relative_cut_pct"]) == 38
    with pytest.raises(ValueError): mint_passport(1, b"x", "")

def test_model_beats_chance():
    m = json.loads((ROOT / "results/metrics.json").read_text())
    assert m["computed_on_synthetic_holdout"]["roc_auc"] > .75
