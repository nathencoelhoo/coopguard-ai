"""Deterministic mirror of the chaincode, cluster accounting, and dashboard data export."""
import hashlib, json, re
import numpy as np
from data_generator import generate, BASINS
from lstm_model import ROOT, forward, windows

WATERFALL = [("Baseline margin", 18.0), ("Lower mortality", 10.5), ("Shared LoRaWAN", 6.5),
             ("QR export premium", 5.5), ("Faster claims", 1.5)]      # assumptions
SUM_INSURED = 150000                                                  # illustrative, INR

class Contract:
    def __init__(self):
        self.streak, self.low_do, self.issued, self.ledger = {}, {}, set(), []

    def _tx(self, fn, pond, step, amount, orgs):
        prev = self.ledger[-1]["hash"] if self.ledger else "genesis"
        tx = {"fn": fn, "pond": pond, "step": step, "amount": amount, "endorsers": orgs}
        tx["hash"] = hashlib.sha256((prev + json.dumps(tx)).encode()).hexdigest()[:20]
        self.ledger.append(tx)

    def evaluate(self, pond, step, r, do):
        """One 15-min reading. Returns 0 normal, 1 warning, 2 critical."""
        self.low_do[pond] = self.low_do.get(pond, 0) + 1 if do < 3.5 else 0
        self.streak[pond] = self.streak.get(pond, 0) + 1 if .65 <= r < .80 else 0
        if r >= .80 and self.low_do[pond] >= 2:          # "verified" = two readings
            if (pond, 2) not in self.issued:
                self.issued.add((pond, 2))
                self._tx("ExecuteTier2ParametricPayout", pond, step, SUM_INSURED,
                         ["Cooperative", "Directorate", "Insurer"])
            return 2
        if self.streak[pond] >= 24 and (pond, 1) not in self.issued:
            self.issued.add((pond, 1))
            amount = int(round(2500 + 2500 * (r - .65) / .15, -2))
            self._tx("IssueTier1BiosecurityVoucher", pond, step, amount, ["Cooperative", "Directorate"])
        return 1 if r >= .65 else 0

def mint_passport(pond, log_bytes, lab_cert):
    if not lab_cert:
        raise ValueError("Antibiotic-free claim needs a lab residue certificate")
    return hashlib.sha256(f"{pond}|{lab_cert}|".encode() + log_bytes).hexdigest()

def economics():
    return {"margin_waterfall": WATERFALL, "final_margin": sum(v for _, v in WATERFALL),
            "mortality": {"baseline": 32.0, "with_coopguard": 19.8, "relative_cut_pct": round((1 - 19.8 / 32) * 100, 1)},
            "claim_days": {"baseline": 45, "with_coopguard": 1, "relative_cut_pct": round((1 - 1 / 45) * 100, 1)},
            "basis": "Assumed inputs, not simulation findings"}

def main():
    X, _ = generate()
    w = dict(np.load(ROOT / "results/model_int8.npz"))
    times = np.arange(192) + int(59.5 * 96)
    R = forward(w, windows(X, range(50), times))[0].reshape(50, 192)
    sc, status = Contract(), np.zeros((50, 192), int)
    for k, t in enumerate(times):
        for p in range(50):
            status[p, k] = sc.evaluate(p + 1, k, float(R[p, k]), float(X[p, t, 0]))
    demo = Contract()                              # scripted rule test, not model output
    for k in range(24):
        demo.evaluate("scripted test", k, .72, 5.0)
    out = {"window": "48 h, days 59.5-61.5", "tier1": sum(i[1] == 1 for i in sc.issued),
           "tier2": sum(i[1] == 2 for i in sc.issued), "economics": economics(), "ledger": sc.ledger}
    (ROOT / "results/cluster_simulation.json").write_text(json.dumps(out, indent=1))
    frames = [[[round(float(X[p, times[k], 0]), 2), round(float(X[p, times[k], 3]), 1),
                round(float(X[p, times[k], 4]), 2), round(float(R[p, k]), 2),
                int(status[p, max(k - 3, 0):k + 1].max())] for p in range(50)] for k in range(3, 192, 4)]
    cert = "SAMPLE-NOT-A-REAL-CERTIFICATE"
    data = {"basins": BASINS, "frames": frames, "ledger": demo.ledger + sc.ledger,
            "metrics": json.loads((ROOT / "results/metrics.json").read_text()),
            "passport": {"pond": 7, "cert": cert, "hash": mint_passport(7, X[6].tobytes(), cert)}}
    page = ROOT / "dashboard/index.html"
    blob = "/*DATA*/" + json.dumps(data, separators=(",", ":")) + "/*END*/"
    page.write_text(re.sub(r"/\*DATA\*/.*?/\*END\*/", lambda _: blob, page.read_text(encoding="utf-8"), flags=re.S), encoding="utf-8")
    print("tier1", out["tier1"], "tier2", out["tier2"])

if __name__ == "__main__":
    main()
