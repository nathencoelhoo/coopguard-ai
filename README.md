# Co-opGuard AI
Edge-IoT disease early warning and parametric micro-insurance for aquaculture cooperatives in Goa (Mandovi, Zuari, Sal).

> Synthetic 50-pond simulation with assumed economics. Not field validated. No real payments.

```mermaid
flowchart LR
  S[Pond sensors: DO, temp, pH, salinity, NH3] -->|15 min| G[Shared LoRaWAN gateway, 5 km]
  G --> M[int8 LSTM: risk at t+48 h]
  M --> C{Fabric chaincode}
  C -->|0.65 to 0.80 for 6 h| V[Tier 1 voucher INR 2,500-5,000]
  C -->|0.80 or more, DO below 3.5| P[Tier 2 payout, under 24 h]
  G --> Q[Log hash + lab certificate: export QR]
```

## Quickstart
```bash
pip install -r requirements.txt
python src/lstm_model.py          # trains, quantises, writes results/metrics.json
python src/smart_contract_sim.py  # writes cluster_simulation.json, updates dashboard
pytest -q
python -m http.server -d dashboard
```
For deployment set Settings > Pages > Source to **GitHub Actions**.

## Method
- Seed 42; 120 days at 15-minute steps. Outbreaks have a 72 h precursor, except about 20% that are sudden. Some rain events are decoys.
- Ponds are split 35 train / 15 test. Precision and FPR are measured at the 0.65 trigger.
- Metric values depend on how the synthetic noise was designed. They test the pipeline, not real-world skill.
- Endorsement (our assumption): Tier 1 needs any 2 of 3 orgs, Tier 2 needs all 3. "Verified" DO crash means two consecutive readings.

| Metric | Design target | Computed |
|---|---|---|
| ROC-AUC | 0.91 | see `results/metrics.json` |
| Precision | 88.4% | see `results/metrics.json` |
| False alarm rate | 6.5% | see `results/metrics.json` |

## Economic assumptions (inputs, not findings)
Mortality 32% to 19.8%; claims 45 days to under 24 h (at least 97.8% faster); margin 18% + 10.5 + 6.5 + 5.5 + 1.5 = 42%; 12-15% export price premium; 70% lower hardware CapEx. Premiums and voucher costs are not included.

## Policy alignment
- PM-MKSSY, a PMMSY sub-scheme (FY 2023-24 to 2026-27), offers a one-time 40% aquaculture insurance premium incentive, capped at INR 25,000 per hectare and INR 1 lakh per farmer (4 ha), with an extra 10% of the incentive for SC/ST/women. [PIB](https://pib.gov.in/PressReleasePage.aspx?PRID=2298101)
- PMMSY beneficiary assistance is 40% (general) or 60% (SC/ST/women) of unit cost. Eligibility of this IoT kit is unconfirmed.
- A parametric product needs a licensed insurer and regulatory approval.

## Open limitations
- Sensor hashes cannot prove antibiotic-free status; a lab residue test is required.
- The Go chaincode is a reference and has not been compiled or audited.
