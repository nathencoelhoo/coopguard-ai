"""Synthetic 15-minute estuarine telemetry: 50 ponds, 120 days. Not field data."""
import numpy as np

PONDS, STEPS, DAY = 50, 120 * 96, 96
FEATURES = ["do_mg_l", "temp_c", "ph", "salinity_ppt", "nh3_mg_l"]
BASINS = ["Mandovi"] * 18 + ["Zuari"] * 18 + ["Sal"] * 14

def ramp(sev, onset, peak):
    """72 h precursor build-up, then a 96 h active outbreak."""
    a, b = max(onset - 3 * DAY, 0), min(onset + 4 * DAY, STEPS)
    sev[a:onset] = np.maximum(sev[a:onset], np.linspace(0, peak, onset - a))
    sev[onset:b] = np.maximum(sev[onset:b], peak)

def generate(seed=42, severity=1.0):
    rng = np.random.default_rng(seed)
    hour = (np.arange(STEPS) % DAY) / 4
    diel = np.sin(2 * np.pi * (hour - 9) / 24)          # oxygen minimum near 03:00
    X = np.zeros((PONDS, STEPS, 5), np.float32)
    active = np.zeros((PONDS, STEPS), bool)
    for p in range(PONDS):
        sev, decoy = np.zeros(STEPS), np.zeros(STEPS)
        onsets = [int(d * DAY) for d in rng.uniform(8, 112, rng.integers(1, 4))]
        if rng.random() < 0.5:                          # shared monsoon shock, day 60-61
            onsets.append(int((60.5 + rng.random()) * DAY))
        for o in onsets:
            ramp(sev, o, severity * rng.uniform(0.75, 1.15))
            if rng.random() < 0.2:                      # sudden outbreak, no warning signs
                sev[max(o - 3 * DAY, 0):o] = 0
            active[p, o:o + 4 * DAY] = True
        for d in rng.uniform(8, 112, 2):                # rain that causes no outbreak
            ramp(decoy, int(d * DAY), rng.uniform(0.3, 0.7))
        n = lambda s: rng.normal(0, s, STEPS)
        X[p] = np.stack([
            np.clip(6.2 + 1.3 * diel - 2.8 * sev - 1.0 * decoy + n(.3), .5, 10),
            29 + 1.5 * diel + .4 * sev + n(.3),
            7.9 + .2 * diel - .3 * sev + n(.06),
            np.clip(21 - 7 * sev - 6 * decoy + n(.9), 1, 35),
            np.clip(.08 + .35 * sev + .05 * decoy + n(.03), 0, 2)], axis=1)
    return X, active
