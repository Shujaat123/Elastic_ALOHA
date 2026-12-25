"""Fixed seeds for the calibrated elastic source benchmark."""

CALIBRATION_SEED = 91827
TRIAL_BASE = 20260825
NOISE_OFFSET = 99


def mask_seed(rate, trial):
    """Return the original seed for a fractional rate and one-based trial."""
    return TRIAL_BASE + round(rate * 10000) + trial - 1
