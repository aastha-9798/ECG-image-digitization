"""Standard 12-lead names and the GE-style 3x4 + rhythm-strip printout layout."""
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

# Rows 1-3 of the printout, left to right; each column shows 2.5 s. Row 4 is lead II for the full 10 s.
PANEL_GRID = [
    ['I', 'aVR', 'V1', 'V4'],
    ['II', 'aVL', 'V2', 'V5'],
    ['III', 'aVF', 'V3', 'V6'],
]
PANEL_SECONDS = 2.5
RHYTHM_SECONDS = 10.0
RHYTHM_LEAD = 'II'


def panel_time_window(lead: str) -> tuple[float, float]:
    """Time span (s) of a lead as printed. Lead II is scored over the full rhythm strip."""
    if lead == RHYTHM_LEAD:
        return 0.0, RHYTHM_SECONDS
    for row in PANEL_GRID:
        if lead in row:
            k = row.index(lead)
            return k * PANEL_SECONDS, (k + 1) * PANEL_SECONDS
    raise KeyError(lead)


def n_samples(lead: str, fs: float) -> int:
    """Rows the competition expects for this lead: floor(fs*10) for II, floor(fs*2.5) otherwise."""
    import math
    return math.floor(fs * (RHYTHM_SECONDS if lead == RHYTHM_LEAD else PANEL_SECONDS))
