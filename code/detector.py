"""Step 2: the detector. It learns only what 'healthy' looks like."""
import numpy as np


class HealthyDistance:
    def fit(self, train, calibration):
        """Learn mean and spread from healthy training windows, threshold from separate healthy recordings."""
        self.mean, self.std = train.mean(), train.std()
        self.threshold = np.percentile(self.score(calibration), 99)
        return self

    def score(self, windows):
        """Average distance from healthy, in standard deviations (about 1 for healthy data)."""
        z = (windows - self.mean) / self.std
        return np.sqrt((z ** 2).mean(axis=1))


def one_decision_per_recording(table, scores, threshold):
    """Median window score of each recording, then compare with the threshold."""
    keys = ["file", "bearing", "condition"]
    rec = table[keys].assign(score=scores).groupby(keys, as_index=False).score.median()
    rec["ratio"] = rec.score / threshold       # above 1 = alarm
    rec["alarm"] = rec.ratio > 1
    return rec
