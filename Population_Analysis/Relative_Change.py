"""Calculate percentage change between two means and its approximate SEM."""
import math


def relative_change(mean1, sem1, mean2, sem2, r=0.0):
    """Return signed percentage change and propagated SEM (percentage points).

    r is the correlation between mean estimates (default 0, assuming
    independence). For paired observations, supply the correlation
    at the appropriate sampling level.
    """
    if not all(math.isfinite(x) for x in (mean1, sem1, mean2, sem2)):
        raise ValueError("Means and SEMs must be finite.")
    if mean1 == 0:
        raise ValueError("Percentage change is undefined at zero baseline.")
    if sem1 < 0 or sem2 < 0:
        raise ValueError("SEMs cannot be negative.")

    change = 100 * (mean2 - mean1) / mean1
    if not -1 <= r <= 1:
        raise ValueError("Correlation must be between -1 and 1.")

    # First-order propagation of uncertainty for mean2 / mean1.
    a = sem2 / mean1
    b = mean2 * sem1 / mean1**2
    sem = 100 * math.sqrt(max(0.0, a**2 + b**2 - 2 * r * a * b))
    print(f"Relative change: {change:+.2f} ± {sem:.2f}% (r = {r:g})")
    if r == 0:
        print("SEM assumes independent mean estimates.")
    return change, sem


if __name__ == "__main__":
    # Edit the values below and run the script.
    # Format: relative_change(mean1, sem1, mean2, sem2, r=0)
    relative_change(-0.81, 0.07, -0.27, 0.04, r=0)
