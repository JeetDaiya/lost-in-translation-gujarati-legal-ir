"""Holm correction for a list of p-values (standard library only).

holm_adjust(ps) returns the Holm-adjusted p-values in the same order. A test counts as significant at the 0.05
level after correction when its adjusted p is below 0.05. Holm is valid however the tests depend on each other.

How it works: sort the p-values smallest first; multiply the k-th smallest (k = 0, 1, ...) by (m - k), where m is
the number of tests; then make the sequence non-decreasing (a later test can never look more significant than an
earlier one) and cap at 1.
"""


def holm_adjust(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adjusted, running = [0.0] * m, 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * ps[i]))
        adjusted[i] = running
    return adjusted


if __name__ == "__main__":  # the worked example from docs/glossary.md
    ps = [0.001, 0.01, 0.02, 0.30]
    out = holm_adjust(ps)
    print(ps, "->", [round(x, 4) for x in out])
    assert [round(x, 4) for x in out] == [0.004, 0.03, 0.04, 0.3]
