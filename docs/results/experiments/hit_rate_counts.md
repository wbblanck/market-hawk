# Pick counts for the Hugging Face review tests

Wins, losses, exact (Clopper-Pearson) 95% interval, one-sided exact binomial p-value against the 52.38% break-even, and ROI at -110 for picks with |prediction - line| >= 1.5 (pushes dropped), 2015-2024. Line = nflverse spread_line / total_line. Descriptive; the pre-registered decisions are in the per-test files.

| model | target | bets | wins | losses | hit_rate | ci95_exact | p_vs_break_even | roi_at_-110 |
|---|---|---|---|---|---|---|---|---|
| ridge_v3_qbh (QB test) | margin | 1547 | 795 | 752 | 0.5139 | [0.489, 0.539] | 0.7897 | -0.0189 |
| ridge_v3_qbh (QB test) | total | 1533 | 775 | 758 | 0.5055 | [0.480, 0.531] | 0.9274 | -0.0349 |
| tabpfn_v2 | margin | 1547 | 779 | 768 | 0.5036 | [0.478, 0.529] | 0.9473 | -0.0387 |
| ridge_v3_full_history | margin | 1581 | 810 | 771 | 0.5123 | [0.487, 0.537] | 0.8259 | -0.0219 |
| tabpfn_v2 | total | 1668 | 861 | 807 | 0.5162 | [0.492, 0.540] | 0.7413 | -0.0146 |
| ridge_v3_full_history | total | 1618 | 813 | 805 | 0.5025 | [0.478, 0.527] | 0.9592 | -0.0407 |
| tabpfn_stack | margin | 1537 | 778 | 759 | 0.5062 | [0.481, 0.531] | 0.9205 | -0.0337 |
| tabpfn_resid | margin | 1556 | 792 | 764 | 0.5090 | [0.484, 0.534] | 0.8838 | -0.0283 |
| tabpfn_stack | total | 1620 | 828 | 792 | 0.5111 | [0.486, 0.536] | 0.8526 | -0.0242 |
| tabpfn_resid | total | 1614 | 811 | 803 | 0.5025 | [0.478, 0.527] | 0.9590 | -0.0407 |
