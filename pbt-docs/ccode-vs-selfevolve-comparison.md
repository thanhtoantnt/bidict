# bidict Mutation Testing Results

## Fair Comparison: ccode vs self-evolve

**Overall:** ccode 100.0% (12/12) vs self-evolve 83.3% (10/12) | **Δ: -16.7pp**

### Summary Table

| Metric | ccode | self-evolve | Δ |
|--------|-------|-------------|---|
| **Mutation Score** | **100.0%** | 83.3% | **-16.7pp** |
| Killed | 12/12 | 10/12 | -2 |
| Survived | 0/12 | 2/12 | +2 |
| Timeout | 0 | 0 | — |
| Error | 4 | 0 | -4 |
| Targets | 4 | 4 | same |

### Per-Target Results

| Target | ccode | self-evolve | Δ | Winner |
|--------|-------|-------------|---|--------|
| `MutableBidict.forceput` | 100% (6/6) | 100% (6/6) | 0pp | 🤝 Tie |
| `MutableBidict.pop` | 100% (2/2) | 100% (2/2) | 0pp | 🤝 Tie |
| `MutableBidict.put` | 100% (4/4) | 100% (4/4) | 0pp | 🤝 Tie |
| `MutableBidict.putall` | 100% (4/4) | 50% (2/4) | -50pp | 🏆 ccode |

### Test Suite Details

| | ccode | self-evolve |
|---|-------|-------------|
| **Test files** | 2 files | 1 file |
| | `test_bidict_properties.py` (558 LOC) | `test_pbt_properties.py` (767 LOC) |
| | `test_bidict_advanced_properties.py` (380 LOC) | |
| **Total LOC** | 938 | 767 |
| **Approach** | Separate files for organization | Single comprehensive file with stateful testing |

## Analysis

### What both do well

Both approaches achieve **perfect 100%** on 3/4 targets:
- `MutableBidict.forceput` (6/6 mutants)
- `MutableBidict.pop` (2/2 mutants)
- `MutableBidict.put` (4/4 mutants)

This shows both test suites have strong core properties for basic bidict operations.

### Where ccode wins

**`MutableBidict.putall`:** ccode 100% vs self-evolve 50%
- ccode kills all 4 mutants
- self-evolve misses 2 mutants (50% survival rate)
- This is the only differentiator between the two approaches

### Key Insight

This is a **small but decisive difference**. With only 12 testable mutants total, the 2-mutant gap in `putall` is enough to drop self-evolve's overall score from 100% to 83.3%.

The gap suggests ccode's tests have **more comprehensive coverage of putall edge cases** (likely around atomicity, error handling, or OnDup policy interactions).

## Conclusion

**Winner: ccode (100.0% vs 83.3%)**

Both approaches are highly effective for bidict, achieving 100% on 75% of targets. ccode's advantage comes from stronger `putall` testing, which is a critical bulk-update operation that needs careful property testing.

### Recommendation

Use **ccode's test suite** for bidict due to:
1. Perfect 100% mutation score
2. Better coverage of `putall` edge cases
3. Well-organized split between basic and advanced properties

self-evolve's single-file approach with stateful testing is also strong (83.3%) and could be improved by adding more `putall` scenarios.
