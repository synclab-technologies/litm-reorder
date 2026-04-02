# litm-reorder

Lost-in-the-Middle sandwich reordering (Liu et al., 2023) for LLM context windows. Places the most relevant items at the **beginning** and **end** of the context, pushing the least relevant to the centre — where LLM attention is weakest.

Zero dependencies. Pure Python.

## Installation

```bash
pip install git+https://github.com/synclab-technologies/litm-reorder.git
```

## Quick start

```python
from litm_reorder import sandwich_reorder

# Items sorted by descending relevance (best first)
chunks = ["best", "2nd", "3rd", "4th", "5th", "6th"]

reordered = sandwich_reorder(chunks)
# → ['best', '3rd', '5th', '6th', '4th', '2nd']
#    ^^^^^ edges: most relevant     ^^^^^ edges: 2nd most relevant
#                  ^^^^^ middle: least relevant
```

## How it works

LLMs extract information better from the **start** and **end** of their context window. The middle (~positions 40-60%) is an attention dead zone (Liu et al., 2023).

Given N items sorted by descending relevance `[0, 1, 2, …, N-1]`:

```
Position:  [0]  [1]  [2]  …  [mid]  …  [N-2] [N-1]
Rank:       0    2    4   …   worst …    3     1
            ↑ best                              ↑ 2nd best
```

- **Start** → even ranks (0, 2, 4, …) — best, 3rd, 5th…
- **End** → odd ranks (1, 3, 5, …) reversed — 2nd, 4th, 6th…
- **Middle** → the weakest items from both groups meet at the centre

The algorithm is O(N) — a single pass over the input.

## When to use

Place `sandwich_reorder` as the **last step** before passing chunks to the LLM, after all scoring and filtering is done. The function expects items pre-sorted by relevance (best first).

```python
# Typical RAG pipeline
scored_chunks = cross_encoder.rerank(query, chunks)  # best first
filtered = [c for c in scored_chunks if c.score > threshold]
context = sandwich_reorder(filtered)  # edges = most relevant
answer = llm.generate(query, context)
```

## References

- Liu, N., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2023). *Lost in the Middle: How Language Models Use Long Contexts*. arXiv:2307.03172.

## License

MIT
