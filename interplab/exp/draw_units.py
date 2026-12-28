"""Cards into draw units for a one-screen study: rows of one draw number travel together and share a seed, so a cut run loses every card alike."""
from interplab.common.seeds import rng


def draw_units(cases, seed, prefix, *, size=50, max_new_tokens=4096, temperature=0.6, op="generate_vllm"):
    """`cases`: dicts with `case_id`, `draws` and `messages`. A row's id is `<case_id>-d<NN>` and its seed `seed + NN`. `op`: the op that writes
    the replies; `generate_vllm` is one a project registers itself, the package's own is `draw`."""
    groups = {}
    for case in cases:
        for draw in range(case["draws"]):
            groups.setdefault(draw, []).append(dict(id=f"{case['case_id']}-d{draw:02d}", messages=case["messages"]))
    order = []
    for draw in sorted(groups):
        rows = [dict(row, seed=seed + draw) for row in groups[draw]]
        rng(seed, "rows", draw).shuffle(rows)
        order += rows
    return [dict(unit_id=f"{prefix}-u{i // size:02d}", op=op, args=dict(max_new_tokens=max_new_tokens, temperature=temperature, rows=order[i:i + size]))
            for i in range(0, len(order), size)]
