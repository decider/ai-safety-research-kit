"""Draw units for one study that draws the same way on several models (for example training checkpoints): the engine's install and start, then each model's rows
in its own units, so the draw op loads every model once. Pure: the study passes its rows and model pins."""


def by_model(order, rows_of, model_of, gen, max_new_tokens, temperature, first_rows, unit_rows):
    """`order`: model names, drawn in this order. `rows_of(name)`: its draw rows. `model_of(name)`: the unit's `model` pin. A model's first unit holds `first_rows`
    rows (a gate, or the first sign of life after a model change), every later one up to `unit_rows`. The install and start units name the first model.
    The units ask for the op `generate_vllm`, which the project registers itself."""
    def unit(uid, name, **args):
        return dict(unit_id=uid, op="generate_vllm", args=dict(max_new_tokens=max_new_tokens, temperature=temperature, gen=gen, model=model_of(name), **args))

    out = [unit(f"stage-{s}", order[0], stage=s, rows=[]) for s in ("install", "start")]
    for name in order:
        rows = rows_of(name)
        cuts = [rows[:first_rows]] + [rows[i:i + unit_rows] for i in range(first_rows, len(rows), unit_rows)]
        out += [unit(f"{name}-u{i:02d}", name, rows=cut) for i, cut in enumerate(cuts)]
    return out
