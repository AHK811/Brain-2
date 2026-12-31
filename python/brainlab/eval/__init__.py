__all__ = ["generate", "keep_top_k", "keep_top_p", "measure"]


def __getattr__(name: str):
    if name in {"generate", "keep_top_k", "keep_top_p"}:
        from brainlab.eval.generate import generate, keep_top_k, keep_top_p

        exports = {
            "generate": generate,
            "keep_top_k": keep_top_k,
            "keep_top_p": keep_top_p,
        }
        globals().update(exports)
        return exports[name]
    if name == "measure":
        from brainlab.eval.perplexity import measure

        globals()[name] = measure
        return measure
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
