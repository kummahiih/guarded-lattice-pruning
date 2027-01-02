"""Use frozen CPU BERT activations for a matched export. No artifact loading."""

import numpy as np

from ._minilm_site import site_fit
from .bert_adapter import _dimensions, retained_ids
from .numpy_backend import calibration_moment


def _moment(model, index, examples, length):
    """Stream valid rows at one teacher site, including both special tokens."""
    import torch

    consumer = model.encoder.layer[index].output.dense
    captured = []
    handle = consumer.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach())
    )

    def rows():
        for ids in examples:
            if not 0 < len(ids) <= length:
                raise ValueError("invalid unpadded sequence length")
            tokens = torch.tensor([ids + (0,) * (length - len(ids))])
            mask = tokens.ne(0)
            model(input_ids=tokens, attention_mask=mask.long())
            if len(captured) != 1:
                raise ValueError("expected one consumer call per example")
            yield captured.pop()[mask].numpy()

    try:
        with torch.no_grad():
            return calibration_moment(rows()).raw
    finally:
        handle.remove()


def prepare_bert(teacher, plan, case, calibration, validation):
    """Build one stock model using the actual cast-audited columns at every site."""
    import torch
    from transformers import BertConfig, BertModel

    sizes = _dimensions(teacher)
    length = plan.measurement.sequence_length
    if (sizes["intermediate_size"] != plan.budgets.original_width
            or length > sizes["max_position_embeddings"]):
        raise ValueError("plan and teacher dimensions disagree")
    if case.arm == "original":
        if case.width != sizes["intermediate_size"]:
            raise ValueError("wrong original width")
        return teacher, ()

    # Rebind entries in a shallow state dictionary. Later sites always see
    # the original teacher, including when a previous site fell back.
    state = teacher.state_dict()
    fits = []
    for i in range(sizes["num_hidden_layers"]):
        prefix = f"encoder.layer.{i}."
        key = prefix + "output.dense.weight"
        fit = site_fit(state[key].numpy(), _moment(teacher, i, calibration, length),
                       _moment(teacher, i, validation, length), plan, case.arm, case.width)
        fits.append(fit)
        for field in ("weight", "bias"):
            producer = prefix + "intermediate.dense." + field
            state[producer] = state[producer][list(fit.retained)]
        state[key] = torch.from_numpy(np.copy(fit.weights))

    retained_ids(tuple(f.retained for f in fits), blocks=sizes["num_hidden_layers"],
                 width=sizes["intermediate_size"])
    sizes["intermediate_size"] = case.width
    with torch.random.fork_rng(devices=[]):
        compact = BertModel(BertConfig(**sizes, attn_implementation="eager"))
    compact.load_state_dict(state, strict=True)
    return compact.eval(), tuple(fits)
