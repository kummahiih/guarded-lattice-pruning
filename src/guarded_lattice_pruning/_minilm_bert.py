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
    sizes = _dimensions(teacher)
    length = plan.measurement.sequence_length
    if (sizes["intermediate_size"] != plan.budgets.original_width
            or length > sizes["max_position_embeddings"]):
        raise ValueError("plan and teacher dimensions disagree")
    if case.arm == "original":
        if case.width != sizes["intermediate_size"]:
            raise ValueError("wrong original width")
        return teacher, ()

    fits = []
    for i, layer in enumerate(teacher.encoder.layer):
        fit = site_fit(layer.output.dense.weight.detach().numpy(),
                       _moment(teacher, i, calibration, length),
                       _moment(teacher, i, validation, length), plan, case.arm, case.width)
        fits.append(fit)
    return assemble_bert(teacher, fits, case.width), tuple(fits)


def assemble_bert(teacher, fits, width):
    """Apply previously audited fits without touching the teacher."""
    import torch
    from transformers import BertConfig, BertModel

    sizes = _dimensions(teacher)
    ids = retained_ids(tuple(f.retained for f in fits), blocks=sizes["num_hidden_layers"],
                       width=sizes["intermediate_size"])
    if len(ids[0]) != width:
        raise ValueError("stored fits disagree with requested width")
    state = teacher.state_dict()
    for i, fit in enumerate(fits):
        prefix = f"encoder.layer.{i}."
        for field in ("weight", "bias"):
            producer = prefix + "intermediate.dense." + field
            state[producer] = state[producer][list(fit.retained)]
        state[prefix + "output.dense.weight"] = torch.from_numpy(np.copy(fit.weights))
    sizes["intermediate_size"] = width
    with torch.random.fork_rng(devices=[]):
        compact = BertModel(BertConfig(**sizes, attn_implementation="eager"))
    compact.load_state_dict(state, strict=True)
    return compact.eval()
