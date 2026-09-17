"""
Loads GeoChat-7B (package name `geochat`, a fork of LLaVA-v1.5 on a
Vicuna-7B base) and attaches LoRA to its LLM. The vision path is NOT
monkeypatched into GeoChat's own vision_tower/mm_projector slots — an
earlier version of this file tried that, but checking GeoChat's actual
source (geochat/model/geochat_arch.py::prepare_inputs_labels_for_multimodal)
showed it does shape/type checks on `images` (e.g. `images.ndim == 5`,
list-vs-tensor handling) before ever calling the vision tower, which would
crash on our dict-based {"s1":..., "s2":...} input before reaching a shim.

Instead: models/multimodal_merge.py builds `inputs_embeds` directly (text
embeddings with our fused SSL4EO tokens spliced in at the <image>
placeholder), and callers pass `inputs_embeds=` to the model instead of
`input_ids=` + `images=` — bypassing GeoChat's own multimodal merge code
entirely rather than trying to trick it. See train_adapter_lora.py and
optical_sar_tool.py for the actual forward/generate call sites.

Verified against GeoChat's real source (not just docs, unlike the first
pass at this file):
  - package is `geochat`, not `llava` — clone + `cd GeoChat && pip install -e .`
  - model class: geochat.model.GeoChatLlamaForCausalLM
  - geochat.constants.IMAGE_TOKEN_INDEX == -200
  - geochat.mm_utils.tokenizer_image_token(prompt, tokenizer, image_token_index, return_tensors)
  - model.get_model() -> GeoChatLlamaModel (confirmed present on
    GeoChatLlamaForCausalLM directly)
Still NOT verified by execution (no GPU in the build environment) —
scripts/smoke_test_geochat_shim.py checks all of this end-to-end before you
commit to a real training run.
"""
from __future__ import annotations

import logging

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from models.ssl4eo_towers import SSL4EODualTower
from models.fusion_adapter import FusionAdapter

logger = logging.getLogger(__name__)

GEOCHAT_HF_REPO = "MBZUAI/geochat-7B"
LLM_HIDDEN_DIM = 4096  # Vicuna-7B hidden size
IMAGE_TOKEN_INDEX = -200  # geochat.constants.IMAGE_TOKEN_INDEX, duplicated here
                           # so callers that only need the int don't have to
                           # import the geochat package themselves

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def _build_base_model_and_fusion(
    decur_checkpoint_path: str,
    geochat_repo_or_path: str,
    modality_dropout_p: float,
    load_in_4bit: bool,
    device_map: str,
    unfreeze_layer4: bool = False,
    use_cross_attention: bool = False,
):
    """
    Loads the raw GeoChat model (NOT yet LoRA-wrapped) plus our frozen
    SSL4EODualTower + trainable FusionAdapter as SEPARATE objects — no
    monkeypatching of GeoChat's own modules (see module docstring). Shared
    by both load_geochat_with_ssl4eo_vision (training: fresh LoRA) and
    load_finetuned_optical_sar_geochat (inference: trained LoRA) below — do
    not call PeftModel.from_pretrained or get_peft_model on an
    already-PEFT-wrapped model twice; each entry point starts fresh from
    this raw base exactly once.
    """
    try:
        from geochat.model import GeoChatLlamaForCausalLM
        from transformers import AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "Could not import GeoChat's model code. Clone and install it "
            "first, from INSIDE the cloned directory (a relative path like "
            "`pip install -e ./GeoChat` from outside it can fail with "
            "\"not a valid editable requirement\" depending on your pip/OS):\n"
            "  git clone https://github.com/mbzuai-oryx/GeoChat\n"
            "  cd GeoChat && pip install -e . && cd ..\n"
            "See models/geochat_wrapper.py module docstring."
        ) from e

    quantization_kwargs = {}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        quantization_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    # With 4-bit quantization + newer accelerate/bitsandbytes, dispatch_model
    # calls model.to(device) which bitsandbytes >= 0.43 rejects with ValueError.
    # Patch it in BOTH accelerate.big_modeling AND transformers.modeling_utils
    # (the latter imports dispatch_model into its own namespace at import time).
    _patched_refs = {}
    if load_in_4bit:
        import accelerate.big_modeling as _abm
        import transformers.modeling_utils as _tmu
        _orig_dispatch = _abm.dispatch_model
        def _safe_dispatch(model, device_map, **kw):
            _orig_to = model.to
            def _noop_to(*a, **k):
                try:
                    return _orig_to(*a, **k)
                except ValueError:
                    return model
            model.to = _noop_to
            try:
                return _orig_dispatch(model, device_map, **kw)
            finally:
                model.to = _orig_to
        _abm.dispatch_model = _safe_dispatch
        _tmu.dispatch_model = _safe_dispatch
        _patched_refs = {"abm": (_abm, _orig_dispatch), "tmu": (_tmu, _orig_dispatch)}

    logger.info("Loading base GeoChat model from %s ...", geochat_repo_or_path)
    model = GeoChatLlamaForCausalLM.from_pretrained(
        geochat_repo_or_path,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        **quantization_kwargs,
    )

    # Restore original dispatch_model
    for mod, orig in _patched_refs.values():
        mod.dispatch_model = orig

    # The .to() no-op may have left non-quantized buffers (e.g. rotary
    # embeddings) on CPU. Move them to the correct device.
    if load_in_4bit:
        target_device = next(model.parameters()).device
        for buf_name, buf in model.named_buffers():
            if buf.device != target_device:
                buf.data = buf.data.to(target_device)
    tokenizer = AutoTokenizer.from_pretrained(geochat_repo_or_path)

    dual_tower = SSL4EODualTower(
        decur_checkpoint_path, freeze=True, unfreeze_layer4=unfreeze_layer4
    )
    fusion_adapter = FusionAdapter(
        tower_dim=2048,
        proj_hidden_dim=4096,
        llm_dim=LLM_HIDDEN_DIM,
        modality_dropout_p=modality_dropout_p,
        use_cross_attention=use_cross_attention,
    )
    # NOTE: we deliberately do NOT touch model.get_model().vision_tower or
    # .mm_projector — GeoChat's own vision path is simply unused by this
    # tool. dual_tower/fusion_adapter are returned separately and driven
    # explicitly via models/multimodal_merge.py instead.

    return model, tokenizer, dual_tower, fusion_adapter


def load_geochat_with_ssl4eo_vision(
    decur_checkpoint_path: str,
    geochat_repo_or_path: str = GEOCHAT_HF_REPO,
    lora_r: int = 64,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    modality_dropout_p: float = 0.15,
    load_in_4bit: bool = True,
    device_map: str = "auto",
    unfreeze_layer4: bool = False,
    use_cross_attention: bool = False,
):
    """
    TRAINING entry point. Returns (model, tokenizer, dual_tower,
    fusion_adapter) where `model` is GeoChat's LLM wrapped with a FRESH,
    randomly-initialized LoRA adapter. dual_tower is frozen (returned mainly
    so callers can `.to(device)` it); fusion_adapter is trainable and needs
    to be in your optimizer's param group alongside the LoRA params (peft's
    get_peft_model only marks LoRA params trainable by default — see
    train_adapter_lora.py for wiring both, and models/multimodal_merge.py
    for how their combined output actually reaches the model).

    For an already-trained adapter at inference time, use
    load_finetuned_optical_sar_geochat instead of calling this and then
    PeftModel.from_pretrained on the result — that stacks a second PEFT
    wrapper on top of the first fresh one instead of replacing it.
    """
    model, tokenizer, dual_tower, fusion_adapter = _build_base_model_and_fusion(
        decur_checkpoint_path, geochat_repo_or_path, modality_dropout_p,
        load_in_4bit, device_map,
        unfreeze_layer4=unfreeze_layer4,
        use_cross_attention=use_cross_attention,
    )
    if load_in_4bit:
        # Required for QLoRA correctness: casts norm layers to fp32, makes
        # the (frozen, quantized) base model's output embeddings require
        # grad so gradient checkpointing can flow through them, and enables
        # input-gradient hooks gradient checkpointing needs. Skipping this
        # is a common source of "loss doesn't decrease" or OOM with 4-bit +
        # LoRA + gradient checkpointing together — do not remove.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False  # incompatible with gradient checkpointing
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=DEFAULT_LORA_TARGET_MODULES,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer, dual_tower, fusion_adapter


def load_finetuned_optical_sar_geochat(
    lora_adapter_dir: str,
    fusion_adapter_ckpt: str,
    decur_checkpoint_path: str,
    geochat_repo_or_path: str = GEOCHAT_HF_REPO,
    load_in_4bit: bool = True,
    device_map: str = "auto",
    use_cross_attention: bool = False,
    tower_layer4_ckpt: str | None = None,
):
    """
    INFERENCE entry point (used by optical_sar_tool.py). Builds the same raw
    base model as load_geochat_with_ssl4eo_vision, then loads your TRAINED
    LoRA weights from `lora_adapter_dir` (peft's save_pretrained output) and
    your trained FusionAdapter weights from `fusion_adapter_ckpt` (a plain
    state_dict saved by train_adapter_lora.py). Returns (model, tokenizer,
    dual_tower, fusion_adapter), model in eval mode with modality dropout
    disabled.
    """
    from peft import PeftModel

    model, tokenizer, dual_tower, fusion_adapter = _build_base_model_and_fusion(
        decur_checkpoint_path, geochat_repo_or_path, modality_dropout_p=0.0,
        load_in_4bit=load_in_4bit, device_map=device_map,
        use_cross_attention=use_cross_attention,
    )
    model = PeftModel.from_pretrained(model, lora_adapter_dir, is_trainable=False)
    fusion_adapter.load_state_dict(torch.load(fusion_adapter_ckpt, map_location="cpu", weights_only=True))
    # Load trained tower layer4 weights if they were unfrozen during training
    if tower_layer4_ckpt is not None:
        layer4_state = torch.load(tower_layer4_ckpt, map_location="cpu", weights_only=True)
        for name, param in dual_tower.named_parameters():
            if name in layer4_state:
                param.data.copy_(layer4_state[name])
        logger.info("Loaded %d trained tower layer4 params from %s",
                     len(layer4_state), tower_layer4_ckpt)
    device = next(model.parameters()).device
    try:
        dual_tower.to(device)
        fusion_adapter.to(device)
    except ValueError:
        # bitsandbytes 4-bit models don't support .to() — already on correct device
        pass
    fusion_adapter.eval()
    model.eval()
    return model, tokenizer, dual_tower, fusion_adapter
