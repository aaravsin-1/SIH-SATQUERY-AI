"""
Loads Qwen2.5-7B-Instruct and attaches LoRA for classification training.
Parallel to geochat_wrapper.py — same DeCUR towers + FusionAdapter, better LLM.

No dependency on the geochat package. Uses standard HuggingFace transformers.

Architecture: DeCUR ResNet-50 dual towers (frozen) → FusionAdapter (2048→3584)
→ Qwen2.5-7B-Instruct with LoRA → text output.
"""
from __future__ import annotations

import logging

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

from models.ssl4eo_towers import SSL4EODualTower
from models.fusion_adapter import FusionAdapter

logger = logging.getLogger(__name__)

QWEN_HF_REPO = "Qwen/Qwen2.5-7B-Instruct"
IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_INDEX = -200  # sentinel value replaced by vision tokens in multimodal_merge

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

SYSTEM_PROMPT = (
    "You are a remote sensing expert analyzing satellite imagery for land cover "
    "classification. Identify and list only the land cover classes you can confirm "
    "from the image. Use the standard BigEarthNet nomenclature."
)


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX,
                          return_tensors=None):
    """Tokenize prompt, replacing <image> with image_token_index sentinel.

    Same interface as geochat.mm_utils.tokenizer_image_token so callers
    (multimodal_merge, training, evaluation) don't need to know the backend.
    """
    parts = prompt.split(IMAGE_TOKEN)
    token_chunks = []
    for i, part in enumerate(parts):
        if part:
            tokens = tokenizer.encode(part, add_special_tokens=False)
            token_chunks.extend(tokens)
        if i < len(parts) - 1:
            token_chunks.append(image_token_index)

    if return_tensors == "pt":
        return torch.tensor(token_chunks, dtype=torch.long)
    return token_chunks


def format_training_example(question: str, answer: str) -> tuple[str, str]:
    """Build Qwen2.5 chat-formatted prompt with <image> placeholder.

    Returns (prompt_prefix, full_text) where:
      prompt_prefix = everything up to where the assistant response starts
      full_text = prompt_prefix + answer + end token
    Label masking sets -100 on prompt_prefix tokens.
    """
    prompt_prefix = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<image>\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    full_text = prompt_prefix + answer + "<|im_end|>"
    return prompt_prefix, full_text


def format_inference_prompt(question: str) -> str:
    """Build inference prompt (no answer part)."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<image>\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _build_base_model_and_fusion(
    decur_checkpoint_path: str,
    qwen_model: str,
    modality_dropout_p: float,
    load_in_4bit: bool,
    device_map: str,
    unfreeze_layer4: bool = False,
    use_cross_attention: bool = False,
):
    """Load raw Qwen2.5 model (not LoRA-wrapped) + DeCUR towers + FusionAdapter."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant_kwargs = {}
    if load_in_4bit:
        quant_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    logger.info("Loading Qwen2.5 model from %s ...", qwen_model)
    model = AutoModelForCausalLM.from_pretrained(
        qwen_model,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",  # safer for 4-bit on Windows
        **quant_kwargs,
    )
    tokenizer = AutoTokenizer.from_pretrained(qwen_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm_dim = model.config.hidden_size  # 3584 for Qwen2.5-7B
    logger.info("LLM hidden_size = %d", llm_dim)

    dual_tower = SSL4EODualTower(
        decur_checkpoint_path, freeze=True, unfreeze_layer4=unfreeze_layer4
    )
    fusion_adapter = FusionAdapter(
        tower_dim=2048,
        proj_hidden_dim=llm_dim,
        llm_dim=llm_dim,
        modality_dropout_p=modality_dropout_p,
        use_cross_attention=use_cross_attention,
    )

    return model, tokenizer, dual_tower, fusion_adapter


def load_qwen_with_ssl4eo_vision(
    decur_checkpoint_path: str,
    qwen_model: str = QWEN_HF_REPO,
    lora_r: int = 64,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    modality_dropout_p: float = 0.15,
    load_in_4bit: bool = True,
    device_map: str = "auto",
    unfreeze_layer4: bool = False,
    use_cross_attention: bool = False,
):
    """TRAINING entry point. Returns (model, tokenizer, dual_tower, fusion_adapter)
    where model has fresh LoRA attached."""
    model, tokenizer, dual_tower, fusion_adapter = _build_base_model_and_fusion(
        decur_checkpoint_path, qwen_model, modality_dropout_p,
        load_in_4bit, device_map,
        unfreeze_layer4=unfreeze_layer4,
        use_cross_attention=use_cross_attention,
    )
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    # Always enable gradient checkpointing to save VRAM with larger batches
    model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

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


def load_finetuned_qwen(
    lora_adapter_dir: str,
    fusion_adapter_ckpt: str,
    decur_checkpoint_path: str,
    qwen_model: str = QWEN_HF_REPO,
    load_in_4bit: bool = True,
    device_map: str = "auto",
    use_cross_attention: bool = False,
    tower_layer4_ckpt: str | None = None,
):
    """INFERENCE entry point. Loads trained LoRA + FusionAdapter weights."""
    model, tokenizer, dual_tower, fusion_adapter = _build_base_model_and_fusion(
        decur_checkpoint_path, qwen_model, modality_dropout_p=0.0,
        load_in_4bit=load_in_4bit, device_map=device_map,
        use_cross_attention=use_cross_attention,
    )
    model = PeftModel.from_pretrained(model, lora_adapter_dir, is_trainable=False)
    fusion_adapter.load_state_dict(
        torch.load(fusion_adapter_ckpt, map_location="cpu", weights_only=True)
    )
    if tower_layer4_ckpt is not None:
        layer4_state = torch.load(tower_layer4_ckpt, map_location="cpu", weights_only=True)
        for name, param in dual_tower.named_parameters():
            if name in layer4_state:
                param.data.copy_(layer4_state[name])
        logger.info("Loaded %d trained tower layer4 params", len(layer4_state))

    device = next(model.parameters()).device
    dual_tower.to(device)
    fusion_adapter.to(device)
    fusion_adapter.eval()
    model.eval()
    return model, tokenizer, dual_tower, fusion_adapter
