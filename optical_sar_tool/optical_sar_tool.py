"""
The callable tool this whole project builds toward — drop-in for the
"Optical-SAR tool" box in the SatQuery AI agent controller diagram.

    optical_sar_analyze(optical_img_path, sar_img_path, query) -> dict

Loads GeoChat-7B + the trained LoRA adapter + FusionAdapter (from
train_adapter_lora.py's output), runs one optical/SAR pair + natural-language
query through it, and returns a structured, evidence-grounded result.

Output shape:
    {
        "answer": str,                  # free-text generated response
        "detected_classes": [str, ...], # best-effort keyword match against
                                         # the 19-class BigEarthNet nomenclature
                                         # found in `answer` — NOT a calibrated
                                         # classifier; see module note below
        "confidence": float,            # 0-1, mean token log-prob of the
                                         # generated answer rescaled — a
                                         # generation-confidence PROXY, not a
                                         # calibrated per-class probability
                                         # (this model is generative, not a
                                         # discrete classifier — see project
                                         # discussion on why that tradeoff was
                                         # chosen over a fixed-taxonomy head)
        "query": str,
    }

NOTE on `detected_classes`: since this tool is now a generative VLM rather
than a fixed 19-class classifier, "detected classes" is inherently a
best-effort text-parse of the model's free-form answer, not a guaranteed-
complete or independently-calibrated multi-label prediction. If the agent
controller specifically needs the latter (e.g. for the auditable execution
trace's structured confidence-per-class), consider also running the
BIFOLD off-the-shelf resnet50-all-v0.1.1 classifier discussed earlier as a
second, cheap, structured-output pass and merging both — this tool does not
do that automatically.
"""
from __future__ import annotations

import math

import torch

from data.preprocessing import load_and_preprocess_pair
from models.geochat_wrapper import load_finetuned_optical_sar_geochat, IMAGE_TOKEN_INDEX
from models.multimodal_merge import merge_text_and_vision

# Official BigEarthNet 19-class nomenclature (Sumbul et al. / reBEN). Used
# only for best-effort keyword-matching against generated text — double
# check against https://arxiv.org/abs/2407.03653 if exact wording matters
# for your evaluation.
BIGEARTHNET_19_CLASSES = [
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
]

_MODEL_CACHE: dict = {}


def _get_model(
    lora_adapter_dir: str,
    fusion_adapter_ckpt: str,
    decur_checkpoint_path: str,
    geochat_repo: str,
    norm_stats_path: str,
    load_in_4bit: bool,
    use_cross_attention: bool = False,
    tower_layer4_ckpt: str | None = None,
):
    """Loads and caches the model at process scope — avoid reloading a 7B
    model + towers on every call."""
    cache_key = (lora_adapter_dir, fusion_adapter_ckpt, decur_checkpoint_path)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model, tokenizer, dual_tower, fusion_adapter = load_finetuned_optical_sar_geochat(
        lora_adapter_dir=lora_adapter_dir,
        fusion_adapter_ckpt=fusion_adapter_ckpt,
        decur_checkpoint_path=decur_checkpoint_path,
        geochat_repo_or_path=geochat_repo,
        load_in_4bit=load_in_4bit,
        use_cross_attention=use_cross_attention,
        tower_layer4_ckpt=tower_layer4_ckpt,
    )

    result = (model, tokenizer, dual_tower, fusion_adapter, norm_stats_path)
    _MODEL_CACHE[cache_key] = result
    return result


def _extract_detected_classes(answer: str) -> list[str]:
    found = []
    lower = answer.lower()
    for cls in BIGEARTHNET_19_CLASSES:
        if cls.lower() in lower:
            found.append(cls)
    return found


def _generation_confidence(scores: list[torch.Tensor], generated_ids: torch.Tensor) -> float:
    """
    Mean token probability of the generated sequence under the model, mapped
    to [0,1]. This is a generation-confidence PROXY (higher = model was less
    "surprised" by its own output), not a calibrated classification
    probability — document this distinction if it's surfaced to end users or
    fed into the agent controller's confidence aggregation.
    """
    if not scores:
        return 0.0
    log_probs = []
    for step_logits, token_id in zip(scores, generated_ids):
        step_log_probs = torch.log_softmax(step_logits.float(), dim=-1)
        log_probs.append(step_log_probs[0, token_id].item())
    mean_log_prob = sum(log_probs) / len(log_probs)
    return float(math.exp(mean_log_prob))  # geometric-mean token probability, already in [0,1]


def optical_sar_analyze(
    optical_img_path: str,
    sar_img_path: str,
    query: str,
    *,
    lora_adapter_dir: str = "./runs/adapter_lora/final/lora_adapter",
    fusion_adapter_ckpt: str = "./runs/adapter_lora/final/fusion_adapter.pt",
    decur_checkpoint_path: str = "./checkpoints/rn50_ssl4eo-s12_joint_decur_ep100.pth",
    geochat_repo: str = "MBZUAI/geochat-7B",
    norm_stats_path: str = "./configs/norm_stats.yaml",
    sar_already_db: bool = False,
    load_in_4bit: bool = True,
    max_new_tokens: int = 128,
    use_cross_attention: bool = False,
    tower_layer4_ckpt: str | None = None,
) -> dict:
    """See module docstring for the exact return shape."""
    model, tokenizer, dual_tower, fusion_adapter, _ = _get_model(
        lora_adapter_dir, fusion_adapter_ckpt, decur_checkpoint_path,
        geochat_repo, norm_stats_path, load_in_4bit,
        use_cross_attention=use_cross_attention,
        tower_layer4_ckpt=tower_layer4_ckpt,
    )
    device = next(model.parameters()).device

    optical, sar = load_and_preprocess_pair(
        optical_img_path, sar_img_path, norm_stats_path, sar_already_db=sar_already_db
    )
    tower_dtype = next(dual_tower.parameters()).dtype  # float32 (frozen towers)
    s1 = sar.unsqueeze(0).to(device, dtype=tower_dtype)
    s2 = optical.unsqueeze(0).to(device, dtype=tower_dtype)

    prompt = f"USER: <image>\n{query} ASSISTANT:"
    try:
        from geochat.mm_utils import tokenizer_image_token
        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(device)
    except ImportError as e:
        raise ImportError(
            "GeoChat not importable — see models/geochat_wrapper.py module "
            "docstring for setup (clone + `cd GeoChat && pip install -e .`)."
        ) from e

    with torch.no_grad():
        tower_out = dual_tower(s1=s1, s2=s2)
        vision_tokens = fusion_adapter(s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"])
        merged = merge_text_and_vision(model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX)
        attn_mask = torch.ones(merged["inputs_embeds"].shape[:2], dtype=torch.long, device=device)

        gen_out = model.generate(
            inputs_embeds=merged["inputs_embeds"],
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.2,  # penalizes repeated tokens to stop generation loops
            output_scores=True,
            return_dict_in_generate=True,
        )
    # When generate() is called with inputs_embeds (no input_ids), HF returns
    # `sequences` containing ONLY the newly generated tokens — there's no
    # original input token ids to prepend, unlike input_ids-based generate.
    # This differs from the input_ids-based slicing scripts/smoke_test used
    # historically; confirm against your installed transformers version if
    # `answer` comes back empty or looks truncated.
    generated_ids = gen_out.sequences[0]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    confidence = _generation_confidence(list(gen_out.scores), generated_ids)

    return {
        "answer": answer,
        "detected_classes": _extract_detected_classes(answer),
        "confidence": confidence,
        "query": query,
    }
