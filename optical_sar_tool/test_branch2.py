"""Quick inference test for Branch 2 (S2-only VQA/captioning)."""
import torch
from models.geochat_wrapper import load_finetuned_optical_sar_geochat, IMAGE_TOKEN_INDEX
from models.multimodal_merge import merge_text_and_vision
from data.bigearthnet_s2_vqa_dataset import BigEarthNetS2VQADataset
from geochat.mm_utils import tokenizer_image_token

print("Loading model (4-bit)...")
model, tokenizer, dual_tower, fusion_adapter = load_finetuned_optical_sar_geochat(
    lora_adapter_dir="runs/s2_vqa/final/lora_adapter",
    fusion_adapter_ckpt="runs/s2_vqa/final/fusion_adapter.pt",
    decur_checkpoint_path="checkpoints/rn50_ssl4eo-s12_joint_decur_ep100.pth",
    load_in_4bit=True,
    tower_layer4_ckpt="runs/s2_vqa/final/tower_layer4.pt",
)
device = next(model.parameters()).device
print(f"Model on {device}")

ds = BigEarthNetS2VQADataset("data_index/val_s2_vqa.parquet", "real_data/BigEarthNet-S2")
print(f"Val set: {len(ds)} samples")

# Pick one sample of each type
seen = {}
for i in range(len(ds)):
    s = ds[i]
    if s["task_type"] not in seen:
        seen[s["task_type"]] = (i, s)
    if len(seen) == 4:
        break

for task_type, (idx, sample) in seen.items():
    print(f"\n{'='*50}")
    print(f"TYPE: {task_type.upper()}")
    print(f"Q: {sample['question']}")
    print(f"Expected: {sample['answer']}")

    tower_dtype = next(dual_tower.parameters()).dtype
    optical = sample["optical"].unsqueeze(0).to(device, dtype=tower_dtype)
    s1_zeros = torch.zeros(1, 2, 120, 120, device=device, dtype=tower_dtype)
    tower_out = dual_tower(s1=s1_zeros, s2=optical)
    vision_tokens = fusion_adapter(
        s1_tower_out=tower_out["s1"], s2_tower_out=tower_out["s2"]
    )

    prompt = f"USER: <image>\n{sample['question']} ASSISTANT:"
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)
    attn_mask = torch.ones_like(input_ids)
    merged = merge_text_and_vision(
        model, input_ids, vision_tokens, IMAGE_TOKEN_INDEX,
        attention_mask=attn_mask,
    )

    with torch.no_grad():
        out = model.generate(
            inputs_embeds=merged["inputs_embeds"],
            attention_mask=merged["attention_mask"],
            max_new_tokens=128,
            do_sample=False,
        )
    response = tokenizer.decode(out[0], skip_special_tokens=True)
    print(f"Model: {response}")

print("\n\nDone!")
