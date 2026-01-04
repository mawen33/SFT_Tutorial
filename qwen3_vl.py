import os
os.environ["UNSLOTH_DISABLE_AUTO_UPDATES"] = "1"
os.environ["UNSLOTH_STUDIO_DISABLED"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
from unsloth import FastVisionModel  # FastLanguageModel for LLMs
from unsloth.models._utils import get_model_param_count
from transformers import AutoProcessor, AutoTokenizer
import torch
import json
from PIL import Image
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig
import os
from tqdm import tqdm

# os.environ["HF_HUB_OFFLINE"] = "1"        # 禁用联网检查
# os.environ["TRANSFORMERS_OFFLINE"] = "1"
# os.environ["HF_DATASETS_OFFLINE"] = "1"

MODEL_PATH = "/mnt/data/public/models/Qwen3/Qwen3-VL-8B-Instruct"
# DATASET_PATH = "./train_20251120_only_choice.json"
DATASET_PATH = "/mnt/data/sft/tmp/sft_order/data/train_20251120_only_choice.json"

# breakpoint()
model, tokenizer = FastVisionModel.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    load_in_4bit=False,  # Use 4bit to reduce memory use. False for 16bit LoRA.
    attn_implementation="flash_attention_2",
    use_gradient_checkpointing="unsloth",  # True or "unsloth" for long context
    local_files_only=True,
    # max_seq_length=16384,
    # offload_embedding=True
)
# tokenizer.image_processor.max_pixels = 5000*32*32
processor = AutoProcessor.from_pretrained(MODEL_PATH)

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=True,  # False if not finetuning vision layers
    finetune_language_layers=True,  # False if not finetuning language layers
    finetune_attention_modules=True,  # False if not finetuning attention layers
    finetune_mlp_modules=True,  # False if not finetuning MLP layers

    r=16,  # The larger, the higher the accuracy, but might overfit
    lora_alpha=16,  # Recommended alpha == r at least
    lora_dropout=0,
    bias="none",
    random_state=3407,
    use_rslora=False,  # We support rank stabilized LoRA
    loftq_config=None,  # And LoftQ
    # target_modules = "all-linear", # Optional now! Can specify a list if needed
)


def convert_to_conversation(data):
    for role in data:
        if role["role"] == "user":
            for info in role["content"]:
                if info["type"] == "image":
                    info["image"] = Image.open(info["image"]).convert("RGB")
    return {"messages": data}


with open(DATASET_PATH, "r") as f:
    dataset = json.load(f)
converted_dataset = [convert_to_conversation(sample) for sample in tqdm(dataset, desc="Loading Datasets: ")]

processor.image_processor.max_pixels = 5000 * 32 * 32
processor.image_processor.min_pixels = 500 * 32 * 32

collator = UnslothVisionDataCollator(
    model,
    tokenizer,
    max_seq_length=50000,
    resize="max"
)
collator2 = UnslothVisionDataCollator(
    model,
    processor
)

# i = 0
# for data in converted_dataset:
#     w, h = data["messages"][0]["content"][1]["image"].size
#     print(w, h)
#     batch = [data]
#     # tokenizer_out = collator(batch)
#     # processor_out = collator2(batch) # data["messages"][0]["content"][1]["image"], return_tensors="pt"
#     # processor_out = processor.image_processor(data["messages"][0]["content"][1]["image"], return_tensors="pt")
#     # print(h//32*w//32, tokenizer_out.pixel_values.shape, processor_out.pixel_values.shape)
#     i+=1
#     if i==100:
#         break

# breakpoint()

FastVisionModel.for_training(model)  # Enable for training!

# 计算总参数与可训练参数
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"总参数: {total_params / 1e9:.2f}B, 可训练参数: {trainable_params / 1e6:.2f}M")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=collator,  # Must use!
    train_dataset=converted_dataset,
    args=SFTConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        warmup_steps=50,
        # warmup_ratio=0.01,
        # max_steps = 30,
        num_train_epochs=3,  # Set this instead of max_steps for full training runs
        learning_rate=2e-4,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",

        seed=3407,
        output_dir="/mnt/data/sft/tmp/sft_order/ck",
        logging_dir="/mnt/data/sft/tmp/sft_order/logs",
        logging_steps=1,
        report_to="tensorboard",  # For Weights and Biases
        save_steps=231,

        # You MUST put the below items for vision finetuning:
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=16384,
    ),
)

trainer.train()
# 只保存lora适配器参数
model.save_pretrained("/mnt/data/sft/tmp/outputs/Qwen3-vl-8B-sft-lora-adapter-unsloth")
tokenizer.save_pretrained("/mnt/data/sft/tmp/outputs/Qwen3-vl-8B-sft-lora-adapter-unsloth")
# breakpoint()

# model.save_pretrained_merged("./det_mix_choice", tokenizer,)