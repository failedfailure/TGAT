"""Model profiles and tied/untied causal LM loader for Phase 2 multi-model replication."""

MODEL_PROFILES = {
    "qwen3-0.6b": {
        "model": "Qwen/Qwen3-0.6B-Base",
        "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "family": "qwen3",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    },
    "smollm2-360m": {
        "model": "HuggingFaceTB/SmolLM2-360M",
        "revision": None,
        "family": "llama",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    },
    "olmo2-1b": {
        "model": "allenai/OLMo-2-0425-1B",
        "revision": None,
        "family": "olmo2",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    },
}


def resolve_profile(profile_or_model, revision=None):
    if profile_or_model in MODEL_PROFILES:
        info = dict(MODEL_PROFILES[profile_or_model])
        if revision is not None:
            info["revision"] = revision
        info["profile"] = profile_or_model
        return info
    return {
        "profile": profile_or_model.replace("/", "__").lower(),
        "model": profile_or_model,
        "revision": revision,
        "family": "custom",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }


def resolve_hf_revision(model_id, revision=None):
    if revision:
        return revision
    from huggingface_hub import HfApi

    return HfApi().model_info(model_id).sha


def load_tokenizer(model_id, revision=None):
    from transformers import AutoTokenizer

    kwargs = {"use_fast": True}
    if revision:
        kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    if not tokenizer.is_fast:
        raise ValueError(f"{model_id}: expected a fast HuggingFace tokenizer")
    if resolve_eos_id(tokenizer) is None:
        raise ValueError(f"{model_id}: tokenizer has no eos_token_id")
    return tokenizer


def resolve_eos_id(tokenizer, model_config=None):
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    if eos is not None:
        return int(eos)
    if model_config is not None:
        cfg_eos = getattr(model_config, "eos_token_id", None)
        if isinstance(cfg_eos, (list, tuple)):
            cfg_eos = cfg_eos[0]
        if cfg_eos is not None:
            return int(cfg_eos)
    return None


def is_tied_weights(model):
    in_w = model.get_input_embeddings().weight
    out_w = model.get_output_embeddings().weight
    return in_w is out_w or in_w.data_ptr() == out_w.data_ptr()


def load_base_model(model_id, revision, device, dtype):
    from transformers import AutoModelForCausalLM

    kwargs = {"dtype": dtype, "attn_implementation": "sdpa"}
    if revision:
        kwargs["revision"] = revision
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).to(device)
    model.config.use_cache = False
    return model
