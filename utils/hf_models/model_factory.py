from utils.hf_models.model_base import ModelBase


def construct_model_base(model_path: str, model_name: str) -> ModelBase:
    if 'llama-3' in model_path.lower():
        if 'instruct' in model_path.lower():
            from utils.hf_models.classes.llama3 import Llama3InstructModel
            return Llama3InstructModel(model_path, model_name)
        else:
            from utils.hf_models.classes.llama3 import Llama3BaseModel
            return Llama3BaseModel(model_path, model_name)
    elif 'gemma' in model_path.lower():
        from utils.hf_models.classes.gemma import GemmaModel
        return GemmaModel(model_path, model_name)
    elif 'qwen' in model_path.lower():
        from utils.hf_models.classes.qwen3 import Qwen3InstructModel
        return Qwen3InstructModel(model_path, model_name)
    else:
        raise ValueError(f"Unknown model family: {model_path}")
