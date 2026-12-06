"""
WeightLab AI - AI Model Weight Generator & Analyzer
Comprehensive research platform for LLM weight analysis, generation, training, and optimization.
"""
__version__ = "0.2.0"
__author__ = "WeightLab AI Team"

# Lazy imports to avoid requiring optional dependencies
_import_structure = {
    "tensor_engine": [
        "TensorEngine", "TensorSpec", "DType", "InitMethod"
    ],
    "weight_scanner": [
        "WeightScanner", "ScanResult", "TensorInfo"
    ],
    "integrity_check": [
        "IntegrityChecker", "IntegrityResult", "CheckStatus"
    ],
    "model_builder": [
        "ModelBuilder", "ModelSpec", "LayerSpec", "create_transformer_spec"
    ],
    "research": [
        "WeightLabResearcher", "ResearchConfig", "create_pretrain_config", "create_injection_config"
    ],
    "tokenizer_trainer": [
        "TokenizerTrainer", "train_turkish_tokenizer"
    ],
    "distributed_train": [
        "DistributedConfig", "setup_distributed", "get_torchrun_command", "get_slurm_sbatch_script"
    ],
    "evaluation": [
        "EvaluationHarness", "EvalConfig"
    ],
    "model_merging": [
        "ModelMerger", "MergeConfig", "merge_models"
    ],
    "quantization": [
        "QuantizationResearcher", "QuantConfig"
    ],
    "visualization": [
        "WeightVisualizer", "generate_report"
    ],
}

# Build __all__ from import structure
__all__ = []
for symbols in _import_structure.values():
    __all__.extend(symbols)

def __getattr__(name: str):
    """Lazy load modules on first access."""
    for module_name, symbols in _import_structure.items():
        if name in symbols:
            module = __import__(f"weightlab.{module_name}", fromlist=[name])
            value = getattr(module, name)
            globals()[name] = value  # Cache for future access
            return value
    raise AttributeError(f"module 'weightlab' has no attribute '{name}'")

def __dir__():
    return sorted(__all__ + ["__version__", "__author__"])
