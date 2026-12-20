"""Convert the SavedModel to a TensorFlow.js graph model for the website."""
import os, sys, types
import tensorflow, keras  # load these before the stand-ins below
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# The converter imports decision-forests support we don't use; give it an empty stand-in.
stub = types.ModuleType("tensorflow_decision_forests")
sys.modules["tensorflow_decision_forests"] = stub
for name in ["jax", "jax.experimental", "jax.experimental.jax2tf", "flax"]:
    m = types.ModuleType(name); m.__path__ = []; sys.modules[name] = m
sys.modules["jax"].experimental = sys.modules["jax.experimental"]
sys.modules["jax.experimental"].jax2tf = sys.modules["jax.experimental.jax2tf"]
from tensorflowjs.converters import tf_saved_model_conversion_v2 as conv

conv.convert_tf_saved_model("/home/claude/df_out/final_saved", "/home/claude/dfsite/model",
                            signature_def="serving_default", saved_model_tags="serve",
                            quantization_dtype_map={"uint8": "*"} if "--quant" in sys.argv else ({"float16": "*"} if "--f16" in sys.argv else None))
print("converted")
