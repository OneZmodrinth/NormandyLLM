"""Reference tensors from llama.cpp (Prism build, via Rocky's d2m shim) for `normandy verify`.
Runs inside rocky-ai-core:  python3 llama_ref.py <model.gguf> <out_dir> "<prompt>" [ngl]
Writes tokens.u32 and <name>.f32 (rows x cols, f32) + index.json."""
import json, os, re, sys
import numpy as np
from app import distill_native as nat

model, out, prompt = sys.argv[1], sys.argv[2], sys.argv[3]
ngl = int(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(out, exist_ok=True)
m = nat.Model(model, ngl)
toks = m.tokenize(prompt).astype(np.uint32)
toks.tofile(os.path.join(out, "tokens.u32"))
want_re = re.compile(r"^(attn_norm|conv_output_silu|final_output|linear_attn_out|attn_gated|attn_output|attn_residual|ffn_out|l_out)-(\d+)$|^(result_norm|result_output)$")
caps = {}
def want(n):
    return bool(want_re.match(n))
def got(n, a):
    caps.setdefault(n, []).append(np.array(a, dtype=np.float32))
c = nat.Context(m, max(64, len(toks)), os.cpu_count() or 8, want, got)
c.decode_fresh(toks)
idx = {}
for n, parts in caps.items():
    arr = np.concatenate(parts, 0) if len(parts) > 1 else parts[0]
    arr.astype(np.float32).tofile(os.path.join(out, n + ".f32"))
    idx[n] = list(arr.shape)
json.dump({"tokens": toks.tolist(), "tensors": idx}, open(os.path.join(out, "index.json"), "w"))
print(len(toks), "tokens,", len(idx), "tensors")
