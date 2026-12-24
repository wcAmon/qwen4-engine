# 用 HF 官方 modeling 程式碼產生逐層參考輸出(CPU / FP32),一次只載入一層。需要支援 Qwen4 的 transformers。
# 環境變數:MODEL=checkpoint 目錄、OUT=輸出目錄、CASES=A,B、BLEN=B 組長度、THREADS=執行緒數。B 組文字是同目錄的 B.txt (教學文件初稿的片段)。
# 例:MODEL=~/models/qwen4-35b-a3b-nvfp4 OUT=/tmp/ref python3 tests/ref/hf_ref.py。完整輸出約 280 MB;repo 只收錄 .ids/.argmax/.mtp_argmax/.nll.bin
import json, math, os, struct, sys, time
import numpy as np
import torch
from safetensors import safe_open

MODEL = os.path.expanduser(os.environ.get("MODEL", "~/models/qwen4-35b-a3b-nvfp4"))
OUT = os.environ.get("OUT", "/tmp/ref"); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "10")))
torch.set_grad_enabled(False)

from transformers.models.qwen4_exp import modeling_qwen4_exp as M
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

raw = json.load(open(f"{MODEL}/config.json"))["text_config"]
raw = {k: v for k, v in raw.items() if k not in ("mtp", "model_type", "dtype")}
cfg = Qwen4ExpTextConfig(**raw)
cfg._attn_implementation = "sdpa"
idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
_h = {}
def get(name):
    f = idx[name]
    if f not in _h:
        _h[f] = safe_open(f"{MODEL}/{f}", framework="pt", device="cpu")
    return _h[f].get_tensor(name)

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
def nvfp4(prefix):
    w = get(prefix + ".weight"); s = get(prefix + ".weight_scale").to(torch.float32); g = get(prefix + ".weight_scale_2").item()
    lo = E2M1[(w & 15).long()]; hi = E2M1[(w >> 4).long()]
    v = torch.stack([lo, hi], -1).flatten(-2)
    return v * s.repeat_interleave(16, -1) * g
def dense(prefix):
    w = get(prefix + ".weight")
    if w.dtype == torch.float8_e4m3fn:
        s = get(prefix + ".weight_scale")
        return w.to(torch.float32) * torch.pow(2.0, s.to(torch.float32) - 127).repeat_interleave(32, -1)
    return w.to(torch.float32)

P = "model.language_model."
class LazyExperts(torch.nn.Module):
    def __init__(self, prefix, mtp=False):
        super().__init__(); self.prefix = prefix; self.mtp = mtp
        if mtp:
            self.gu = get(prefix + ".gate_up_proj"); self.dn = get(prefix + ".down_proj")
    def forward(self, x, ind, wt):
        out = torch.zeros_like(x)
        for e in torch.unique(ind).tolist():
            tok, pos = torch.where(ind == e)
            if self.mtp:
                g, u = self.gu[e].float().chunk(2, 0); d = self.dn[e].float()
            else:
                g, u, d = (nvfp4(f"{self.prefix}.{e}.{n}_proj") for n in ("gate", "up", "down"))
            h = x[tok]
            y = (torch.nn.functional.silu(h @ g.T) * (h @ u.T)) @ d.T
            out.index_add_(0, tok, y * wt[tok, pos, None])
        return out

class NgramTable(torch.nn.Module):
    ROWS = 1250028
    def __init__(self, prefix):
        super().__init__(); self.prefix = prefix; self.scale = get(prefix + ".weight_scale").float().item()
        self.weight = torch.zeros(1)
    def forward(self, ids):
        flat = ids.flatten(); out = torch.empty(flat.numel(), 128)
        for i, r in enumerate(flat.tolist()):
            n = f"{self.prefix}.shard_{r // self.ROWS}.weight"; f = idx[n]
            if f not in _h: _h[f] = safe_open(f"{MODEL}/{f}", framework="pt", device="cpu")
            out[i] = _h[f].get_slice(n)[r % self.ROWS].to(torch.float32)
        return (out * self.scale).view(*ids.shape, 128)

def build_layer(prefix, i, mtp=False):
    with torch.device("meta"):
        c = cfg
        layer = M.Qwen4ExpTextDecoderLayer(c, 3 if mtp else i)
    layer.mlp.experts = LazyExperts(f"{prefix}.mlp.experts", mtp)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = NgramTable(f"{prefix}.ple.ple_embedding.ngram_embedding")
        for b in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            setattr(layer.ple.ple_embedding, b, torch.nn.Buffer(get(f"{prefix}.ple.ple_embedding.{b}")))
    for name, p in list(layer.named_parameters()):
        if not p.is_meta: continue
        full = f"{prefix}.{name}"
        t = dense(full[:-7]) if full.endswith(".weight") and p.dim() == 2 else get(full).to(torch.float32)
        assert t.shape == p.shape, (name, t.shape, p.shape)
        mod = layer.get_submodule(name.rsplit(".", 1)[0]); setattr(mod, name.rsplit(".", 1)[1], torch.nn.Parameter(t, requires_grad=False))
    return layer.eval()

def build_gr(prefix):
    with torch.device("meta"): g = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    for name, p in list(g.named_parameters()):
        mod = g.get_submodule(name.rsplit(".", 1)[0]); setattr(mod, name.rsplit(".", 1)[1], torch.nn.Parameter(get(f"{prefix}.{name}").to(torch.float32), requires_grad=False))
    return g

def gemma_norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w)

def save(name, t):
    a = t.detach().to(torch.float32).contiguous().numpy()
    with open(f"{OUT}/{name}.bin", "wb") as f:
        f.write(struct.pack("<i", a.ndim) + struct.pack(f"<{a.ndim}i", *a.shape)); f.write(a.tobytes())

def run(tag, ids, full, nlayers):
    T = len(ids); t_ids = torch.tensor(ids)[None]
    np.array(ids, dtype=np.int32).tofile(f"{OUT}/{tag}.ids")
    emb = get(P + "embed_tokens.weight")
    h = emb[t_ids[0]].float()[None].repeat(1, 1, 4)
    rot = M.Qwen4ExpTextRotaryEmbedding(cfg)
    pos = torch.arange(T).view(1, 1, -1).expand(3, 1, -1)
    pe = rot(h, pos)
    mask = torch.ones(T, T, dtype=torch.bool).tril()[None, None]
    keep = slice(None) if full else slice(T - 8, T)
    for i in range(nlayers):
        t0 = time.time(); layer = build_layer(f"{P}layers.{i}", i); cap = {}
        def hook(nm):
            def f(m, a, o): cap[nm] = (o[0] if isinstance(o, tuple) else o)
            return f
        hs = [layer.attn_hyper_connection.register_forward_hook(hook("x_attn")), layer.mlp_hyper_connection.register_forward_hook(hook("x_mlp")),
              layer.mlp.register_forward_hook(hook("y_mlp")),
              (layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn).register_forward_hook(hook("y_attn"))]
        if layer.ple is not None: hs.append(layer.ple.register_forward_hook(hook("ple")))
        h = layer(h, position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=t_ids)
        for k, v in cap.items():
            v = v.reshape(T, -1); save(f"{tag}.L{i:02d}.{k}", v[keep])
        save(f"{tag}.L{i:02d}.h", h[0][keep])
        print(f"[{tag}] layer {i:2d} {time.time()-t0:6.1f}s |h|={h.abs().mean():.4f}", flush=True)
        for x in hs: x.remove()
        del layer
    if nlayers < 40: return
    mixer = build_gr(P + "hyper_connection_mixer"); x = mixer(h)[0]
    head = get("lm_head.weight").float()
    save(f"{tag}.final_x", x[keep]); logits = x[keep] @ head.T
    save(f"{tag}.logits", logits[-4:])
    full_logits = x @ head.T
    lp = torch.log_softmax(full_logits[:-1], -1); tgt = t_ids[0, 1:]
    nll = -lp[torch.arange(T - 1), tgt]
    save(f"{tag}.nll", nll); am = full_logits.argmax(-1); np.array(am, dtype=np.int32).tofile(f"{OUT}/{tag}.argmax")
    print(f"[{tag}] mean NLL {nll.mean():.4f} ppl {nll.mean().exp():.3f}; next-token argmax acc {(am[:-1]==tgt).float().mean():.3f}", flush=True)
    # MTP: 位置 t 用 (h_t, embed(tok_{t+1})) 預測 tok_{t+2}
    hm = h[0, :-1]; em = emb[t_ids[0, 1:]].float()
    en = gemma_norm(em, get("mtp.pre_fc_norm_embedding.weight").float()) @ get("mtp.fc_embedding.weight").float().T
    hn = gemma_norm(hm, get("mtp.pre_fc_norm_hidden.weight").float()).view(T - 1, 4, 2048) @ get("mtp.fc_hidden.weight").float().T
    hin = (hn + en[:, None]).flatten(-2)[None]
    layer = build_layer("mtp.layers.0", 3, mtp=True)
    pe2 = tuple(p[:, : T - 1] for p in pe)
    hout = layer(hin, position_embeddings=pe2, attention_mask=mask[..., : T - 1, : T - 1], conv_mask=None, cache=None, ple_input_ids=None)
    mx = build_gr("mtp.hyper_connection_mixer"); xo = mx(hout)[0]
    pred = (xo @ head.T).argmax(-1)
    np.array(pred, dtype=np.int32).tofile(f"{OUT}/{tag}.mtp_argmax")
    kk = slice(None) if full else slice(T - 9, T - 1)
    save(f"{tag}.mtp_in", hin[0][kk]); save(f"{tag}.mtp_h", hout[0][kk]); save(f"{tag}.mtp_x", xo[kk])
    print(f"[{tag}] MTP 預測 vs 主模型 argmax 一致率 {(pred == am[1:]).float().mean():.3f}; vs 實際 token {(pred[:-1]==t_ids[0,2:]).float().mean():.3f}", flush=True)

if __name__ == "__main__":
    sys.path.insert(0, MODEL)
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    nl = int(os.environ.get("NL", "40")); which = os.environ.get("CASES", "A,B").split(",")
    A = ("台灣的夜市文化源自清代廟口市集,隨著都市化發展成為庶民飲食與社交的中心。士林夜市、饒河街夜市與寧夏夜市各有特色。\n\n"
         "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
         "The quick brown fox jumps over the lazy dog. Photosynthesis converts light energy into chemical energy.")
    if "A" in which:
        ids = tk.encode(A); print("A tokens", len(ids), flush=True); run("A", ids, True, nl)
    if "B" in which:
        txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "B.txt"), encoding="utf-8").read(); ids = tk.encode(txt)[: int(os.environ.get("BLEN", "3000"))]
        print("B tokens", len(ids), flush=True); run("B", ids, False, nl)
