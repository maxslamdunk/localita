"""Times a decode step at batch 56: cuDNN attention on and off, the model
alone and under the cache simulation, each at a context length not seen
before. Prompts are random tokens: the timing, not the text, is under test."""
import os
import sys
import time

import torch

from skipsim import CacheSim, install, load_guess, load_model

model_dir, guess_path = sys.argv[1:3]
B, T0, STEPS = int(os.environ.get("ROWS", 56)), 1400, 12
model = load_model(model_dir)
print("experts implementation:", model.config._experts_implementation,
      "| attention:", model.config._attn_implementation, flush=True)
state = install(model)
guess = load_guess(guess_path).cuda()


def decode(with_sim, steps, T0):
    ids = torch.randint(1000, 100000, (B, T0), device="cuda")
    mask = torch.ones_like(ids)
    sim = CacheSim(B, 40, 256, 25, 0.10, "cuda", guess=guess, reads=2) if with_sim else None
    state.sim, state.token_valid = sim, mask.bool()
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
        state.token_valid = None
        cache, tok, m = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True), mask
        times = []
        for _ in range(steps):
            m = torch.cat([m, torch.ones_like(tok)], 1)
            torch.cuda.synchronize()
            t = time.time()
            out = model(input_ids=tok, attention_mask=m, past_key_values=cache, use_cache=True)
            tok = out.logits[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            times.append(time.time() - t)
    state.sim = None
    return times


# Does cuDNN attention, which plans per shape, cost a second at each new
# context length? Every run below uses lengths not seen before.
for cudnn, with_sim, T0 in ((True, True, 1400), (False, True, 1450), (False, False, 1500),
                            (False, True, 1550)):
    torch.backends.cuda.enable_cudnn_sdp(cudnn)
    t = decode(with_sim, STEPS, T0)
    print(f"cudnn sdpa {'on ' if cudnn else 'off'}, sim {'on ' if with_sim else 'off'}, "
          f"prompt {T0}: steps (ms) {[round(1000 * x) for x in t]}", flush=True)
