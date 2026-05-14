
import argparse, random, sys, time, torch, numpy as np, sentencepiece, sphn
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from moshi.client_utils import AnyPrinter, Printer, RawPrinter, log
from moshi.conditioners import ConditionAttributes, ConditionTensors
from moshi.models import LMGen, LMModel, MimiModel, loaders

def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)

def get_condition_tensors(model_type, lm, batch_size, cfg_coef):
    condition_tensors = {}
    if lm.condition_provider is not None and lm.condition_provider.conditioners:
        if model_type == "hibiki":
            conditions = [ConditionAttributes(text={"description": "very_good"}, tensor={}) for _ in range(batch_size)]
            if cfg_coef != 1.0:
                conditions += [ConditionAttributes(text={"description": "very_bad"}, tensor={}) for _ in range(batch_size)]
        else:
            raise RuntimeError(f"Model type {model_type} not supported.")
        return lm.condition_provider.prepare_and_provide(conditions)
    return condition_tensors

@dataclass
class InferenceState:
    mimi: MimiModel
    text_tokenizer: sentencepiece.SentencePieceProcessor
    lm_gen: LMGen

    def __init__(self, checkpoint_info, mimi, text_tokenizer, lm, batch_size, cfg_coef, device, **kwargs):
        self.checkpoint_info = checkpoint_info
        model_type = checkpoint_info.model_type
        self.model_type = model_type
        self.mimi = mimi
        self.text_tokenizer = text_tokenizer
        condition_tensors = get_condition_tensors(model_type, lm, batch_size, cfg_coef)
        self.lm_gen = LMGen(lm, cfg_coef=cfg_coef, condition_tensors=condition_tensors, **kwargs)
        self.device = device
        self.frame_size = int(self.mimi.sample_rate / self.mimi.frame_rate)
        self.batch_size = batch_size
        self.mimi.streaming_forever(batch_size)
        self.lm_gen.streaming_forever(batch_size)
        if sys.stdout.isatty():
            self.printer = Printer()
        else:
            self.printer = RawPrinter()

    def run(self, in_pcms):
        out_pcms_per_item = [[] for _ in range(self.batch_size)]
        out_text_tokens_per_item = [[] for _ in range(self.batch_size)]
        eos_reached = [False] * self.batch_size
        need_eos_input = True
        device = self.lm_gen.lm_model.device
        start_time = time.time()
        ntokens = 0
        first_frame = True
        chunks = deque([chunk for chunk in in_pcms.split(self.frame_size, dim=2) if chunk.shape[-1] == self.frame_size])
        self.printer.print_header()
        while not all(eos_reached):
            if chunks:
                chunk = chunks.popleft()
                codes = self.mimi.encode(chunk)
            else:
                break
            if first_frame:
                tokens = self.lm_gen.step(codes)
                if max(self.lm_gen.lm_model.delays) > 0:
                    assert tokens is None
                first_frame = False
            tokens = self.lm_gen.step(codes)
            if tokens is None:
                continue
            assert tokens.shape[1] == self.lm_gen.lm_model.dep_q + 1
            if self.lm_gen.lm_model.dep_q > 0:
                out_pcm = self.mimi.decode(tokens[:, 1:]).cpu()
                for b, (one_text, one_pcm) in enumerate(zip(tokens[:, 0].cpu(), out_pcm)):
                    if eos_reached[b]:
                        continue
                    out_text_tokens_per_item[b].append(one_text)
                    out_pcms_per_item[b].append(one_pcm)
                    if b == 0:
                        if one_text.item() not in [0, 3]:
                            text = self.text_tokenizer.id_to_piece(one_text.item())
                            text = text.replace("▁", " ")
                            self.printer.print_token(text)
            ntokens += 1
        dt = time.time() - start_time
        self.printer.log("info", f"processed {ntokens} steps in {dt:.0f}s, {1000*dt/ntokens:.2f}ms/step")
        if self.lm_gen.lm_model.dep_q > 0:
            return [(torch.cat(t, dim=0), torch.cat(p, dim=1)) for t, p in zip(out_text_tokens_per_item, out_pcms_per_item)]
        return []


def run_steered(infile, outfile, vector_path, layer, coeff, hf_repo="kyutai/moshika-pytorch-bf16", device="cuda", batch_size=8):
    seed_all(4242)
    checkpoint_info = loaders.CheckpointInfo.from_hf_repo(hf_repo)
    mimi = checkpoint_info.get_mimi(device=device)
    text_tokenizer = checkpoint_info.get_text_tokenizer()
    lm = checkpoint_info.get_moshi(device=device, dtype=torch.bfloat16)

    # Load steering vector and register hook
    vector = torch.load(vector_path).to(torch.bfloat16).to(device)

    def cast_hook(module, input, output):
        if isinstance(output, tuple):
            return (output[0].to(torch.bfloat16),) + output[1:]
        return output.to(torch.bfloat16)

    def steering_hook(module, input, output):
        if isinstance(output, tuple):
            h = output[0].to(torch.bfloat16)
            h = h + coeff * vector.unsqueeze(0).unsqueeze(0)
            return (h,) + output[1:]
        else:
            h = output.to(torch.bfloat16)
            h = h + coeff * vector.unsqueeze(0).unsqueeze(0)
            return h

    hooks = []
    for i in range(32):
        h = lm.transformer.layers[i].register_forward_hook(cast_hook)
        hooks.append(h)
    # Override target layer with steering hook
    hooks[layer].remove()
    hooks[layer] = lm.transformer.layers[layer].register_forward_hook(steering_hook)

    log("info", f"Steering hook registered at layer {layer}, coeff={coeff}")

    in_pcms, _ = sphn.read(infile, sample_rate=mimi.sample_rate)
    in_pcms = torch.from_numpy(in_pcms).to(device=device)
    in_pcms = in_pcms[None, 0:1].expand(batch_size, -1, -1)

    state = InferenceState(checkpoint_info, mimi, text_tokenizer, lm, batch_size, 1.0, device, **checkpoint_info.lm_gen_config)
    out_items = state.run(in_pcms)

    for h in hooks:
        h.remove()

    if out_items and outfile:
        outfile = Path(outfile)
        for index, (_, out_pcm) in enumerate(out_items):
            outfile_ = outfile.with_name(f"{outfile.stem}-{index}{outfile.suffix}") if len(out_items) > 1 else outfile
            duration = out_pcm.shape[1] / mimi.sample_rate
            log("info", f"writing {outfile_} with duration {duration:.1f} sec.")
            sphn.write_wav(str(outfile_), out_pcm[0].numpy(), sample_rate=mimi.sample_rate)

    return out_items


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("infile")
    parser.add_argument("outfile")
    parser.add_argument("--vector-path", required=True)
    parser.add_argument("--layer", type=int, default=28)
    parser.add_argument("--coeff", type=float, default=0.5)
    parser.add_argument("--hf-repo", default="kyutai/moshika-pytorch-bf16")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with torch.no_grad():
        run_steered(args.infile, args.outfile, args.vector_path, args.layer, args.coeff, args.hf_repo, args.device)
