"""Audio preparation and execution, with generation-local caches."""

from contextlib import nullcontext
import logging
import time

import onnxruntime
import torch
import torchaudio.functional as AF
import torchaudio.compliance.kaldi as kaldi
from torch.nn import functional as F
from tqdm import tqdm

import comfy.model_management as mm
import comfy.utils

from .prompts import build_prompt, podcast_text, podcast_turns
from .tiny import chunk_kda
from .text_segment import split_text


def mono_audio(audio):
    waveform = audio["waveform"]
    if waveform.ndim != 3 or waveform.shape[0] != 1:
        raise ValueError("Ming reference audio needs one AUDIO item with shape [1, channels, samples].")
    return waveform[0].mean(dim=0, keepdim=True).float().cpu(), int(audio["sample_rate"])


def speaker_embeddings(references, campplus):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(str(campplus), sess_options=options, providers=["CPUExecutionProvider"])
    embeddings = []
    for ref in references:
        waveform, sr = mono_audio(ref["audio"])
        if sr != 16000:
            waveform = AF.resample(waveform, sr, 16000)
        features = kaldi.fbank(waveform, num_mel_bins=80, dither=0, sample_frequency=16000)
        features = features - features.mean(dim=0, keepdim=True)
        embedding = session.run(None, {session.get_inputs()[0].name: features.unsqueeze(0).numpy()})[0]
        embeddings.append(torch.from_numpy(embedding).reshape(1, -1))
    return torch.cat(embeddings)


def reference_waveform(references, sample_rate, align, tiny, *, pad_left=False):
    waves = []
    for reference in references:
        wave, sr = mono_audio(reference["audio"])
        waves.append(AF.resample(wave, sr, sample_rate) if sr != sample_rate else wave)
    waveform = torch.cat(waves, dim=-1)
    pad = -waveform.shape[-1] % align
    return F.pad(waveform, (pad, 0) if pad_left or not tiny else (0, pad))


def trim_silence(waveform, sample_rate):
    frame, tail = int(sample_rate * 0.1), int(sample_rate * 0.3)
    if waveform.shape[-1] < frame:
        return waveform[..., :tail]
    usable = waveform.shape[-1] // frame * frame
    scores = waveform[..., :usable].unfold(-1, frame, frame).abs().mean(dim=-1).flatten()
    active = torch.nonzero(scores > 1e-3).flatten()
    end = (int(active[-1]) + 1) * frame + tail if active.numel() else tail
    return waveform[..., :min(end, usable)]


def generated_reference(waveform, sample_rate, text):
    """Keep speech through its last active 10 ms frame, without a silent tail."""
    frame = max(1, int(sample_rate * 0.01))
    scores = F.pad(waveform.abs(), (0, -waveform.shape[-1] % frame))
    scores = scores.unfold(-1, frame, frame).mean(dim=-1).flatten()
    active = torch.nonzero(scores > 1e-3).flatten()
    if not active.numel():
        raise RuntimeError("Ming's first style fragment contains no audible speech to reuse as a voice reference. Try another seed or voice description.")
    end = min(waveform.shape[-1], (int(active[-1]) + 1) * frame)
    speech = waveform[..., :end].detach().float().cpu().contiguous()
    return {"audio": {"waveform": speech.unsqueeze(0), "sample_rate": sample_rate}, "text": text}


def _encode_reference(bundle, references, *, pad_left=False):
    config = bundle.config
    audio_config = config["audio_config"] if bundle.tiny else config["audio_tokenizer_config"]
    patch_size = config["tts_config"]["patch_size"] if bundle.tiny else config["ditar_config"]["patch_size"]
    align = audio_config["enc_kwargs"]["hop_size"] * max(1, audio_config["patch_size"]) * patch_size
    waveform = reference_waveform(references, audio_config["sample_rate"], align, bundle.tiny, pad_left=pad_left)
    waveform = waveform.to(device=bundle.patcher.load_device, dtype=bundle.dtype)
    options = bundle.patcher.model_options.get("transformer_options", {})
    latent = bundle.patcher.model.audio.encoder(waveform, options)
    grouped = latent.reshape(-1, patch_size, audio_config["enc_kwargs"]["latent_dim"])
    hidden = bundle.patcher.model.linear_proj_audio(grouped, options)
    return latent, hidden.reshape(1, -1, config["llm_config"]["hidden_size"])


def _decode_fragment(bundle, text, task, values, speaker_count, speakers, prompt_latent, prompt_hidden, reference_text,
                     cfg, flow_steps, sigma, temperature, max_steps, label):
    model = bundle.patcher.model
    device, dtype = bundle.patcher.load_device, bundle.dtype
    config = bundle.config
    audio_config = config["audio_config"] if bundle.tiny else config["audio_tokenizer_config"]
    patch_size = config["tts_config"]["patch_size"] if bundle.tiny else config["ditar_config"]["patch_size"]
    history_size = config["tts_config"]["history_size"] if bundle.tiny else config["ditar_config"].get("history_patch_size", patch_size)
    latent_dim = audio_config["enc_kwargs"]["latent_dim"]
    options = bundle.patcher.model_options.get("transformer_options", {})
    ids, positions = build_prompt(bundle.tokenizer, config, task, text, values, speaker_count, 0 if prompt_hidden is None else prompt_hidden.shape[1], reference_text)
    token_ids = torch.tensor([ids], device=device, dtype=torch.long)
    backbone = model.model.model
    embedding = backbone.word_embeddings if bundle.tiny else backbone.embed_tokens
    current = embedding(token_ids)
    if speakers is None:
        for position in positions:
            current[:, position] = 0
    else:
        projected = model.spk_head(speakers.to(device=device, dtype=dtype))
        for i, position in enumerate(positions):
            current[:, position] = projected[i]
    if prompt_hidden is not None:
        current[:, -prompt_hidden.shape[1]:] = prompt_hidden
    history = torch.zeros((1, history_size, latent_dim), device=device, dtype=torch.float32 if bundle.tiny else dtype)
    if prompt_latent is not None:
        take = min(history_size, prompt_latent.shape[1])
        history[:, -take:] = prompt_latent[:, -take:]
    cache = [[] for _ in backbone.layers]
    generated, offset = [], 0
    budget = max_steps
    minimum = config["tts_config"]["minimum_decode_steps"] if bundle.tiny else 5
    if task == "podcast":
        minimum = 0
        for line in text.splitlines():
            content = line.split(":", 1)[1].strip()
            minimum += len(content.split()) if content.isascii() else len(content)
        minimum = max(8, min(max_steps, minimum))
    progress = comfy.utils.ProgressBar(budget)
    with tqdm(total=budget, desc=label, unit="it", dynamic_ncols=True, leave=True) as cli_progress:
        for step in range(budget):
            mm.throw_exception_if_processing_interrupted()
            length = current.shape[1]
            hidden = backbone(current, cache, options, offset=offset) if bundle.tiny else backbone(current, cache, options)
            hidden = hidden[:, -1:]
            sampled = model.flowloss.sample(hidden, history, patch_size, cfg, sigma, temperature, flow_steps, bundle.tiny, options)
            generated.append(sampled)
            offset += length
            current = model.linear_proj_audio(sampled, options)
            history = torch.cat((history, sampled), dim=1)[:, -history_size:].clone()
            progress.update(1)
            cli_progress.update(1)
            stop = model.stop_head(hidden).softmax(dim=-1)[0, 0, 1]
            if step + 1 >= minimum and stop > 0.5:
                break
        cli_progress.total = len(generated)
    latents = torch.cat(generated, dim=1)
    waveform = model.audio.decoder(latents, options).float().cpu()
    return waveform


def synthesize(bundle, text, task, values, seed=42, cfg=2.0, flow_steps=10, sigma=0.25, temperature=0.0, max_steps=250, trim=True, references=None):
    references = references or []
    if task == "podcast" and not bundle.tiny:
        raise ValueError("Ming Podcast requires the Tiny model; 0.5B has no native dialogue task.")
    if not text.strip():
        raise ValueError("Enter text to synthesize.")
    if task == "podcast" and values.get("generation_mode", "native") not in ("native", "per_turn"):
        raise ValueError("Podcast generation_mode must be per_turn or native.")
    per_turn = task == "podcast" and values.get("generation_mode", "native") == "per_turn"
    turn_jobs = None
    if per_turn:
        turn_jobs = [(index, fragment) for index, content in podcast_turns(text, references)
                     for fragment in split_text(content, "clone")]
    mm.load_models_gpu([bundle.patcher])
    started = time.perf_counter()
    device, dtype = bundle.patcher.load_device, bundle.dtype
    if bundle.tiny:
        if chunk_kda is not None and device.type == "cuda":
            logging.info("Ming Tiny KDA: FLA (chunk prefill, fused recurrent decode)")
        else:
            reason = "FLA not available" if chunk_kda is None else f"device is {device.type}"
            logging.info("Ming Tiny KDA: PyTorch FP32 fallback (%s)", reason)
    config = bundle.config
    audio_config = config["audio_config"] if bundle.tiny else config["audio_tokenizer_config"]
    sample_rate = audio_config["sample_rate"]
    uses_prompt = task in ("clone", "podcast")
    real_speaker = bool(references)
    speakers = speaker_embeddings(references, bundle.campplus) if real_speaker else None
    # CampPlus consumes no RNG. Seed before the stochastic VAE encoder.
    cuda_devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        amp = torch.autocast(device_type=device.type, dtype=dtype) if device.type in ("cuda", "xpu", "npu") and dtype != torch.float32 else nullcontext()
        with amp:
            prompt_latent, prompt_hidden, reference_text = None, None, None
            if uses_prompt:
                if not references:
                    raise ValueError("Voice cloning needs reference audio and its transcript.")
                if any(not ref["text"].strip() for ref in references):
                    raise ValueError("Add the spoken transcript for each reference audio.")
                if not per_turn:
                    prompt_latent, prompt_hidden = _encode_reference(bundle, references)
                reference_text = references[0]["text"]
            if task == "podcast" and not per_turn:
                text, reference_text = podcast_text(text, references)
            fragments = [fragment for _, fragment in turn_jobs] if per_turn else split_text(text, task)
            reference_first = task in ("voice_design", "freeform") and len(fragments) > 1
            speaker_count = len(references)
            reference_cache = {}
            pieces = []
            label = "Ming Tiny decode" if bundle.tiny else "Ming 0.5B decode"
            for index, fragment in enumerate(fragments, 1):
                mm.throw_exception_if_processing_interrupted()
                fragment_label = f"{label} [{index}/{len(fragments)}]" if len(fragments) > 1 else label
                decode_task, decode_values = task, values
                active_speakers, active_count = speakers, speaker_count
                if per_turn:
                    speaker_index = turn_jobs[index - 1][0]
                    reference = references[speaker_index]
                    if speaker_index not in reference_cache:
                        reference_cache[speaker_index] = _encode_reference(bundle, [reference])
                    prompt_latent, prompt_hidden = reference_cache[speaker_index]
                    reference_text = reference["text"]
                    active_speakers, active_count = speakers[speaker_index:speaker_index + 1], 1
                    decode_task, decode_values = "clone", {"language": None}
                    fragment_label = f"{label} {reference['name']} [{index}/{len(fragments)}]"
                waveform = _decode_fragment(
                    bundle, fragment, decode_task, decode_values, active_count, active_speakers, prompt_latent, prompt_hidden, reference_text,
                    cfg, flow_steps, sigma, temperature, max_steps, fragment_label,
                )
                if not torch.isfinite(waveform).all():
                    raise FloatingPointError("Ming produced non-finite audio. Check the model weights and compute dtype.")
                pieces.append(trim_silence(waveform, sample_rate) if trim else waveform)
                if reference_first and index == 1:
                    first_reference = generated_reference(waveform, sample_rate, fragment)
                    speakers = speaker_embeddings([first_reference], bundle.campplus)
                    # Pad before speech so the prompt history cannot end in alignment silence.
                    prompt_latent, prompt_hidden = _encode_reference(bundle, [first_reference], pad_left=True)
                    reference_text, speaker_count = fragment, 1
            waveform = torch.cat(pieces, dim=-1) if len(pieces) > 1 else pieces[0]
    elapsed = time.perf_counter() - started
    duration = waveform.shape[-1] / sample_rate
    logging.info("Ming TTS: %.2fs audio, %.2fs generation, RTF %.2f", duration, elapsed, elapsed / duration)
    return {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}
