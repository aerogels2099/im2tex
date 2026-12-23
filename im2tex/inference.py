"""Turn equation images into LaTeX with a trained run's best checkpoint."""
import json
import os
from pathlib import Path

import torch
from PIL import Image, ImageOps

from im2tex.data import collate, preprocess
from im2tex.model import load_checkpoint
from im2tex.tokenizer import BOS, EOS, LINE, brace_delta, load

DATA = Path(os.environ.get("IM2TEX_DATA", Path.home() / "im2tex-data"))
TOGETHER = 32  # images read at once: more is faster, up to the GPU's memory


def load_image(path) -> Image.Image:
    """RGB image the way it looks in a viewer: phone photos turned upright, transparency on white."""
    im = ImageOps.exif_transpose(Image.open(path))
    if "A" in im.getbands():  # transparent pixels would otherwise turn black
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA"))
    return im.convert("RGB")


def load_predictor(run: str = "run7", device: str = "cuda", beams: int = 1, both_sizes: bool = True,
                   lines: bool = False):
    """-> predict(list of PIL images) -> list of LaTeX strings, using <data>/runs/<run>/best.pt. With lines, each
    image is read as a line of words and math (im2tex/page.py format) instead of one formula. Images given together are
    read separately, only faster; rounding can still tip a near-tie, mostly in long formulas (8 of 300 in a test set
    of long ones read differently, about as accurate overall).

    Images are enlarged up to 2x to fit, which suits renders like the training data but hurts real scans and
    documents. With both_sizes, an image that gets enlarged is also read at its own size, and where the two
    readings differ the one with the higher mean token log-probability is kept.

    A reading that starts repeating itself is ended after the first copy of the repeat (Im2Tex.generate's
    stop_loops), and where only one of the two readings did, the other is kept. A second reading more than
    2x + 20 tokens longer than a first that didn't repeat is looping in a way that check misses, so it is
    stopped there and dropped: the longest right one in the test sets was 2.5x but only 15 tokens longer."""
    if device == "cuda":
        torch.backends.cudnn.enabled = False  # every image is a new shape; see scripts/train.py
    run_dir = DATA / "runs" / run
    args = json.loads((run_dir / "args.json").read_text())
    model, _ = load_checkpoint(run_dir / "best.pt", device)
    tok = load(DATA / "tokenizer.json")
    vocab = model.config["vocab_size"]  # the tokenizer may have gained tokens since this run was trained
    delta = torch.tensor(brace_delta(tok)[:vocab], device=device)
    start, close = tok.token_to_id(LINE if lines else BOS), tok.token_to_id("}</w>")
    if start >= vocab:
        raise ValueError(f"{run} was trained before line reading existed")
    autocast = dict(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")

    def batch(x):
        return collate([(x, torch.zeros(1))])[0].to(device)

    def read(xs, max_len=None):
        """-> LaTeX strings, their token counts (without <bos> and <eos>) and whether each was stopped for
        repeating itself. A reading stopped early (repeating, or at max_len) gets its open braces closed."""
        eos = tok.token_to_id(EOS)
        with torch.autocast(**autocast):
            out, looped = model.generate([batch(x)[0] for x in xs], start, eos, max_len=max_len,
                                         brace_delta=delta, beams=beams, stop_loops=True)
        unclosed = delta[out].sum(1).clamp(min=0).tolist()
        ids = [row + [close] * d for row, d in zip(out.tolist(), unclosed)]
        return tok.decode_batch(ids), (out[:, 1:] != eos).sum(1).tolist(), looped.tolist()

    @torch.no_grad()
    def mean_logp(x, latex):
        ids = torch.tensor([tok.encode(latex).ids[: model.config["max_tokens"]]], device=device)  # <bos> ... <eos>
        ids[0, 0] = start
        with torch.autocast(**autocast):
            logits = model(batch(x), ids[:, :-1])
        return logits.float().log_softmax(-1).gather(-1, ids[:, 1:, None]).mean().item()

    def predict(images):
        return [text for i in range(0, len(images), TOGETHER) for text in read_group(images[i:i + TOGETHER])]

    def read_group(images):
        big = [preprocess(im, args["max_h"], args["max_w"]) for im in images]
        out, lengths, looped = read(big)
        if not both_sizes:
            return out
        small = [preprocess(im, args["max_h"], args["max_w"], max_up=1.0) for im in images]
        redo = [i for i, (a, b) in enumerate(zip(big, small)) if a.shape != b.shape]
        if not redo:
            return out
        cap = {i: None if looped[i] else 2 * lengths[i] + 20 for i in redo}
        # Up to one token past the longest cap, so a reading that never ends counts as over its cap.
        max_len = None if None in cap.values() else max(cap.values()) + 2
        alts, alt_lengths, alt_looped = read([small[i] for i in redo], max_len=max_len)
        for i, alt, n, alt_loop in zip(redo, alts, alt_lengths, alt_looped):
            if alt == out[i] or alt_loop > looped[i] or (cap[i] is not None and n > cap[i]):
                continue
            if alt_loop < looped[i] or mean_logp(small[i], alt) > mean_logp(big[i], out[i]):
                out[i] = alt
        return out

    def choose(images, options):
        """-> for each image, the one of the given readings the model finds likeliest (e.g. "T" or "F")."""
        return [max(options, key=lambda o: mean_logp(x, o)) for x in
                (preprocess(im, args["max_h"], args["max_w"]) for im in images)]

    def logp(images, texts):
        """-> each reading's mean token log-probability for its image, the measure choose goes by."""
        return [mean_logp(preprocess(im, args["max_h"], args["max_w"]), t) for im, t in zip(images, texts)]

    predict.choose = choose
    predict.logp = logp
    return predict


def combine(*predictors):
    """Predictors of several runs -> one that reads each image with all of them: where they read it differently, it
    keeps the reading whose mean token log-probability summed over them all is highest. predict.doubts(images) ->
    (reading, whether they differed) pairs, a mark of readings worth checking; choose sums the same way, and
    predict.choose_doubts gives its choices in such pairs."""
    def doubts(images):
        out = []
        for im, reads in zip(images, zip(*(p(images) for p in predictors))):
            options = list(dict.fromkeys(reads))
            if len(options) == 1:
                out.append((options[0], False))
                continue
            scores = [sum(s) for s in zip(*(p.logp([im] * len(options), options) for p in predictors))]
            out.append((options[scores.index(max(scores))], True))
        return out

    def predict(images):
        return [text for text, _ in doubts(images)]

    def choose(images, options):
        return [max(options, key=lambda o: sum(p.logp([im], [o])[0] for p in predictors)) for im in images]

    def choose_doubts(images, options):
        each = [p.choose(images, options) for p in predictors]
        return [(c, any(e[i] != c for e in each)) for i, c in enumerate(choose(images, options))]

    predict.doubts, predict.choose, predict.choose_doubts = doubts, choose, choose_doubts
    return predict


def check_with(predict, *others):
    """A predictor (one run's, or runs' combined) checked with other runs: its readings and choices stay its own, and
    predict.doubts(images) -> (reading, unsure) pairs mark it unsure also where any of the others reads the image
    differently (choose_doubts: chooses differently). A run that reads better alone than combined keeps its accuracy and still gets marks.
    predict.unchecked is the predictor itself, for where the marks aren't used."""
    def doubts(images):
        own = predict.doubts(images) if hasattr(predict, "doubts") else [(t, False) for t in predict(images)]
        alts = [p(images) for p in others]
        return [(t, unsure or any(a[i] != t for a in alts)) for i, (t, unsure) in enumerate(own)]

    def choose_doubts(images, options):
        own = (predict.choose_doubts(images, options) if hasattr(predict, "choose_doubts")
               else [(c, False) for c in predict.choose(images, options)])
        alts = [p.choose(images, options) for p in others]
        return [(c, unsure or any(a[i] != c for a in alts)) for i, (c, unsure) in enumerate(own)]

    def checked(images):
        return predict(images)

    checked.doubts, checked.choose, checked.choose_doubts = doubts, predict.choose, choose_doubts
    checked.unchecked = predict
    return checked
