"""Seeded sampling under speculation, and the teacher's recomputation of it.

An arena whose sealed engine sets ``CACHEON_SEEDED_SAMPLING=1`` serves every sampled token as stock's seeded pick:
the argmax of ``logits + Gumbel(hash(seed, position, token))`` (``sampler.multinomial_with_seed``), position being
the index of the last token fed. Stock serves that pick only without speculation. Under DSpark it drafts with noise
from a server counter and accepts by rejection sampling, so the text is a fair sample but no function of the seed:
a validator could not recompute it, and answers prepared ahead graded like served ones (review, 2026-11-28).

Here the draft draws the request's own noise and a drafted token is accepted when it is the target's pick, which
costs the commissioned H200 pair about one accepted draft in twenty against rejection sampling (2026-11-29). The
teacher reports the same pick for each scored position in the place of its argmax, so a served token that differs
from it was not sampled from the reference's logits with the request's seed.

``install`` runs from ``cacheon.bootstrap`` once each module of ``cacheon.seams.SEEDED_MODULES`` has loaded.
"""

from __future__ import annotations

import inspect

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.murmur_hash import fmix32, murmur3_mix

# Rows of request seeds, then of anchor positions, staged after the draft's noise counter each step.
ROWS = 1024
_ROWS = tl.constexpr(ROWS)
_BLOCK = 1024
_NO_INDEX = tl.constexpr(2147483647)
_UNIT = tl.constexpr(2.3283064370807974e-10)
_FLOOR = tl.constexpr(2.0**-32)
_CEILING = tl.constexpr(1.7976931348623157e308)
_STAGED: dict[str, torch.Tensor] = {}


@triton.jit
def _hash(seed, pos, col):
    # murmur_hash32_kernel's mixing of (seed low, seed high, position, token), word for word.
    h: tl.uint32 = 0
    k: tl.uint32 = (seed & 0xFFFFFFFF).to(tl.uint32)
    h = murmur3_mix(h, k)
    k = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
    h = murmur3_mix(h, k)
    h = murmur3_mix(h, pos)
    h = murmur3_mix(h, col)
    h ^= 16
    return fmix32(h)


@triton.jit
def _select_block(
    value, T, OFFSET, P, row, part, i, valid, PARTS, KEY, STEP, VOCAB_START,
    BLOCK: tl.constexpr, SAMPLE: tl.constexpr, PHILOX_ROUNDS: tl.constexpr,
):
    """``markov_sample._select_block`` with the request's noise in place of the server's Philox draw.

    The winning noise comes from hashes near 2**32, where a float32 uniform rounds to one: take the distance
    from the top instead, which is exact, so a draft whose logits equal the target's picks the target's token."""
    key = value
    if SAMPLE:
        temperature = tl.load(T + row)
    else:
        temperature = 0.0
    if temperature != 0.0:
        seed = tl.load(OFFSET + 1 + row).to(tl.uint64)
        pos = (tl.load(OFFSET + 1 + _ROWS + row) + STEP).to(tl.uint32)
        h = _hash(seed, pos, (i + VOCAB_START).to(tl.uint32))
        gap = (4294967295 - h.to(tl.int64)).to(tl.float32)
        spent = tl.maximum(-libdevice.log1p(-tl.minimum(gap * _UNIT, 1.0)), _FLOOR)
        key = value / temperature - tl.log(spent)
    nan = valid & (key != key)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, key, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (key == maximum))
    idx = tl.min(tl.where(wins, i + VOCAB_START, _NO_INDEX), 0)
    maximum = tl.where(has_nan, float("nan"), maximum)
    tl.store(P + (row * PARTS + part) * 2, maximum)
    tl.store(P + (row * PARTS + part) * 2 + 1, idx.to(tl.float32, bitcast=True))


@triton.jit
def _pick_block(L, T, SEED, POS, TOPK, PV, PI, LS, VOCAB, STRIDE, PARTS, BLOCK: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    i = part * BLOCK + tl.arange(0, BLOCK)
    valid = i < VOCAB
    req = row // STRIDE
    key = tl.load(L + row * LS + i, valid, 0).to(tl.float64)
    if tl.load(TOPK + req) > 1:
        seed = tl.load(SEED + req).to(tl.uint64)
        pos = (tl.load(POS + req) + row % STRIDE).to(tl.uint32)
        h = _hash(seed, pos, i.to(tl.uint32))
        # multinomial_with_seed's float64 Gumbel and its clamps at both ends of the uniform.
        spent = tl.minimum(tl.maximum(-tl.log(h.to(tl.float64) / 4294967295.0), _FLOOR), _CEILING)
        key = key / tl.load(T + req).to(tl.float64) - tl.log(spent)
    key = tl.where(valid, key, -float("inf"))
    best = tl.max(key, 0)
    tl.store(PV + row * PARTS + part, best)
    tl.store(PI + row * PARTS + part, tl.min(tl.where(valid & (key == best), i, _NO_INDEX), 0))


def picks(logits, seeds, positions, temperatures, top_ks, stride: int) -> torch.Tensor:
    """The seeded pick of each row of ``logits``: request ``row // stride`` at position ``positions + row % stride``.

    A request whose ``top_ks`` is 1 is greedy and takes the plain argmax. Ties go to the lowest token."""
    rows, vocab = seeds.shape[0] * stride, logits.shape[-1]
    parts = triton.cdiv(vocab, _BLOCK)
    values = torch.empty((rows, parts), dtype=torch.float64, device=logits.device)
    index = torch.empty((rows, parts), dtype=torch.int32, device=logits.device)
    _pick_block[(rows, parts)](
        logits, temperatures, seeds, positions, top_ks, values, index, logits.stride(0), vocab, stride, parts,
        _BLOCK, num_warps=4,
    )
    return index.gather(1, values.argmax(dim=1, keepdim=True)).view(-1).to(torch.int64)


def _staged(device) -> torch.Tensor:
    staged = _STAGED.get(str(device))
    if staged is None:
        # A buffer zeroed inside a capture would be zeroed again by every replay.
        assert not torch.cuda.is_current_stream_capturing()
        staged = _STAGED[str(device)] = torch.zeros(1 + 2 * ROWS, dtype=torch.int64, device=device)
    return staged


def _seeds(module) -> None:
    """Give every batch its requests' seeds, -1 where none: stock builds them only under deterministic inference."""
    stock = module.SamplingBatchInfo.from_schedule_batch.__func__

    def from_schedule_batch(cls, batch, vocab_size):
        info = stock(cls, batch, vocab_size)
        seeds = []
        for request in batch.reqs:
            params = request.sampling_params
            seed = -1 if params.sampling_seed is None else params.sampling_seed
            if params.top_k != 1 and (seed < 0 or params.temperature != 1.0 or params.top_p != 1.0
                                      or params.min_p or params.top_k < vocab_size):
                raise RuntimeError(
                    "seeded sampling serves temperature 1 over the whole vocabulary from a request's sampling_seed")
            seeds.append(seed)
        info.sampling_seed = torch.tensor(seeds, dtype=torch.int64, device=batch.device)
        return info

    module.SamplingBatchInfo.from_schedule_batch = classmethod(from_schedule_batch)


def _draft(module) -> None:
    """Draft from the request's noise: the kernel reads this rank's staged seeds where it read the noise counter."""
    module._select_block = _select_block
    stock = module.MarkovSampleStep.execute.__func__

    def execute(cls, **kwargs):
        logits = kwargs["base_logits"]
        if logits.is_cuda:
            kwargs["offset"] = _staged(logits.device)[:1]
        return stock(cls, **kwargs)

    module.MarkovSampleStep.execute = classmethod(execute)


def _stage(module) -> None:
    """Before each draft forward, stage the batch's seeds and each row's anchor position for the draft kernel."""
    stock = module.DraftBlockProposer._run_forward

    def _run_forward(self, **kwargs):
        info = kwargs.get("sampling_info")
        if info is not None:
            rows, lens = kwargs["bs"], kwargs["batch"].seq_lens
            assert rows <= ROWS
            staged = _staged(lens.device)
            staged[1:1 + rows].copy_(info.sampling_seed.view(-1)[:rows])
            staged[1 + ROWS:1 + ROWS + rows].copy_(lens[:rows])
        return stock(self, **kwargs)

    module.DraftBlockProposer._run_forward = _run_forward


def _accept(module) -> None:
    """Accept a drafted token when it is the target's seeded pick; the first that is not becomes that pick."""
    from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy

    stock = module.TargetVerifyExecutor.accept_and_finalize

    def accept_and_finalize(self, **kwargs):
        info = kwargs["sampling_info"]
        if info is None or info.is_all_greedy:
            return stock(self, **kwargs)
        if kwargs["folded_accept"] or kwargs.get("simulate_bonus_sampling_info") is not None:
            raise RuntimeError("seeded sampling has no accept folded into the verify graph and none simulated")
        rows, layout, lens = kwargs["bs"], kwargs["layout"], kwargs["prefix_lens"]
        correct_len, bonus, cap_trim_lens = AcceptGreedy.execute(
            candidates=kwargs["verify_ids_2d"],
            target_logits=kwargs["target_logits"],
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            cutoff_verify_lens=None if layout is None else layout.verify_lens,
            target_predict=picks(
                kwargs["target_logits"], info.sampling_seed.view(-1)[:rows], lens[:rows],
                info.temperatures.view(-1)[:rows], info.top_ks.view(-1)[:rows], self.verify_num_draft_tokens),
        )
        return module.build_accept_outs(
            correct_len=correct_len, bonus=bonus, cap_trim_lens=cap_trim_lens, prefix_lens=lens,
            draft_tokens=kwargs["draft_tokens"], gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens, tp_sync=self._tp_sync,
            sync_site=module.SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
            simulated_correct_len=self._simulated_correct_len, target_logits=kwargs["target_logits"],
            simulated_bonus_seed=self._simulated_bonus_seed,
        )

    module.TargetVerifyExecutor.accept_and_finalize = accept_and_finalize


def _metadata(module) -> None:
    """Carry a scored batch's seeds and cached prefix lengths to the input logprobs, which see neither."""
    stock = module.LogitsMetadata.from_forward_batch.__func__

    def from_forward_batch(cls, forward_batch):
        metadata = stock(cls, forward_batch)
        info = forward_batch.sampling_info
        if metadata.extend_return_top_logprob and info is not None:
            metadata.cacheon_seeds = (info.sampling_seed.view(-1), forward_batch.extend_prefix_lens_cpu)
        return metadata

    module.LogitsMetadata.from_forward_batch = classmethod(from_forward_batch)


def _teacher(module) -> None:
    """Report each scored position's seeded pick as its first top logprob; a request without a seed keeps its
    argmax. A row's position is its token's index in the request: cached prefix, then offset in this extend."""
    stock_forward = module.InputLogprobProcessor.forward
    stock_chunk = module.get_top_logprobs_chunk
    arguments = inspect.signature(stock_forward)
    rows: list = []

    def forward(self, *args, **kwargs):
        metadata = arguments.bind(self, *args, **kwargs).arguments["logits_metadata"]
        staged = getattr(metadata, "cacheon_seeds", None)
        if staged is not None:
            seeds, prefix = staged
            request, position = [], []
            for index, (start, length) in enumerate(
                    zip(metadata.extend_logprob_start_lens_cpu, metadata.extend_seq_lens_cpu)):
                request += [index] * (length - start)
                position += range(prefix[index] + start, prefix[index] + length)
            rows[:] = [seeds[torch.tensor(request, dtype=torch.int64, device=seeds.device)],
                       torch.tensor(position, dtype=torch.int64, device=seeds.device), 0]
        try:
            result = stock_forward(self, *args, **kwargs)
            if rows and rows[2] != rows[1].shape[0]:
                raise RuntimeError("seeded teacher rows differ from the scored input logprob rows")
            return result
        finally:
            rows.clear()

    def get_top_logprobs_chunk(logprobs, top_k_nums, pruned_lens, top_logprobs_val, top_logprobs_idx,
                               split_pruned_len, log_normalizer=None, precomputed_topk=None, **kwargs):
        count = logprobs.shape[0]
        if rows and count:
            seeds, positions = (rows[column][rows[2]:rows[2] + count] for column in (0, 1))
            rows[2] += count
            values, indices = (precomputed_topk if precomputed_topk is not None
                               else logprobs.topk(max(top_k_nums), dim=1))
            values, indices = values.clone(), indices.clone()
            chosen = picks(logprobs, seeds, positions, torch.ones(count, device=logprobs.device),
                           (seeds >= 0) + 1, 1)
            indices[:, 0] = chosen
            values[:, 0] = logprobs.gather(1, chosen[:, None]).squeeze(1)
            if log_normalizer is None:
                # Stock reads a precomputed top-k only beside a normalizer; these rows are already logprobs.
                zeros = torch.zeros(count, dtype=torch.float32, device=logprobs.device)
                log_normalizer = (zeros, zeros)
            precomputed_topk = (values, indices)
        return stock_chunk(logprobs, top_k_nums, pruned_lens, top_logprobs_val, top_logprobs_idx,
                           split_pruned_len, log_normalizer=log_normalizer, precomputed_topk=precomputed_topk,
                           **kwargs)

    module.InputLogprobProcessor.forward = forward
    module.get_top_logprobs_chunk = get_top_logprobs_chunk


_INSTALL = {
    "sglang.srt.sampling.sampling_batch_info": _seeds,
    "sglang.kernels.ops.speculative.dspark.markov_sample": _draft,
    "sglang.srt.speculative.dspark_components.dspark_draft": _stage,
    "sglang.srt.speculative.dspark_components.dspark_verify": _accept,
    "sglang.srt.layers.logits_processor": _metadata,
    "sglang.srt.layers.logprob_processor": _teacher,
}


def install(module) -> None:
    if not getattr(module, "_cacheon_seeded", False):
        _INSTALL[module.__name__](module)
        module._cacheon_seeded = True
