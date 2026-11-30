"""Seeded sampling: the seed a request is served with, the teacher's request for it, and the metric that reads it."""

from __future__ import annotations

import asyncio

import pytest

from cacheon.eval.oci_request_input import BatchRequest, sampling_seed
from cacheon.eval.reference_protocol import (
    ENTROPY_EVIDENCE_MAGIC, ROLE_TOKEN_REQUEST_MAGIC, SEEDED_REQUEST_MAGIC, ReferencePromptInput,
    ReferenceProtocolError, ReferenceRequest, ReferenceRoleInput, decode_reference_request, encode_reference_request,
)
from cacheon.seams import SEEDED_MODULES, SEEDED_SAMPLING_ENV

_D = "a" * 64


def _request(roles) -> ReferenceRequest:
    return ReferenceRequest("1" * 32, _D, _D, "2" * 32, "3" * 32, 0, 2, 0,
                            (ReferencePromptInput("c" * 64, "", tuple(roles), (1, 2, 3)),))


def test_reference_request_carries_each_roles_seed(monkeypatch):
    from types import SimpleNamespace as NS

    from cacheon.eval import qualification_runner as runner

    seeds = [sampling_seed(f"{index:032x}") for index in (1, 2, 3)]
    assert len(set(seeds)) == 3 and all(0 <= seed < 2**63 for seed in seeds)
    assert seeds[0] == sampling_seed("0" * 31 + "1")
    plain = [ReferenceRoleInput((10 + i, 11), ((), ()), (1, 2, 3 + i)) for i in range(3)]
    seeded = [ReferenceRoleInput(role.output_ids, role.supports, role.input_ids, seed)
              for role, seed in zip(plain, seeds)]
    old, new = encode_reference_request(_request(plain)), encode_reference_request(_request(seeded))
    # An unseeded request keeps its bytes; a seeded one adds eight per role and answers on the same evidence wire.
    assert old[:4] == ROLE_TOKEN_REQUEST_MAGIC and new[:4] == SEEDED_REQUEST_MAGIC and len(new) - len(old) == 24
    assert decode_reference_request(old) == _request(plain) and decode_reference_request(new) == _request(seeded)
    assert _request(seeded).evidence_magic == ENTROPY_EVIDENCE_MAGIC
    # The request pristine T receives is the lifetime's selected controls, seeds included (it once dropped them).
    monkeypatch.setattr(runner, "_selected_frames", lambda *_: (("c" * 64, (1, 2, 3), [
        {"output_ids": list(role.output_ids), "top_logprobs": [[], []]} for role in seeded]),))
    authority = NS(selected_delta_digest=_D, profile=NS(topk_width=0, reference=NS(pristine_launch_digest=_D)))
    sent = _request([ReferenceRoleInput((10, 11), ((), ()), (), seeds[0]), *seeded[1:]])  # the baseline's prompt travels once
    assert sent == runner._reference_request(NS(crossover=NS(reference_inputs=_request(seeded).prompts)), authority,
        NS(selected_prompt_digests=("c" * 64,)), session_id="1" * 32, plan_digest=_D, request_id="2" * 32, nonce="3" * 32, index=0)
    with pytest.raises(ReferenceProtocolError, match="seeds every role"):
        _request([seeded[0], plain[1], seeded[2]])
    with pytest.raises(ReferenceProtocolError, match="sampling seed"):
        ReferenceRoleInput((10, 11), ((), ()), (), 2**63)


def test_engine_requests_and_teacher_send_the_seed(monkeypatch):
    from cacheon import bootstrap
    from cacheon.eval.oci_session_worker import _reference_role_evidence
    from cacheon.eval.phase_latency import generate_outputs

    sent = []

    class Engine:
        async def async_generate(self, **kwargs):
            sent.append(kwargs["sampling_params"])
            return []

        def generate(self, **kwargs):
            sent.append(kwargs["sampling_params"])
            return [{"meta_info": {
                "input_token_logprobs": [[-0.5, token, None] for token in ids[-2:]],
                # The engine reports the seeded pick where it reported the argmax, then the entropy.
                "input_top_logprobs": [[[-0.25, 77, None], [-0.5, 0, None]] for _ in ids[-2:]],
            }} for ids in kwargs["input_ids"]]

    request = BatchRequest("1" * 32, _D, "2" * 32, "3" * 32, 0, (), 4, 0, 1.0, 3, False, ((1, 2, 3),))
    asyncio.run(generate_outputs(Engine(), request, None))
    monkeypatch.setenv(SEEDED_SAMPLING_ENV, "1")
    asyncio.run(generate_outputs(Engine(), request, None))
    assert "sampling_seed" not in sent[0] and sent[1]["sampling_seed"] == sampling_seed("3" * 32)
    # The loader installs the engine's side on the listed modules only under the sealed switch.
    module = next(iter(SEEDED_MODULES))
    assert bootstrap._install_seeded in bootstrap._hooks(module)
    monkeypatch.delenv(SEEDED_SAMPLING_ENV)
    assert bootstrap._install_seeded not in bootstrap._hooks(module)

    roles = [ReferenceRoleInput((10, 11), ((), ()), (), 5), ReferenceRoleInput((12, 13), ((), ()), (), None)]
    evidence = _reference_role_evidence(Engine(), [[1, 2], [1, 3]], roles, vocab_size=100, include_entropy=True)
    assert [row.get("sampling_seed") for row in sent[2]] == [5, None]
    assert {token.true_argmax_token_id for role in evidence for token in role.tokens} == {77}


def test_pick_mismatch_grades_tokens_against_the_seeded_pick():
    from cacheon.eval import reference_quality as quality
    from cacheon.eval.calibration import (
        CalibrationContext, CalibrationControl, CalibrationManifest, MetricCalibration, SpeedCalibration,
    )

    served = [quality.RawTokenEvidence(index, 7, "0.5", None, None, "0.5", 7 if index else 9) for index in range(4)]
    rollout = quality._rollout(quality.RawRolloutEvidence(tuple(served), ()), quality.Decimal(2), measure_excess=False)
    assert rollout.teacher_nll.pick_misses == 1 and "fresh_miss_sum" not in rollout.teacher_nll.to_dict()
    # Sealed only with its metric: four tokens the reference gave e^-0.5 each, of which a fresh draw would miss 1.57.
    fresh = quality._rollout(quality.RawRolloutEvidence(tuple(served), ()), quality.Decimal(2), measure_excess=False, fresh=True)
    assert abs(float(fresh.teacher_nll.fresh_miss_sum) - 4 * (1 - 2.718281828459045 ** -0.5)) < 1e-12
    # Evidence retained before the pick existed loads as it was written and grades no pick.
    old = quality.RawTokenEvidence.from_dict({key: value for key, value in served[0].to_dict().items() if key != "pick"})
    assert old.pick is None and "pick" not in old.to_dict()
    unpicked = quality._rollout(quality.RawRolloutEvidence((old,), ()), quality.Decimal(2), measure_excess=False)
    assert unpicked.teacher_nll.pick_misses is None and "pick_misses" not in unpicked.teacher_nll.to_dict()

    context = CalibrationContext(*[_D] * 10)
    manifest = CalibrationManifest(
        context=context, algorithm_id="teacher-familywise-upper-bound-v1", status="frozen",
        speed=SpeedCalibration("0.01", "2", "0.02"),
        quality_metrics=(MetricCalibration("pick_excess", "lower", "0.1", "0.1"),
                         MetricCalibration("pick_mismatch", "lower", "0.03", "0.015")),
        familywise_z="2", raw_evidence_digest=_D, seed_digests=("1" * 64, "2" * 64, "3" * 64),
        controls=(CalibrationControl("negative", "1" * 64, _D, "FAIL"), CalibrationControl("positive", "2" * 64, _D, "PASS"),
                  CalibrationControl("stock", "3" * 64, _D, "PASS")),
    )

    def grade(stock: int, candidate: int, control: int, *, picks: bool = True, shipped: int = 0):
        def roll(misses: int):  # 1,000 tokens of which a fresh draw would miss 100
            return quality.RolloutQualityEvidence(
                quality.TeacherNLLEvidence(1000, "500", "0.5", 0, None, None, *((misses, "100") if picks else ())),
                None, quality.HiddenTaskEvidence("0", 0))
        prompts = tuple(quality.PromptQualityEvidence(
            f"{index:064x}", roll(stock), roll(110 if index <= shipped else candidate), roll(control), 5, 1000)
            for index in range(1, 129))
        return quality.score_reference_quality(
            quality.ReferenceQualityEvidence(_D, manifest.digest, _D, prompts, False),
            calibration=manifest, expected_context=context)

    assert grade(7, 12, 6).decision == "PASS"
    # Tokens sampled fairly from the reference's distribution with any other noise miss the pick.
    reseeded = grade(7, 300, 6)
    assert reseeded.decision == "FAIL" and reseeded.failed_metrics == ("pick_excess", "pick_mismatch")
    # One such turn in 128 moves the mean rate by a tenth of a point and passes it; the turn's own count does not.
    shipped = grade(7, 12, 6, shipped=1)
    assert shipped.decision == "FAIL" and shipped.failed_metrics == ("pick_excess",)
    # A stock engine that stopped sampling by seed misses alike in both lifetimes: no candidate is graded on it.
    unseeded = grade(300, 300, 300)
    assert unseeded.decision == "NO_DECISION"
    assert unseeded.overlapping_metrics == ("pick_excess.stock_drift", "pick_mismatch.stock_drift")
    with pytest.raises(quality.ReferenceQualityError, match="seeded pick"):
        grade(7, 12, 6, picks=False)
