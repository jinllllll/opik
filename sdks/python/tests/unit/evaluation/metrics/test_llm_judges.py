import asyncio
import unittest.mock
from typing import Any, List, Optional

import pytest

from opik import exceptions
from opik.decorator import tracker
from opik.evaluation.metrics.llm_judges.llm_juries.metric import (
    LLMJuriesJudge,
)
from opik.evaluation.metrics.heuristics.prompt_injection import PromptInjection
from opik.evaluation.metrics.score_result import ScoreResult


class StubJudge(ScoreResult):
    pass


def test_llm_juries_judge_average_scores():
    class ConstantJudge(PromptInjection):
        def __init__(self, value: float):
            super().__init__(track=False)
            self._value = value

        def score(self, *args: Any, **kwargs: Any) -> ScoreResult:
            return ScoreResult(name="constant", value=self._value)

    llm_juries = LLMJuriesJudge(
        judges=[ConstantJudge(0.2), ConstantJudge(0.8)],
        track=False,
    )
    result = llm_juries.score("dummy output")
    assert result.value == pytest.approx(0.5)


class NamedJudge(PromptInjection):
    """A model-free judge that emits one score under a chosen score name."""

    def __init__(
        self,
        value: float,
        score_name: str,
        scoring_failed: bool = False,
        reason: Optional[str] = None,
    ) -> None:
        super().__init__(track=False)
        self._value = value
        self._score_name = score_name
        self._scoring_failed = scoring_failed
        self._reason = reason

    def score(self, *args: Any, **kwargs: Any) -> ScoreResult:
        return ScoreResult(
            name=self._score_name,
            value=self._value,
            scoring_failed=self._scoring_failed,
            reason=self._reason,
        )


class MultiResultJudge(PromptInjection):
    """A judge that returns several results, as list-valued metrics do."""

    def __init__(
        self,
        values: List[float],
        score_name: str,
        failed_index: Optional[int] = None,
        reason: Optional[str] = None,
    ) -> None:
        super().__init__(track=False)
        self._values = values
        self._score_name = score_name
        self._failed_index = failed_index
        self._reason = reason

    def score(self, *args: Any, **kwargs: Any) -> List[ScoreResult]:
        return [
            ScoreResult(
                name=self._score_name,
                value=value,
                scoring_failed=index == self._failed_index,
                reason=self._reason if index == self._failed_index else None,
            )
            for index, value in enumerate(self._values)
        ]


def test_votes_are_attributed_when_judges_share_a_score_name():
    jury = LLMJuriesJudge(
        judges=[
            NamedJudge(0.2, "g_eval_metric"),
            NamedJudge(0.8, "g_eval_metric"),
        ],
        track=False,
    )

    result = jury.score("dummy output")

    assert result.value == pytest.approx(0.5)
    assert result.metadata["judge_scores"] == {
        "g_eval_metric": 0.2,
        "g_eval_metric#2": 0.8,
    }
    # The vote count `reason` reports and the votes on record must agree.
    assert int(result.reason.split()[1]) == len(result.metadata["judge_scores"])


def test_numbered_score_name_does_not_evict_another_vote():
    jury = LLMJuriesJudge(
        judges=[
            NamedJudge(0.2, "g_eval_metric"),
            NamedJudge(0.4, "g_eval_metric#2"),
            NamedJudge(0.6, "g_eval_metric"),
        ],
        track=False,
    )

    result = jury.score("dummy output")

    assert result.value == pytest.approx(0.4)
    assert result.metadata["judge_scores"] == {
        "g_eval_metric": 0.2,
        "g_eval_metric#2": 0.4,
        "g_eval_metric#3": 0.6,
    }


def test_judge_returning_several_results_keeps_every_vote():
    jury = LLMJuriesJudge(
        judges=[
            MultiResultJudge([0.4, 0.6], "criteria_scores"),
            NamedJudge(1.0, "safety"),
        ],
        track=False,
    )

    result = jury.score("dummy output")

    assert result.value == pytest.approx((0.4 + 0.6 + 1.0) / 3)
    assert result.metadata["judge_scores"] == {
        "criteria_scores": 0.4,
        "criteria_scores#2": 0.6,
        "safety": 1.0,
    }


def test_distinct_score_names_keep_their_keys():
    jury = LLMJuriesJudge(
        judges=[NamedJudge(0.2, "usefulness"), NamedJudge(0.8, "safety")],
        track=False,
    )

    result = jury.score("dummy output")

    assert result.metadata["judge_scores"] == {"usefulness": 0.2, "safety": 0.8}


@pytest.mark.parametrize("include_valid_judge", [False, True])
@pytest.mark.parametrize("precompute_scores", [False, True])
def test_llm_juries_judge__failed_score__raises(
    include_valid_judge: bool, precompute_scores: bool
) -> None:
    reason = "Provider timed out while grading the answer"
    failed_judge = NamedJudge(0.0, "failed_judge", scoring_failed=True, reason=reason)
    judges = [failed_judge]
    if include_valid_judge:
        judges.insert(0, NamedJudge(1.0, "valid_judge"))

    precomputed = (
        {judge: judge.score() for judge in judges} if precompute_scores else None
    )
    jury = LLMJuriesJudge(judges=judges, track=False)

    with pytest.raises(
        exceptions.MetricComputationError, match="failed score 'failed_judge'"
    ) as error:
        jury.score(precomputed=precomputed)

    assert reason in str(error.value)


@pytest.mark.parametrize("failed_index", [0, 1])
def test_llm_juries_judge__failed_list_entry__raises(failed_index: int) -> None:
    reason = "No assistant messages to evaluate"
    judge = MultiResultJudge(
        [0.4, 0.6], "criteria_scores", failed_index=failed_index, reason=reason
    )
    jury = LLMJuriesJudge(judges=[judge], track=False)

    with pytest.raises(
        exceptions.MetricComputationError, match="failed score"
    ) as error:
        jury.score()

    assert reason in str(error.value)


@pytest.mark.parametrize("precompute_scores", [False, True])
@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf"), -0.1, 1.1]
)
def test_llm_juries_judge__invalid_numeric_vote__raises(
    value: float, precompute_scores: bool
) -> None:
    judge = NamedJudge(value, "invalid_vote")
    jury = LLMJuriesJudge(judges=[judge], track=False)
    precomputed = {judge: judge.score()} if precompute_scores else None

    with pytest.raises(exceptions.MetricComputationError, match="out-of-range score"):
        jury.score(precomputed=precomputed)


def test_llm_juries_judge__valid_zero_score__included_in_average() -> None:
    jury = LLMJuriesJudge(
        judges=[NamedJudge(0.0, "zero"), NamedJudge(1.0, "one")], track=False
    )

    result = jury.score("dummy output")

    assert result.value == pytest.approx(0.5)
    assert not result.scoring_failed
    assert result.metadata["judge_scores"] == {"zero": 0.0, "one": 1.0}


class AsyncJudge(NamedJudge):
    """A judge with a native ``ascore`` that finishes after ``delay`` seconds."""

    def __init__(
        self,
        value: float,
        score_name: str,
        delay: float = 0.0,
        error: Optional[Exception] = None,
        started: Optional[List[str]] = None,
        track: bool = False,
        scoring_failed: bool = False,
    ) -> None:
        super().__init__(value, score_name, scoring_failed=scoring_failed)
        self._delay = delay
        self._error = error
        self._started = started if started is not None else []
        if track:
            # NamedJudge is built untracked; opt in the way BaseMetric does.
            tracked = tracker.track(name=score_name)
            self.score = tracked(self.score)  # type: ignore[method-assign]
            self.ascore = tracked(self.ascore)  # type: ignore[method-assign]

    async def ascore(self, *args: Any, **kwargs: Any) -> ScoreResult:
        self._started.append(self._score_name)
        await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return self.score()


def test_llm_juries_judge__ascore__awaits_judges_concurrently() -> None:
    started: List[str] = []

    async def main() -> ScoreResult:
        everyone_started = asyncio.Event()

        class GatedJudge(AsyncJudge):
            async def ascore(self, *args: Any, **kwargs: Any) -> ScoreResult:
                started.append(self._score_name)
                if len(started) == 2:
                    everyone_started.set()
                # A jury that awaited its judges one by one would never let the
                # second judge start while the first one is waiting here.
                await asyncio.wait_for(everyone_started.wait(), timeout=1)
                return self.score()

        jury = LLMJuriesJudge(
            judges=[GatedJudge(0.2, "first"), GatedJudge(0.8, "second")],
            track=False,
        )
        return await jury.ascore("dummy output")

    result = asyncio.run(main())

    assert sorted(started) == ["first", "second"]
    assert result.value == pytest.approx(0.5)
    assert result.metadata["judge_scores"] == {"first": 0.2, "second": 0.8}


def test_llm_juries_judge__ascore__votes_keep_judge_order() -> None:
    jury = LLMJuriesJudge(
        judges=[
            AsyncJudge(0.2, "g_eval_metric", delay=0.05),
            AsyncJudge(0.8, "g_eval_metric", delay=0.0),
        ],
        track=False,
    )

    result = asyncio.run(jury.ascore("dummy output"))

    # The slower first judge still owns the unnumbered key, as it does in score().
    assert result.metadata["judge_scores"] == {
        "g_eval_metric": 0.2,
        "g_eval_metric#2": 0.8,
    }
    assert result == jury.score("dummy output")


def test_llm_juries_judge__ascore__first_failing_judge_in_order_wins() -> None:
    jury = LLMJuriesJudge(
        judges=[
            AsyncJudge(0.5, "valid"),
            AsyncJudge(0.5, "slow", delay=0.05, error=RuntimeError("slow judge")),
            AsyncJudge(0.5, "fast", delay=0.0, error=ValueError("fast judge")),
        ],
        track=False,
    )

    with pytest.raises(RuntimeError, match="slow judge"):
        asyncio.run(jury.ascore("dummy output"))


@pytest.mark.parametrize(
    "value, scoring_failed, message",
    [
        (0.0, True, "failed score 'invalid_judge'"),
        (1.5, False, "out-of-range score"),
    ],
)
def test_llm_juries_judge__ascore__invalid_vote__raises(
    value: float, scoring_failed: bool, message: str
) -> None:
    invalid_judge = AsyncJudge(value, "invalid_judge", scoring_failed=scoring_failed)
    jury = LLMJuriesJudge(
        judges=[AsyncJudge(1.0, "valid_judge"), invalid_judge], track=False
    )

    with pytest.raises(exceptions.MetricComputationError, match=message):
        asyncio.run(jury.ascore("dummy output"))


def test_llm_juries_judge__ascore__precomputed_judge_is_not_called() -> None:
    started: List[str] = []
    precomputed_judge = AsyncJudge(0.2, "precomputed", started=started)
    live_judge = AsyncJudge(0.8, "live", started=started)
    jury = LLMJuriesJudge(judges=[precomputed_judge, live_judge], track=False)

    result = asyncio.run(
        jury.ascore(
            "dummy output", precomputed={precomputed_judge: precomputed_judge.score()}
        )
    )

    assert started == ["live"]
    assert result.value == pytest.approx(0.5)
    assert result.metadata["judge_scores"] == {"precomputed": 0.2, "live": 0.8}


def test_llm_juries_judge__ascore__track_enabled__judge_spans_nested_under_jury(
    fake_backend,
) -> None:
    with unittest.mock.patch(
        "opik.config.OpikConfig.check_for_known_misconfigurations",
        return_value=False,
    ):
        jury = LLMJuriesJudge(
            judges=[
                AsyncJudge(0.2, "first", delay=0.02, track=True),
                AsyncJudge(0.8, "second", track=True),
            ],
            track=True,
        )
        asyncio.run(jury.ascore(output="dummy output"))

    tracker.flush_tracker()

    assert len(fake_backend.trace_trees) == 1
    jury_span = fake_backend.trace_trees[0].spans[0]
    assert jury_span.name == "llm_juries_judge"
    assert sorted(span.name for span in jury_span.spans) == ["first", "second"]
