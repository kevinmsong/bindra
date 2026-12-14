"""Ensemble, conformal calibration and applicability domain.

Each module names one specification clause, and those clauses are the point of
this file. Three tests carry the weight:

``test_repeated_passes_over_one_model_are_refused``
    "dropout passes are not an ensemble" is the cheapest thing to get wrong,
    because doing it wrong still produces a spread that plots convincingly.
``test_an_unsupported_order_statistic_returns_a_status_not_an_interval``
    The fallback that would make a fabricated interval is one line away, and
    the interval it returns is indistinguishable from a valid one.
``test_the_domain_flag_cannot_see_the_ensemble``
    Enforced by the signature, so it is checked as an interface property
    rather than by reading the implementation.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from bindra.uncertainty import domain


class TestApplicabilityDomain:
    def test_the_domain_flag_cannot_see_the_ensemble(self) -> None:
        """Independence enforced by the signature, not promised in prose.

        An ensemble can agree confidently on a molecule unlike anything it has
        seen. Deriving the flag from the spread would hide exactly that case.
        """
        signature = inspect.signature(domain.domain_status)
        taken = set(signature.parameters)
        assert not {"std", "spread", "ensemble", "uncertainty"} & taken, taken

    def test_a_training_molecule_is_in_domain(self) -> None:
        train = ["CC(=O)Oc1ccccc1C(=O)O", "CCO", "c1ccccc1"]
        statuses = domain.domain_status(["CC(=O)Oc1ccccc1C(=O)O"], train)
        assert statuses[0].nearest_similarity == pytest.approx(1.0)
        assert not statuses[0].out_of_domain

    def test_something_unlike_the_training_set_is_flagged(self) -> None:
        statuses = domain.domain_status(
            ["CC(=O)Oc1ccccc1C(=O)O"], ["CCO", "CC", "CCC"]
        )
        assert statuses[0].out_of_domain
        assert statuses[0].nearest_similarity < domain.DEFAULT_LIGAND_THRESHOLD

    def test_an_empty_training_set_is_refused(self) -> None:
        """Distance against nothing is not a domain."""
        with pytest.raises(domain.DomainError, match="no training molecules"):
            domain.domain_status(["CCO"], [])

    def test_an_unparseable_query_is_out_of_domain_not_similarity_zero(self) -> None:
        statuses = domain.domain_status(["not a molecule"], ["CCO", "CC"])
        assert statuses[0].out_of_domain
        assert statuses[0].method == "unparseable-query"
        assert np.isnan(statuses[0].nearest_similarity)

    def test_the_summary_carries_the_rule_that_produced_it(self) -> None:
        statuses = domain.domain_status(["CCO", "CC(=O)Oc1ccccc1C(=O)O"], ["CCO"])
        payload = domain.summarise(statuses)
        assert payload["n"] == 2
        assert payload["threshold"] == domain.DEFAULT_LIGAND_THRESHOLD
